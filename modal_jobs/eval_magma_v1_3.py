"""Step 3B: Detached Modal T4 runner for HexHive Magma v1.3 (libpng, libxml2).

Two-stage fail-fast workflow:
  --mode smoke : (~3-4 min) Proves llama-server CUDA offload, builds both Magma canary
                 neurofuzz binaries, runs 10s forkserver warmups, verifies non-zero edges
                 + MAP_SHARED canary reach counts, and caches binaries on neurofuzz-vol.
  --mode bench : Trains guard-matched Brain 1 reflex.onnx per target and runs the 4-arm
                 benchmark (havoc_only, brain1_reflex, brain1_heuristic, brain1_universal_brain2).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

app = modal.App("neurofuzz-magma-v1-3")
vol = modal.Volume.from_name("neurofuzz-vol", create_if_missing=True)

ORT_VERSION = "1.20.1"
SERVER_PORT = 8092

gpu_eval_image = (
    modal.Image.from_registry("ubuntu:24.04", add_python="3.11")
    .apt_install(
        "build-essential",
        "ca-certificates",
        "clang",
        "cmake",
        "curl",
        "git",
        "libcurl4-openssl-dev",
        "llvm",
        "nasm",
        "pkg-config",
    )
    .run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
        f"curl -fsSL https://github.com/microsoft/onnxruntime/releases/download/v{ORT_VERSION}/onnxruntime-linux-x64-{ORT_VERSION}.tgz "
        f"| tar -xz -C /opt && mv /opt/onnxruntime-linux-x64-{ORT_VERSION} /opt/onnxruntime",
        "mkdir -p /opt/llama/bin /tmp/llama_dl "
        "&& curl -fsSL -o /tmp/llama_dl/llama.tar.gz https://github.com/ggml-org/llama.cpp/releases/download/b13171/llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz "
        "&& curl -fsSL -o /tmp/llama_dl/cudart.tar.gz https://github.com/ggml-org/llama.cpp/releases/download/b13171/cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz "
        "&& echo 'cf3216ad10c759152cefae78fd99ed06c3463a0fbe0ca90d03acf237cf666742  /tmp/llama_dl/llama.tar.gz' | sha256sum -c - "
        "&& echo 'ae71fc04fd352174d58f64280ffec8fef0b082e78abab54cf32b711581878699  /tmp/llama_dl/cudart.tar.gz' | sha256sum -c - "
        "&& tar -xzf /tmp/llama_dl/llama.tar.gz -C /tmp/llama_dl "
        "&& tar -xzf /tmp/llama_dl/cudart.tar.gz -C /tmp/llama_dl "
        "&& find /tmp/llama_dl -type f \\( -name 'llama-server' -o -name 'llama-cli' -o -name '*.so*' \\) -exec cp -a {} /opt/llama/bin/ \\; "
        "&& find /tmp/llama_dl -type l -name '*.so*' -exec cp -a {} /opt/llama/bin/ \\; "
        "&& chmod +x /opt/llama/bin/llama-server "
        "&& rm -rf /tmp/llama_dl "
        "&& test -x /opt/llama/bin/llama-server",
    )
    .env(
        {
            "PATH": "/root/.cargo/bin:/opt/llama/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "ORT_ROOT": "/opt/onnxruntime",
            "LD_LIBRARY_PATH": "/opt/onnxruntime/lib:/opt/llama/bin",
        }
    )
    .apt_install(
        "autoconf",
        "automake",
        "libtool",
        "liblzma-dev",
        "m4",
        "patch",
        "zlib1g-dev",
    )
    .pip_install(
        "numpy",
        "scikit-learn",
        "onnx",
        "onnxscript",
        "torch",
        extra_index_url="https://download.pytorch.org/whl/cpu",
    )
    .add_local_dir(
        "py_ml/src",
        remote_path="/src/neurofuzz/py_ml/src",
        ignore=["__pycache__", "*.pyc"],
    )
    .add_local_dir(
        "rust_core",
        remote_path="/src/neurofuzz/rust_core",
        ignore=["target", "**/*.o", "**/*.a"],
    )
    .add_local_dir(
        "cpp_engine",
        remote_path="/src/neurofuzz/cpp_engine",
        ignore=["build", "**/*.o", "**/*.a"],
    )
    .add_local_dir(
        "asm",
        remote_path="/src/neurofuzz/asm",
        ignore=["**/*.o"],
    )
    .add_local_dir(
        "targets",
        remote_path="/src/neurofuzz/targets",
        ignore=["**/vendor", "**/build", "*.o", "*.a"],
    )
)

MAGMA_TARGETS: dict[str, dict[str, str]] = {
    "libpng": {
        "driver": "libpng_read_fuzzer",
        "corpus_subdir": "corpus/libpng_read_fuzzer",
    },
    "libxml2": {
        "driver": "libxml2_xml_read_memory_fuzzer",
        "corpus_subdir": "corpus/libxml2_xml_read_memory_fuzzer",
    },
}

NF_MAX_BUGS = 256
NF_NAME_LEN = 32
NF_SLOT_FMT = f"<{NF_NAME_LEN}sQQ"
NF_SLOT_SIZE = struct.calcsize(NF_SLOT_FMT)
NF_TABLE_SIZE = 8 + NF_MAX_BUGS * NF_SLOT_SIZE

NF_MAGMA_CANARY_C = r"""
#include <fcntl.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define NF_MAX_BUGS 256
#define NF_NAME_LEN 32

typedef struct {
    char name[NF_NAME_LEN];
    uint64_t reached;
    uint64_t triggered;
} NfMagmaSlot;

typedef struct {
    uint32_t count;
    uint32_t lock;
    NfMagmaSlot slots[NF_MAX_BUGS];
} NfMagmaTable;

static NfMagmaTable *g_nf_table = NULL;

__attribute__((constructor))
static void nf_magma_init(void) {
    const char *path = getenv("NEUROFUZZ_MAGMA_SHM");
    if (path && path[0] != '\0') {
        int fd = open(path, O_RDWR | O_CREAT, 0600);
        if (fd >= 0) {
            if (ftruncate(fd, (off_t)sizeof(NfMagmaTable)) == 0) {
                void *p = mmap(NULL, sizeof(NfMagmaTable), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                if (p != MAP_FAILED) {
                    g_nf_table = (NfMagmaTable *)p;
                }
            }
            close(fd);
        }
    }
    if (!g_nf_table) {
        void *p = mmap(NULL, sizeof(NfMagmaTable), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
            g_nf_table = (NfMagmaTable *)p;
        }
    }
}

void magma_log(const char *bug, int condition) {
    if (!bug || !g_nf_table) {
        return;
    }
    NfMagmaTable *t = g_nf_table;
    uint32_t n = __atomic_load_n(&t->count, __ATOMIC_ACQUIRE);
    for (uint32_t i = 0; i < n && i < NF_MAX_BUGS; ++i) {
        if (strncmp(t->slots[i].name, bug, NF_NAME_LEN - 1) == 0) {
            __atomic_fetch_add(&t->slots[i].reached, 1, __ATOMIC_RELAXED);
            if (condition) {
                __atomic_fetch_add(&t->slots[i].triggered, 1, __ATOMIC_RELAXED);
            }
            return;
        }
    }
    while (__atomic_exchange_n(&t->lock, 1u, __ATOMIC_ACQUIRE) != 0u) {}
    n = t->count;
    int idx = -1;
    for (uint32_t i = 0; i < n && i < NF_MAX_BUGS; ++i) {
        if (strncmp(t->slots[i].name, bug, NF_NAME_LEN - 1) == 0) {
            idx = (int)i;
            break;
        }
    }
    if (idx < 0 && n < NF_MAX_BUGS) {
        idx = (int)n;
        memset(t->slots[idx].name, 0, NF_NAME_LEN);
        strncpy(t->slots[idx].name, bug, NF_NAME_LEN - 1);
        t->slots[idx].reached = 0;
        t->slots[idx].triggered = 0;
        __atomic_store_n(&t->count, n + 1u, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&t->lock, 0u, __ATOMIC_RELEASE);
    if (idx >= 0) {
        __atomic_fetch_add(&t->slots[idx].reached, 1, __ATOMIC_RELAXED);
        if (condition) {
            __atomic_fetch_add(&t->slots[idx].triggered, 1, __ATOMIC_RELAXED);
        }
    }
}

int magma_and(int a, int b) { return a && b; }
int magma_or(int a, int b) { return a || b; }
"""


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _run_capture(cmd: list[str]) -> str:
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return ((res.stdout or "") + "\n" + (res.stderr or "")).strip()


def _read_magma_shm(shm_path: Path) -> dict[str, dict[str, int]]:
    if not shm_path.is_file():
        return {}
    raw = shm_path.read_bytes()
    if len(raw) < 8:
        return {}
    count = min(struct.unpack_from("<I", raw, 0)[0], NF_MAX_BUGS)
    bugs: dict[str, dict[str, int]] = {}
    for i in range(count):
        off = 8 + i * NF_SLOT_SIZE
        if off + NF_SLOT_SIZE > len(raw):
            break
        name_bytes, reached, triggered = struct.unpack_from(NF_SLOT_FMT, raw, off)
        name = name_bytes.split(b"\x00", 1)[0].decode("ascii", errors="replace").strip()
        if name:
            bugs[name] = {"reached": int(reached), "triggered": int(triggered)}
    return bugs


def _clone_magma(dest: Path) -> str:
    if dest.exists():
        shutil.rmtree(dest)
    res = subprocess.run(
        ["git", "clone", "--depth", "1", "--branch", "v1.3", "https://github.com/HexHive/magma.git", str(dest)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/HexHive/magma.git", str(dest)],
            check=True,
        )
    return subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=dest,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _apply_magma_patches(magma_dir: Path, target: str) -> dict[str, int]:
    tdir = magma_dir / "targets" / target
    repo_dir = tdir / "repo"
    env = os.environ.copy()
    env["TARGET"] = str(tdir)
    env["MAGMA"] = str(magma_dir / "magma")

    _log(f"[{target}] Running Magma fetch.sh...")
    subprocess.run(["bash", str(tdir / "fetch.sh")], cwd=tdir, env=env, check=True)

    counts = {"setup_patches": 0, "bug_patches": 0, "failed_patches": 0}
    for kind, key in (("setup", "setup_patches"), ("bugs", "bug_patches")):
        pdir = tdir / "patches" / kind
        if not pdir.is_dir():
            continue
        for patch in sorted(pdir.glob("*.patch")):
            patch_text = patch.read_text(encoding="utf-8")
            if kind == "bugs":
                patch_text = patch_text.replace("%MAGMA_BUG%", patch.stem)
            r = subprocess.run(
                ["git", "apply", "--whitespace=nowarn", "-"],
                input=patch_text,
                cwd=repo_dir,
                capture_output=True,
                text=True,
                check=False,
            )
            if r.returncode == 0:
                counts[key] += 1
            else:
                r2 = subprocess.run(
                    ["patch", "-p1", "-N"],
                    input=patch_text,
                    cwd=repo_dir,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if r2.returncode == 0:
                    counts[key] += 1
                else:
                    counts["failed_patches"] += 1
                    raise RuntimeError(
                        f"[{target}] Magma patch failed: {patch.name}\n"
                        f"git apply stderr: {(r.stderr or '').strip()}\n"
                        f"patch -p1 stderr: {(r2.stderr or '').strip()}\n"
                        f"patch -p1 stdout: {(r2.stdout or '').strip()}"
                    )
    return counts


def _compile_canary_object(out_obj: Path) -> Path:
    src = out_obj.with_suffix(".c")
    src.write_text(NF_MAGMA_CANARY_C, encoding="utf-8")
    subprocess.run(["clang", "-O2", "-c", str(src), "-o", str(out_obj)], check=True)
    return out_obj


def _find_canary_header(magma_dir: Path) -> Path:
    cand = magma_dir / "magma/src/canary.h"
    if cand.is_file():
        return cand
    hits = sorted((magma_dir / "magma").rglob("canary.h"))
    if hits:
        return hits[0]
    raise FileNotFoundError(f"canary.h not found under {magma_dir / 'magma'}")


def _find_driver_source(tdir: Path, stem: str) -> Path:
    for pat in (f"**/{stem}.cc", f"**/{stem}.cpp", f"**/{stem}.c"):
        hits = sorted(tdir.glob(pat))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"Magma driver source for {stem} not found under {tdir}")


def _stage_seeds(magma_dir: Path, target: str, limit: int = 64) -> Path:
    corpus_dir = magma_dir / "targets" / target / MAGMA_TARGETS[target]["corpus_subdir"]
    seed_staging = Path(f"/tmp/magma_seeds/{target}")
    if seed_staging.exists():
        shutil.rmtree(seed_staging)
    seed_staging.mkdir(parents=True, exist_ok=True)
    seed_files = sorted(p for p in corpus_dir.iterdir() if p.is_file()) if corpus_dir.is_dir() else []
    for sf in seed_files[:limit]:
        shutil.copy2(sf, seed_staging / sf.name)
    if not any(seed_staging.iterdir()):
        (seed_staging / "seed0.bin").write_bytes(
            b"\x89PNG\r\n\x1a\n" if target == "libpng" else b"<a/>"
        )
    return seed_staging


def _build_magma_neurofuzz(
    work_root: Path,
    magma_dir: Path,
    target: str,
    canary_obj: Path,
) -> tuple[Path, Path]:
    """Compiles Magma canary-patched static lib and links it into NeuroFuzz."""
    tdir = magma_dir / "targets" / target
    repo_dir = tdir / "repo"
    canary_h = _find_canary_header(magma_dir)
    magma_inc = canary_h.parent

    common_flags = (
        f"-O2 -fsanitize-coverage=trace-pc-guard -DMAGMA_ENABLE_CANARIES "
        f"-I{magma_inc} -include {canary_h}"
    )
    build_env = os.environ.copy()
    build_env["CC"] = "clang"
    build_env["CXX"] = "clang++"
    build_env["CFLAGS"] = common_flags
    build_env["CXXFLAGS"] = common_flags
    build_env["GTKDOCIZE"] = "echo"

    if target == "libpng":
        _log("[libpng] Building canary-instrumented libpng16.a...")
        subprocess.run(["autoreconf", "-f", "-i"], cwd=repo_dir, env=build_env, check=True)
        subprocess.run(
            ["./configure", "--with-libpng-prefix=MAGMA_", "--disable-shared"],
            cwd=repo_dir,
            env=build_env,
            check=True,
        )
        subprocess.run(["make", "-j4", "clean"], cwd=repo_dir, env=build_env, check=True)
        subprocess.run(["make", "-j4", "libpng16.la"], cwd=repo_dir, env=build_env, check=True)
        static_lib = repo_dir / ".libs/libpng16.a"
        driver_src = _find_driver_source(tdir, MAGMA_TARGETS[target]["driver"])
        ext_includes = f"{repo_dir}:{magma_inc}"
        ext_libs = (
            f"{static_lib} {canary_obj} -lz "
            "-Wl,--undefined=__sanitizer_cov_trace_pc_guard "
            "-Wl,--undefined=__sanitizer_cov_trace_pc_guard_init"
        )
    elif target == "libxml2":
        _log("[libxml2] Building canary-instrumented libxml2.a...")
        autogen = repo_dir / "autogen.sh"
        cfg_flags = [
            "--with-http=no",
            "--with-python=no",
            "--with-lzma=yes",
            "--with-threads=no",
            "--disable-shared",
        ]
        if autogen.is_file():
            subprocess.run(["bash", str(autogen), *cfg_flags], cwd=repo_dir, env=build_env, check=True)
        else:
            subprocess.run(["autoreconf", "-f", "-i"], cwd=repo_dir, env=build_env, check=True)
            subprocess.run(["./configure", *cfg_flags], cwd=repo_dir, env=build_env, check=True)
        subprocess.run(["make", "-j4", "clean"], cwd=repo_dir, env=build_env, check=True)
        subprocess.run(["make", "-j4", "libxml2.la"], cwd=repo_dir, env=build_env, check=True)
        static_lib = repo_dir / ".libs/libxml2.a"
        driver_src = _find_driver_source(tdir, MAGMA_TARGETS[target]["driver"])
        ext_includes = f"{repo_dir}/include:{repo_dir}:{tdir}/src:{magma_inc}"
        ext_libs = (
            f"{static_lib} {canary_obj} -llzma -lz -lm "
            "-Wl,--undefined=__sanitizer_cov_trace_pc_guard "
            "-Wl,--undefined=__sanitizer_cov_trace_pc_guard_init"
        )
    else:
        raise ValueError(f"Unsupported Magma target: {target}")

    if not static_lib.is_file():
        raise FileNotFoundError(f"Expected static archive missing: {static_lib}")

    _log(f"[{target}] Linking NeuroFuzz against {driver_src.name} + {static_lib.name}...")
    cargo_env = os.environ.copy()
    cargo_env["NEUROFUZZ_TARGET"] = "external"
    cargo_env["NEUROFUZZ_HARNESS_API"] = "libfuzzer"
    cargo_env["NEUROFUZZ_SANITIZER"] = "none"
    cargo_env["NEUROFUZZ_EXTERNAL_SOURCES"] = str(driver_src)
    cargo_env["NEUROFUZZ_EXTERNAL_INCLUDES"] = ext_includes
    cargo_env["NEUROFUZZ_EXTERNAL_CFLAGS"] = f"-DMAGMA_ENABLE_CANARIES -include {canary_h}"
    cargo_env["NEUROFUZZ_EXTERNAL_LIBS"] = ext_libs

    target_dir = Path(f"/tmp/cargo_target_{target}")
    cargo_env["CARGO_TARGET_DIR"] = str(target_dir)
    subprocess.run(
        ["cargo", "build", "--release", "-j", "4"],
        cwd=work_root / "rust_core",
        env=cargo_env,
        check=True,
    )
    bin_path = target_dir / "release/neurofuzz"
    if not bin_path.is_file():
        raise FileNotFoundError(f"Compiled neurofuzz binary missing: {bin_path}")
    return bin_path, driver_src


def _find_llama_server() -> Path:
    for cand in (
        Path("/opt/llama/bin/llama-server"),
        Path("/opt/llama.cpp/build/bin/llama-server"),
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("llama-server binary not found")


def _probe_gpu_environment() -> dict:
    server_bin = _find_llama_server()
    cuda_so = Path("/opt/llama/bin/libggml-cuda.so")
    return {
        "nvidia_smi": _run_capture(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]),
        "llama_list_devices": _run_capture([str(server_bin), "--list-devices"]),
        "cuda_so_exists": cuda_so.is_file(),
        "cuda_so_ldd_missing": [
            line.strip()
            for line in (_run_capture(["ldd", str(cuda_so)]) if cuda_so.is_file() else "").splitlines()
            if "not found" in line
        ],
    }


def _start_llama_server(gguf: Path, port: int, log_path: Path) -> subprocess.Popen:
    server_bin = _find_llama_server()
    cmd = [
        str(server_bin),
        "-m",
        str(gguf),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        "99",
        "-c",
        "2048",
        "-t",
        "4",
        "-tb",
        "4",
        "--parallel",
        "1",
    ]
    log_fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="ignore")[-1200:]
            raise RuntimeError(f"llama-server exited early (rc={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                if resp.status == 200:
                    t_warm = time.monotonic()
                    warm_body = json.dumps(
                        {
                            "model": "strategist",
                            "messages": [{"role": "user", "content": "warmup"}],
                            "max_tokens": 8,
                            "temperature": 0.0,
                        }
                    ).encode("utf-8")
                    warm_req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/v1/chat/completions",
                        data=warm_body,
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(warm_req, timeout=150) as wresp:
                        wresp.read()
                    _log(f"llama-server CUDA warmup completed in {time.monotonic() - t_warm:.1f}s")
                    return proc
        except Exception:
            pass
        time.sleep(0.4)
    proc.terminate()
    raise TimeoutError("llama-server timed out waiting for /health")


def _train_brain1_for_magma_target(
    work_root: Path,
    nf_bin: Path,
    target: str,
    seeds_dir: Path,
    dict_path: Path | None,
    warmup_minutes: float = 0.5,
    epochs: int = 15,
) -> Path:
    base = Path(f"/tmp/magma_brain1/{target}")
    warmup_dir = base / "warmup"
    prep_dir = base / "prep"
    train_dir = base / "train"
    onnx_out = base / "reflex.onnx"
    for d in (warmup_dir, prep_dir, train_dir):
        d.mkdir(parents=True, exist_ok=True)

    _log(f"[{target}] Brain 1 warmup ({warmup_minutes}m)...")
    wcmd = [
        str(nf_bin),
        "warmup",
        "--seeds",
        str(seeds_dir),
        "--out",
        str(warmup_dir),
        "--minutes",
        str(warmup_minutes),
        "--seed",
        "42",
        "--max-pairs",
        "4000",
        "--mode",
        "forkserver",
    ]
    if dict_path and dict_path.is_file():
        wcmd.extend(["--dict", str(dict_path)])
    subprocess.run(wcmd, check=True)

    _log(f"[{target}] Brain 1 preprocess + train ({epochs} epochs) + ONNX export...")
    py_ml_dir = work_root / "py_ml"
    py_env = os.environ.copy()
    py_env["PYTHONPATH"] = f"{py_ml_dir}:{py_ml_dir / 'src'}"
    subprocess.run(
        [
            "python3",
            str(py_ml_dir / "src/preprocess.py"),
            "--input-dir",
            str(warmup_dir),
            "--out-dir",
            str(prep_dir),
            "--seed",
            "42",
        ],
        cwd=py_ml_dir,
        env=py_env,
        check=True,
    )
    subprocess.run(
        [
            "python3",
            str(py_ml_dir / "src/train.py"),
            "--dataset",
            str(prep_dir / "dataset.npz"),
            "--out-dir",
            str(train_dir),
            "--epochs",
            str(epochs),
            "--seed",
            "42",
        ],
        cwd=py_ml_dir,
        env=py_env,
        check=True,
    )
    subprocess.run(
        [
            "python3",
            str(py_ml_dir / "src/export_onnx.py"),
            "--weights",
            str(train_dir / "reflex_weights.pt"),
            "--out",
            str(onnx_out),
            "--edge-map",
            str(prep_dir / "edge_map.json"),
            "--max-size-mb",
            "64",
        ],
        cwd=py_ml_dir,
        env=py_env,
        check=True,
    )
    return onnx_out


def _parse_fuzz_metrics(output_text: str) -> dict[str, float | int]:
    metrics: dict[str, float | int] = {
        "total_execs": 0,
        "execs_per_sec": 0.0,
        "total_edges": 0,
        "corpus_seeds": 0,
        "unique_crashes": 0,
        "saliency_calls": 0,
        "saliency_cache_hits": 0,
    }
    for line in output_text.splitlines():
        if "total_edges=" in line:
            for key, pat, cast in (
                ("execs_per_sec", r"execs_per_sec=([\d.]+)", float),
                ("total_edges", r"total_edges=(\d+)", int),
            ):
                m = re.search(pat, line)
                if m:
                    metrics[key] = cast(m.group(1))
        if line.startswith("fuzz complete:") or line.startswith("warmup complete:"):
            for key, pat in (
                ("total_execs", r"total_execs=(\d+)"),
                ("corpus_seeds", r"corpus_seeds=(\d+)"),
                ("unique_crashes", r"unique_crashes=(\d+)"),
                ("saliency_calls", r"saliency_calls=(\d+)"),
                ("saliency_cache_hits", r"saliency_cache_hits=(\d+)"),
            ):
                m = re.search(pat, line)
                if m:
                    metrics[key] = int(m.group(1))
    return metrics


@app.function(
    image=gpu_eval_image,
    gpu="T4",
    cpu=4.0,
    memory=8192,
    timeout=1800,
    volumes={"/vol": vol},
)
def run_magma_smoke(targets: list[str] | None = None, version: str = "v2.1.0") -> dict:
    """Fast (~3-4 min) fail-fast gate: GPU/CUDA probe + Magma linkage + 10s canary warmup."""
    vol.reload()
    target_list = targets or ["libpng", "libxml2"]

    work_root = Path("/tmp/work_magma")
    if work_root.exists():
        shutil.rmtree(work_root)
    shutil.copytree("/src/neurofuzz", work_root)

    gpu_probe = _probe_gpu_environment()
    _log(f"GPU probe: {json.dumps(gpu_probe)}")

    gguf = Path(
        f"/vol/models/universal/strategist/{version}/neurofuzz-strategist-universal-{version}-q4_k_m.gguf"
    )
    if not gguf.is_file():
        raise FileNotFoundError(f"Universal GGUF not found: {gguf}")

    # 1. Verify llama-server CUDA offload + realistic full-context 512-token inference
    srv_log = Path("/tmp/magma_smoke_llama_server.log")
    proc = _start_llama_server(gguf, SERVER_PORT, srv_log)
    server_url = f"http://127.0.0.1:{SERVER_PORT}"
    brain2_checks: dict[str, dict] = {}
    try:
        for target in target_list:
            ctx_obj = {
                "target": target,
                "coverage": {"total_edges": 120, "stall_sec": 15, "corpus_seeds": 8},
                "existing_tokens": ["IHDR", "IDAT"] if target == "libpng" else ["<?xml", "<!DOCTYPE"],
                "stalled_corpus_samples_hex": [
                    "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de"
                    if target == "libpng"
                    else "3c3f786d6c2076657273696f6e3d22312e30223f3e3c726f6f742f3e"
                ],
                "harness_excerpt": (
                    "png_create_read_struct(); png_read_info(); png_read_image();"
                    if target == "libpng"
                    else "xmlReadMemory(data, size, \"noname.xml\", NULL, XML_PARSE_RECOVER);"
                ),
            }
            ctx_p = Path(f"/tmp/smoke_ctx_{target}.json")
            out_p = Path(f"/tmp/smoke_out_{target}.json")
            meta_p = Path(f"/tmp/smoke_meta_{target}.jsonl")
            ctx_p.write_text(json.dumps(ctx_obj), encoding="utf-8")

            t0 = time.monotonic()
            subprocess.run(
                [
                    "python3",
                    str(work_root / "py_ml/src/strategist_infer.py"),
                    "--context",
                    str(ctx_p),
                    "--out",
                    str(out_p),
                    "--server-url",
                    server_url,
                    "--max-tokens",
                    "512",
                    "--timeout",
                    "60",
                    "--strict-gguf",
                    "--meta-jsonl",
                    str(meta_p),
                ],
                check=True,
            )
            ms = round((time.monotonic() - t0) * 1000.0, 1)
            meta_rec = json.loads(meta_p.read_text(encoding="utf-8").splitlines()[-1])
            payload = json.loads(out_p.read_text(encoding="utf-8"))
            brain2_checks[target] = {
                "source": meta_rec.get("source"),
                "error": meta_rec.get("error"),
                "latency_ms": ms,
                "tokens": payload.get("tokens", [])[:6],
                "seeds_count": len(payload.get("seeds_hex", [])),
            }
            _log(f"[{target}] Brain 2 smoke: {brain2_checks[target]}")
            if brain2_checks[target]["source"] != "gguf" or brain2_checks[target]["error"]:
                raise RuntimeError(
                    f"[{target}] Brain 2 smoke check failed strict GGUF verification: {brain2_checks[target]}"
                )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    srv_text = srv_log.read_text(encoding="utf-8", errors="ignore")
    srv_lines = srv_text.splitlines()

    # 2. Build both Magma canary-linked neurofuzz binaries + run 10s forkserver warmup gate
    magma_dir = Path("/tmp/magma")
    magma_rev = _clone_magma(magma_dir)
    canary_obj = _compile_canary_object(Path("/tmp/nf_magma_canary.o"))

    bin_cache_dir = Path("/vol/eval/magma_v1_3/bin")
    bin_cache_dir.mkdir(parents=True, exist_ok=True)
    target_gates: dict[str, dict] = {}

    for target in target_list:
        patch_stats = _apply_magma_patches(magma_dir, target)
        nf_bin, driver_src = _build_magma_neurofuzz(work_root, magma_dir, target, canary_obj)
        cached_bin = bin_cache_dir / f"neurofuzz_{target}"

        seeds_dir = _stage_seeds(magma_dir, target, limit=32)
        warmup_out = Path(f"/tmp/smoke_warmup/{target}")
        if warmup_out.exists():
            shutil.rmtree(warmup_out)
        warmup_out.mkdir(parents=True, exist_ok=True)
        shm_path = warmup_out / "magma_canaries.bin"
        shm_path.write_bytes(b"\x00" * NF_TABLE_SIZE)

        run_env = os.environ.copy()
        run_env["NEUROFUZZ_MAGMA_SHM"] = str(shm_path)
        res = subprocess.run(
            [
                str(nf_bin),
                "warmup",
                "--seeds",
                str(seeds_dir),
                "--out",
                str(warmup_out),
                "--minutes",
                "0.17",
                "--seed",
                "42",
                "--max-pairs",
                "500",
                "--mode",
                "forkserver",
            ],
            env=run_env,
            capture_output=True,
            text=True,
            check=False,
        )
        combined = (res.stdout or "") + "\n" + (res.stderr or "")
        metrics = _parse_fuzz_metrics(combined)
        bugs = _read_magma_shm(shm_path)
        reached = sorted(k for k, v in bugs.items() if v["reached"] > 0)
        triggered = sorted(k for k, v in bugs.items() if v["triggered"] > 0)

        _log(
            f"[{target}] Smoke gate: rc={res.returncode} edges={metrics['total_edges']} "
            f"execs/s={metrics['execs_per_sec']} reached={len(reached)} ({reached}) triggered={triggered}"
        )
        if res.returncode != 0 or metrics["total_edges"] <= 0 or len(reached) <= 0:
            raise RuntimeError(
                f"[{target}] Magma smoke gate failed (binary not cached): "
                f"rc={res.returncode} edges={metrics['total_edges']} "
                f"bugs_reached={len(reached)} stderr_tail={combined[-600:]}"
            )
        shutil.copy2(nf_bin, cached_bin)
        os.chmod(cached_bin, 0o755)
        target_gates[target] = {
            "driver_source": driver_src.name,
            "patch_stats": patch_stats,
            "cached_bin": str(cached_bin),
            "warmup_rc": res.returncode,
            "total_edges": metrics["total_edges"],
            "execs_per_sec": metrics["execs_per_sec"],
            "bugs_reached_count": len(reached),
            "bugs_triggered_count": len(triggered),
            "bugs_reached": reached,
            "bugs_triggered": triggered,
            "stderr_tail": "",
        }

    report = {
        "magma_rev": magma_rev,
        "version": version,
        "gpu_probe": gpu_probe,
        "llama_server_head": srv_lines[:35],
        "llama_server_tail": srv_lines[-35:],
        "brain2_checks": brain2_checks,
        "target_gates": target_gates,
    }
    out_path = Path("/vol/eval/magma_v1_3/smoke_gate_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    return report


@app.function(
    image=gpu_eval_image,
    gpu="T4",
    cpu=4.0,
    memory=8192,
    timeout=7200,
    volumes={"/vol": vol},
)
def run_magma_bench(
    targets: list[str] | None = None,
    version: str = "v2.1.0",
    seeds: list[int] | None = None,
    minutes: float = 2.5,
    stall_sec: int = 15,
    plateau_edges: int = 10,
    cold_start: bool = False,
    rebuild_bins: bool = False,
    out_name: str = "bench_summary.json",
) -> dict:
    """Step 3B 4-arm benchmark reusing cached Magma binaries when present."""
    vol.reload()
    target_list = targets or ["libpng", "libxml2"]
    seed_list = seeds or [42]

    work_root = Path("/tmp/work_magma")
    if work_root.exists():
        shutil.rmtree(work_root)
    shutil.copytree("/src/neurofuzz", work_root)

    magma_dir = Path("/tmp/magma")
    magma_rev = _clone_magma(magma_dir)
    canary_obj = _compile_canary_object(Path("/tmp/nf_magma_canary.o"))

    gguf = Path(
        f"/vol/models/universal/strategist/{version}/neurofuzz-strategist-universal-{version}-q4_k_m.gguf"
    )
    if not gguf.is_file():
        raise FileNotFoundError(f"Universal GGUF not found: {gguf}")

    srv_log = Path("/tmp/magma_bench_llama_server.log")
    proc = _start_llama_server(gguf, SERVER_PORT, srv_log)
    server_url = f"http://127.0.0.1:{SERVER_PORT}"
    arms = ("havoc_only", "brain1_reflex", "brain1_heuristic", "brain1_universal_brain2")
    bench_results: dict[str, dict] = {}

    try:
        for target in target_list:
            if target not in MAGMA_TARGETS:
                raise ValueError(f"Unsupported Magma target: {target}")
            cached_bin = Path(f"/vol/eval/magma_v1_3/bin/neurofuzz_{target}")
            if cached_bin.is_file() and not rebuild_bins:
                nf_bin = Path(f"/tmp/neurofuzz_{target}")
                shutil.copy2(cached_bin, nf_bin)
                os.chmod(nf_bin, 0o755)
                patch_stats = {"reused_cached_bin": 1}
                _log(f"[{target}] Reusing verified Magma binary from {cached_bin}")
            else:
                patch_stats = _apply_magma_patches(magma_dir, target)
                nf_bin, _ = _build_magma_neurofuzz(work_root, magma_dir, target, canary_obj)
                cached_bin.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(nf_bin, cached_bin)
                os.chmod(cached_bin, 0o755)
                vol.commit()
                _log(f"[{target}] Rebuilt and refreshed cached binary at {cached_bin}")

            if cold_start:
                seed_staging = Path(f"/tmp/magma_cold_seeds/{target}")
                if seed_staging.exists():
                    shutil.rmtree(seed_staging)
                seed_staging.mkdir(parents=True, exist_ok=True)
                if target == "libpng":
                    (seed_staging / "stub.png").write_bytes(b"\x89PNG\r\n\x1a\n")
                else:
                    (seed_staging / "stub.xml").write_bytes(b"<a/>")
                dict_path = None
            else:
                seed_staging = _stage_seeds(magma_dir, target, limit=64)
                dict_cand = work_root / "targets" / target / f"{target}.dict"
                dict_path = dict_cand if dict_cand.is_file() else None

            reflex_onnx = _train_brain1_for_magma_target(
                work_root=work_root,
                nf_bin=nf_bin,
                target=target,
                seeds_dir=seed_staging,
                dict_path=dict_path,
                warmup_minutes=0.5,
                epochs=15,
            )

            target_arm_rows: dict[str, list[dict]] = {a: [] for a in arms}
            for seed in seed_list:
                for arm in arms:
                    out_dir = Path(f"/tmp/magma_out/{target}/{arm}/seed_{seed}")
                    if out_dir.exists():
                        shutil.rmtree(out_dir)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    meta_jsonl = out_dir / "strategist_calls.jsonl"
                    shm_path = out_dir / "magma_canaries.bin"
                    shm_path.write_bytes(b"\x00" * NF_TABLE_SIZE)

                    cmd = [
                        str(nf_bin),
                        "fuzz",
                        "--seeds",
                        str(seed_staging),
                        "--model",
                        str(reflex_onnx),
                        "--crashes",
                        str(out_dir / "crashes"),
                        "--minutes",
                        str(minutes),
                        "--seed",
                        str(seed),
                        "--target-name",
                        target,
                        "--mode",
                        "forkserver",
                    ]
                    if dict_path is not None:
                        cmd.extend(["--dict", str(dict_path)])

                    run_env = os.environ.copy()
                    run_env["NEUROFUZZ_MAGMA_SHM"] = str(shm_path)
                    if arm == "havoc_only":
                        run_env["NEUROFUZZ_HAVOC_ONLY"] = "1"
                    elif arm in ("brain1_heuristic", "brain1_universal_brain2"):
                        server_flag = f" --server-url {server_url}" if arm == "brain1_universal_brain2" else ""
                        cmd.extend(
                            [
                                "--stall-sec",
                                str(stall_sec),
                                "--plateau-edges",
                                str(plateau_edges),
                                "--strategist-cmd",
                                f"python3 {work_root}/py_ml/src/strategist_infer.py "
                                f"--context {{context}} --out {{out}}"
                                f"{server_flag} --max-tokens 512 --timeout 60 --meta-jsonl {meta_jsonl}",
                            ]
                        )

                    t0 = time.monotonic()
                    res = subprocess.run(cmd, env=run_env, capture_output=True, text=True, check=False)
                    elapsed = round(time.monotonic() - t0, 2)
                    combined = (res.stdout or "") + "\n" + (res.stderr or "")
                    metrics = _parse_fuzz_metrics(combined)
                    bugs = _read_magma_shm(shm_path)

                    strat_calls = strat_gguf = strat_fb = 0
                    last_err = None
                    if meta_jsonl.is_file():
                        for line in meta_jsonl.read_text(encoding="utf-8").splitlines():
                            if not line.strip():
                                continue
                            strat_calls += 1
                            rec = json.loads(line)
                            if rec.get("source") == "gguf":
                                strat_gguf += 1
                            elif rec.get("source") == "heuristic_fallback":
                                strat_fb += 1
                                last_err = rec.get("error")

                    injected_seeds = sum(
                        int(m.group(1))
                        for m in re.finditer(r"injected seeds=(\d+) tokens=(\d+)", combined)
                    )
                    injected_tokens = sum(
                        int(m.group(2))
                        for m in re.finditer(r"injected seeds=(\d+) tokens=(\d+)", combined)
                    )
                    reached_ids = sorted(k for k, v in bugs.items() if v["reached"] > 0)
                    triggered_ids = sorted(k for k, v in bugs.items() if v["triggered"] > 0)
                    row = {
                        "seed": seed,
                        "rc": res.returncode,
                        "elapsed_sec": elapsed,
                        "strategist_calls": strat_calls,
                        "strategist_gguf_direct": strat_gguf,
                        "strategist_fallbacks": strat_fb,
                        "strategist_seeds_injected": injected_seeds,
                        "strategist_tokens_injected": injected_tokens,
                        "last_strategist_error": last_err,
                        "bugs_reached_count": len(reached_ids),
                        "bugs_triggered_count": len(triggered_ids),
                        "bugs_reached": reached_ids,
                        "bugs_triggered": triggered_ids,
                        "bug_counters": bugs,
                        **metrics,
                    }
                    if res.returncode != 0:
                        row["stderr_tail"] = combined[-800:]
                    target_arm_rows[arm].append(row)
                    _log(
                        f"[{target} s={seed} {arm}] rc={res.returncode} edges={metrics['total_edges']} "
                        f"execs/s={metrics['execs_per_sec']} reached={len(reached_ids)} "
                        f"triggered={len(triggered_ids)} ({triggered_ids}) "
                        f"strat={strat_calls}(gguf={strat_gguf},fb={strat_fb})"
                    )

            bench_results[target] = {
                "patch_stats": patch_stats,
                "arms": target_arm_rows,
            }
    finally:
        srv_tail = srv_log.read_text(encoding="utf-8", errors="ignore")[-2000:] if srv_log.is_file() else ""
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    summary = {
        "magma_rev": magma_rev,
        "version": version,
        "cold_start": cold_start,
        "seeds": seed_list,
        "minutes_per_run": minutes,
        "stall_sec": stall_sec,
        "plateau_edges": plateau_edges,
        "targets": bench_results,
        "llama_server_log_tail": srv_tail,
    }
    out_path = Path("/vol/eval/magma_v1_3") / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    return summary


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    targets: str = "libpng,libxml2",
    version: str = "v2.1.0",
    seeds: str = "42",
    minutes: float = 2.5,
    stall_sec: int = 15,
    plateau_edges: int = 10,
    cold_start: bool = False,
    rebuild_bins: bool = False,
    out_name: str = "bench_summary.json",
    spawn: bool = False,
) -> None:
    """Run Magma v1.3 smoke or benchmark job (blocking by default; pass --spawn with `modal run --detach`)."""
    target_list = [t.strip() for t in targets.split(",") if t.strip()]
    seed_list = [int(s) for s in seeds.split(",") if s.strip()]
    if mode == "smoke":
        if spawn:
            call = run_magma_smoke.spawn(targets=target_list, version=version)
            print(f"SPAWNED_CALL_ID={call.object_id}", flush=True)
            print("Spawned async run (use `modal run --detach ... --spawn` to disconnect safely).", flush=True)
            print("Result path on neurofuzz-vol: /eval/magma_v1_3/smoke_gate_report.json", flush=True)
        else:
            print(json.dumps(run_magma_smoke.remote(targets=target_list, version=version), indent=2), flush=True)
    elif mode == "bench":
        kwargs = dict(
            targets=target_list,
            version=version,
            seeds=seed_list,
            minutes=minutes,
            stall_sec=stall_sec,
            plateau_edges=plateau_edges,
            cold_start=cold_start,
            rebuild_bins=rebuild_bins,
            out_name=out_name,
        )
        if spawn:
            call = run_magma_bench.spawn(**kwargs)
            print(f"SPAWNED_CALL_ID={call.object_id}", flush=True)
            print("Spawned async run (use `modal run --detach ... --spawn` to disconnect safely).", flush=True)
            print(f"Result path on neurofuzz-vol: /eval/magma_v1_3/{out_name}", flush=True)
        else:
            print(json.dumps(run_magma_bench.remote(**kwargs), indent=2), flush=True)
    else:
        raise ValueError(f"Unsupported mode: {mode}")
