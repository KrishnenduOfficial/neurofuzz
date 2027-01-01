"""Step 3A/3B: Fully detached Modal runner for HexHive Magma v1.3 (libpng, libxml2)."""

from __future__ import annotations

import json
import os
import re
import shutil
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
        "&& find /tmp/llama_dl -type f \( -name 'llama-server' -o -name 'llama-cli' -o -name '*.so*' \) -exec cp -a {} /opt/llama/bin/ \; "
        "&& find /tmp/llama_dl -type l -name '*.so*' -exec cp -a {} /opt/llama/bin/ \; "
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
        "zlib1g-dev",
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


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _clone_magma(dest: Path) -> str:
    if dest.exists():
        shutil.rmtree(dest)
    # Try v1.3 tag first; fall back to default branch if tag naming differs
    res = subprocess.run(
        ["git", "clone", "--depth", "1", "--branch", "v1.3", "https://github.com/HexHive/magma.git", str(dest)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        _log("Tag v1.3 not found directly; cloning HexHive/magma default branch...")
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/HexHive/magma.git", str(dest)],
            check=True,
        )
    rev = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=dest,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return rev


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
            r = subprocess.run(
                ["git", "apply", "--whitespace=nowarn", str(patch)],
                cwd=repo_dir,
                capture_output=True,
                text=True,
                check=False,
            )
            if r.returncode == 0:
                counts[key] += 1
            else:
                # Fallback to GNU patch -p1 for non-git diffs
                r2 = subprocess.run(
                    ["patch", "-p1", "-N", "-i", str(patch)],
                    cwd=repo_dir,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if r2.returncode == 0:
                    counts[key] += 1
                else:
                    counts["failed_patches"] += 1
                    _log(f"[{target}] WARN: patch failed: {patch.name}")
    return counts


def _find_llama_server() -> Path:
    for cand in (
        Path("/opt/llama.cpp/build/bin/llama-server"),
        Path("/opt/llama/bin/llama-server"),
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("llama-server binary not found")


def _start_llama_server(gguf: Path, port: int) -> subprocess.Popen:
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
        "--parallel",
        "1",
    ]
    log_fh = Path("/tmp/magma_llama_server.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + 90.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = Path("/tmp/magma_llama_server.log").read_text(encoding="utf-8", errors="ignore")[-800:]
            raise RuntimeError(f"llama-server exited early (rc={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                if resp.status == 200:
                    return proc
        except Exception:
            pass
        time.sleep(0.4)
    proc.terminate()
    raise TimeoutError("llama-server timed out waiting for /health")


@app.function(
    image=gpu_eval_image,
    gpu="T4",
    cpu=4.0,
    memory=8192,
    timeout=3600,
    volumes={"/vol": vol},
)
def run_magma_smoke(targets: list[str] | None = None, version: str = "v2.1.0") -> dict:
    """Step 3A gate: verifies Magma fetch + canary patch application + Universal Brain 2 server."""
    vol.reload()
    target_list = targets or ["libpng", "libxml2"]
    magma_dir = Path("/tmp/magma")
    magma_rev = _clone_magma(magma_dir)
    _log(f"Cloned HexHive/magma @ {magma_rev}")

    gguf = Path(
        f"/vol/models/universal/strategist/{version}/neurofuzz-strategist-universal-{version}-q4_k_m.gguf"
    )
    if not gguf.is_file():
        raise FileNotFoundError(f"Universal GGUF not found: {gguf}")

    target_reports = {}
    for target in target_list:
        if target not in MAGMA_TARGETS:
            raise ValueError(f"Unsupported Magma target: {target}")
        patch_stats = _apply_magma_patches(magma_dir, target)
        tdir = magma_dir / "targets" / target
        corpus_dir = tdir / MAGMA_TARGETS[target]["corpus_subdir"]
        seed_count = len([p for p in corpus_dir.iterdir() if p.is_file()]) if corpus_dir.is_dir() else 0
        target_reports[target] = {
            "driver": MAGMA_TARGETS[target]["driver"],
            "seed_count": seed_count,
            **patch_stats,
        }
        _log(f"[{target}] Smoke ready: {target_reports[target]}")

    # Quick max_tokens=512 sanity check on libpng & libxml2 via persistent CUDA llama-server
    proc = _start_llama_server(gguf, SERVER_PORT)
    server_url = f"http://127.0.0.1:{SERVER_PORT}"
    brain2_checks = {}
    try:
        for target in target_list:
            ctx_p = Path(f"/tmp/smoke_ctx_{target}.json")
            out_p = Path(f"/tmp/smoke_out_{target}.json")
            meta_p = Path(f"/tmp/smoke_meta_{target}.jsonl")
            ctx_p.write_text(
                json.dumps({"target": target, "stalled_corpus_samples_hex": ["89504e470d0a1a0a" if target == "libpng" else "3c612f3e"]}),
                encoding="utf-8",
            )
            t0 = time.monotonic()
            subprocess.run(
                [
                    "python3",
                    "/src/neurofuzz/py_ml/src/strategist_infer.py",
                    "--context",
                    str(ctx_p),
                    "--out",
                    str(out_p),
                    "--server-url",
                    server_url,
                    "--max-tokens",
                    "512",
                    "--timeout",
                    "30",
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
                "latency_ms": ms,
                "tokens": payload.get("tokens", [])[:6],
                "seeds_count": len(payload.get("seeds_hex", [])),
            }
            _log(f"[{target}] Brain 2 (512 tok): {brain2_checks[target]}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    report = {
        "magma_rev": magma_rev,
        "version": version,
        "targets": target_reports,
        "brain2_512_smoke": brain2_checks,
    }
    out_dir = Path("/vol/eval/magma_v1_3")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "smoke_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    return report


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    targets: str = "libpng,libxml2",
    version: str = "v2.1.0",
    wait: bool = False,
) -> None:
    target_list = [t.strip() for t in targets.split(",") if t.strip()]
    if mode != "smoke":
        raise ValueError("Step 3A supports --mode smoke; Step 3B will add --mode bench once smoke passes.")

    if wait:
        res = run_magma_smoke.remote(targets=target_list, version=version)
        print(json.dumps(res, indent=2), flush=True)
    else:
        call = run_magma_smoke.spawn(targets=target_list, version=version)
        print(f"SPAWNED_CALL_ID={call.object_id}", flush=True)
        print("Magma v1.3 Step 3A smoke job is running fully detached on Modal T4.", flush=True)
        print("Result path on neurofuzz-vol: /eval/magma_v1_3/smoke_report.json", flush=True)
