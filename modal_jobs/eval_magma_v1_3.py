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
                    "90",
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



def _parse_magma_canaries(log_text: str) -> dict[str, dict[str, int]]:
    """Extracts per-CVE reached/triggered counters from Magma monitor or canary logs."""
    bugs: dict[str, dict[str, int]] = {}
    for line in log_text.splitlines():
        m = re.search(r"\b(PNG|XML|SSL|SQL|LUA|TIF|PDF)\d{3}\b.*?reached[=:](\d+).*?triggered[=:](\d+)", line, re.I)
        if m:
            bug_id = m.group(1).upper()
            bugs[bug_id] = {"reached": int(m.group(2)), "triggered": int(m.group(3))}
            continue
        m2 = re.search(r"canary.*?\b([A-Z]{3}\d{3})\b.*?(reached|triggered)", line, re.I)
        if m2:
            bug_id = m2.group(1).upper()
            entry = bugs.setdefault(bug_id, {"reached": 0, "triggered": 0})
            entry[m2.group(2).lower()] += 1
    return bugs


def _build_magma_driver(magma_dir: Path, target: str, out_bin: Path) -> dict[str, object]:
    """Compiles Magma target + driver with trace-pc-guard and canary macros enabled."""
    tdir = magma_dir / "targets" / target
    repo_dir = tdir / "repo"
    driver_name = MAGMA_TARGETS[target]["driver"]
    env = os.environ.copy()
    env["TARGET"] = str(tdir)
    env["MAGMA"] = str(magma_dir / "magma")
    env["OUT"] = str(out_bin.parent)
    env["CC"] = "clang"
    env["CXX"] = "clang++"
    env["CFLAGS"] = "-O2 -fsanitize-coverage=trace-pc-guard -DMAGMA_ENABLE_CANARIES"
    env["CXXFLAGS"] = "-O2 -fsanitize-coverage=trace-pc-guard -DMAGMA_ENABLE_CANARIES"
    env["LDFLAGS"] = "-fsanitize-coverage=trace-pc-guard"

    build_sh = tdir / "build.sh"
    if not build_sh.is_file():
        return {"built": False, "reason": "missing build.sh"}

    res = subprocess.run(
        ["bash", str(build_sh)],
        cwd=repo_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    candidates = [
        out_bin,
        out_bin.parent / driver_name,
        *sorted(out_bin.parent.glob("*fuzzer*")),
    ]
    found = next((c for c in candidates if c.is_file() and os.access(c, os.X_OK)), None)
    return {
        "built": found is not None,
        "rc": res.returncode,
        "binary": str(found) if found else None,
        "stderr_tail": (res.stderr or "")[-600:],
    }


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
    minutes: float = 1.5,
    stall_sec: int = 10,
    seed: int = 42,
) -> dict:
    """Step 3B: 4-arm Magma v1.3 benchmark with server log diagnostics & canary parsing."""
    vol.reload()
    target_list = targets or ["libpng", "libxml2"]
    magma_dir = Path("/tmp/magma")
    magma_rev = _clone_magma(magma_dir)
    _log(f"[bench] Cloned HexHive/magma @ {magma_rev}")

    gguf = Path(
        f"/vol/models/universal/strategist/{version}/neurofuzz-strategist-universal-{version}-q4_k_m.gguf"
    )
    if not gguf.is_file():
        raise FileNotFoundError(f"Universal GGUF not found: {gguf}")

    # Build Rust neurofuzz release binary once
    rust_dir = Path("/src/neurofuzz/rust_core")
    rust_work = Path("/tmp/rust_core_bench")
    if rust_work.exists():
        shutil.rmtree(rust_work)
    shutil.copytree(rust_dir, rust_work)
    subprocess.run(["cargo", "build", "--release", "-j", "4"], cwd=rust_work, check=True)
    nf_bin = rust_work / "target/release/neurofuzz"

    proc = _start_llama_server(gguf, SERVER_PORT)
    server_url = f"http://127.0.0.1:{SERVER_PORT}"
    arms = ("havoc_only", "brain1_reflex", "brain1_heuristic", "brain1_universal_brain2")
    target_results: dict[str, dict] = {}

    try:
        for target in target_list:
            patch_stats = _apply_magma_patches(magma_dir, target)
            out_dir = Path(f"/tmp/magma_out/{target}")
            out_dir.mkdir(parents=True, exist_ok=True)
            driver_name = MAGMA_TARGETS[target]["driver"]
            build_info = _build_magma_driver(magma_dir, target, out_dir / driver_name)
            _log(f"[{target}] Driver build: {build_info}")

            corpus_dir = magma_dir / "targets" / target / MAGMA_TARGETS[target]["corpus_subdir"]
            arm_metrics: dict[str, dict] = {}

            for arm in arms:
                arm_dir = out_dir / arm
                arm_dir.mkdir(parents=True, exist_ok=True)
                meta_jsonl = arm_dir / "strategist_calls.jsonl"
                run_log = arm_dir / "fuzz.log"
                cmd = [
                    str(nf_bin),
                    "fuzz",
                    "--seeds",
                    str(corpus_dir),
                    "--crashes",
                    str(arm_dir / "crashes"),
                    "--minutes",
                    str(minutes),
                    "--seed",
                    str(seed),
                    "--target-name",
                    target,
                ]
                model_onnx = Path(f"/src/neurofuzz/models/{target}/reflex.onnx")
                if model_onnx.is_file() and arm != "havoc_only":
                    cmd.extend(["--model", str(model_onnx)])

                env = os.environ.copy()
                if arm == "havoc_only":
                    env["NEUROFUZZ_HAVOC_ONLY"] = "1"
                elif arm in ("brain1_heuristic", "brain1_universal_brain2"):
                    cmd.extend(["--stall-sec", str(stall_sec)])
                    if arm == "brain1_heuristic":
                        cmd.extend([
                            "--strategist-cmd",
                            f"python3 /src/neurofuzz/py_ml/src/strategist_infer.py "
                            f"--context {{context}} --out {{out}} --meta-jsonl {meta_jsonl}",
                        ])
                    else:
                        cmd.extend([
                            "--strategist-cmd",
                            f"python3 /src/neurofuzz/py_ml/src/strategist_infer.py "
                            f"--context {{context}} --out {{out}} --server-url {server_url} "
                            f"--max-tokens 512 --timeout 90 --meta-jsonl {meta_jsonl}",
                        ])

                t0 = time.monotonic()
                r = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
                run_log.write_text((r.stdout or "") + "\n" + (r.stderr or ""), encoding="utf-8")
                elapsed = round(time.monotonic() - t0, 2)

                calls = gguf_ok = fallbacks = 0
                if meta_jsonl.is_file():
                    for line in meta_jsonl.read_text(encoding="utf-8").splitlines():
                        if not line.strip():
                            continue
                        calls += 1
                        rec = json.loads(line)
                        if rec.get("source") == "gguf":
                            gguf_ok += 1
                        elif rec.get("source") == "heuristic_fallback":
                            fallbacks += 1

                server_tail = []
                if arm == "brain1_universal_brain2" and fallbacks > 0:
                    srv_lines = Path("/tmp/magma_llama_server.log").read_text(
                        encoding="utf-8", errors="ignore"
                    ).splitlines()
                    server_tail = srv_lines[-40:]

                arm_metrics[arm] = {
                    "rc": r.returncode,
                    "elapsed_sec": elapsed,
                    "strategist_calls": calls,
                    "strategist_gguf_direct": gguf_ok,
                    "strategist_fallbacks": fallbacks,
                    "canaries": _parse_magma_canaries(run_log.read_text(encoding="utf-8", errors="ignore")),
                    "server_log_tail": server_tail,
                }
                _log(f"[{target}/{arm}] rc={r.returncode} elapsed={elapsed}s strat={calls} (gguf={gguf_ok}, fb={fallbacks})")

            target_results[target] = {
                "patches": patch_stats,
                "build": build_info,
                "arms": arm_metrics,
            }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    summary = {
        "magma_rev": magma_rev,
        "version": version,
        "minutes": minutes,
        "stall_sec": stall_sec,
        "seed": seed,
        "targets": target_results,
    }
    vol_out = Path("/vol/eval/magma_v1_3/bench_summary.json")
    vol_out.parent.mkdir(parents=True, exist_ok=True)
    vol_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    return summary

@app.local_entrypoint()
def main(
    mode: str = "smoke",
    targets: str = "libpng,libxml2",
    version: str = "v2.1.0",
    seeds: str = "42,1337,2027",
    minutes: float = 2.0,
    stall_sec: int = 10,
    wait: bool = False,
) -> None:
    target_list = [t.strip() for t in targets.split(",") if t.strip()]
    if mode == "smoke":
        fn = run_magma_smoke
        kwargs = {"targets": target_list, "version": version}
        out_rel = "/eval/magma_v1_3/smoke_report.json"
    elif mode == "bench":
        fn = run_magma_bench
        kwargs = {"targets": target_list, "version": version}
        out_rel = "/eval/magma_v1_3/bench_summary.json"
    else:
        raise ValueError(f"Unsupported mode: {mode} (expected smoke or bench)")

    if wait:
        res = fn.remote(**kwargs)
        print(json.dumps(res, indent=2), flush=True)
    else:
        call = fn.spawn(**kwargs)
        print(f"SPAWNED_CALL_ID={call.object_id}", flush=True)
        print(f"Magma v1.3 {mode} job is running fully detached on Modal T4.", flush=True)
        print(f"Result path on neurofuzz-vol: {out_rel}", flush=True)
