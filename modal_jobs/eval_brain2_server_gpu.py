"""Fire-and-forget GPU verification of async Brain 2 via persistent CUDA llama-server."""

from __future__ import annotations

import json
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import modal

app = modal.App("neurofuzz-eval-brain2-server-gpu")
vol = modal.Volume.from_name("neurofuzz-vol", create_if_missing=True)

ORT_VERSION = "1.20.1"
SERVER_PORT = 8089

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
    .add_local_dir(
        ".",
        remote_path="/src/neurofuzz",
        ignore=[
            ".git",
            "rust_core/target",
            "py_ml/.venv",
            "models/cjson/strategist",
            "models/zlib/strategist",
            "models/libpng/strategist",
        ],
    )
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _parse_fuzz_stdout(stdout: str) -> dict:
    parsed = {
        "total_execs": 0,
        "execs_per_sec": 0.0,
        "total_edges": 0,
        "corpus_seeds": 0,
        "corpus_bytes": 0,
        "unique_crashes": 0,
        "saliency_calls": 0,
        "saliency_cache_hits": 0,
        "havoc_pulls": 0,
        "neural_pulls": 0,
        "avg_saliency_ms": 0.0,
    }
    for line in stdout.splitlines():
        if "total_edges=" in line:
            for key, pattern, cast in (
                ("execs_per_sec", r"execs_per_sec=([\d.]+)", float),
                ("total_edges", r"total_edges=(\d+)", int),
                ("havoc_pulls", r"havoc_pulls=(\d+)", int),
                ("neural_pulls", r"neural_pulls=(\d+)", int),
                ("avg_saliency_ms", r"avg_saliency_ms=([\d.]+)", float),
            ):
                m = re.search(pattern, line)
                if m:
                    parsed[key] = cast(m.group(1))
        if line.startswith("fuzz complete:"):
            for key, pattern in (
                ("total_execs", r"total_execs=(\d+)"),
                ("corpus_seeds", r"corpus_seeds=(\d+)"),
                ("corpus_bytes", r"corpus_bytes=(\d+)"),
                ("unique_crashes", r"unique_crashes=(\d+)"),
                ("saliency_calls", r"saliency_calls=(\d+)"),
                ("saliency_cache_hits", r"saliency_cache_hits=(\d+)"),
            ):
                m = re.search(pattern, line)
                if m:
                    parsed[key] = int(m.group(1))
    return parsed


def _load_dict_tokens(dict_path: Path) -> set[str]:
    tokens: set[str] = set()
    if dict_path.is_file():
        for line in dict_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            tokens.update(re.findall(r'"([^"]+)"', line))
    return tokens


def _start_llama_server(gguf: Path, port: int) -> subprocess.Popen:
    server_bin = Path("/opt/llama/bin/llama-server")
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
    _log(f"Starting persistent CUDA llama-server on 127.0.0.1:{port} ({gguf.name})...")
    log_file = Path("/tmp/llama_server.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)

    health_url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + 90.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = Path("/tmp/llama_server.log").read_text(encoding="utf-8", errors="ignore")[-1000:]
            raise RuntimeError(f"llama-server exited early (rc={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(health_url, timeout=2) as resp:
                if resp.status == 200:
                    _log(f"llama-server READY at http://127.0.0.1:{port}")
                    return proc
        except Exception:
            pass
        time.sleep(0.5)

    proc.terminate()
    tail = Path("/tmp/llama_server.log").read_text(encoding="utf-8", errors="ignore")[-1000:]
    raise TimeoutError(f"llama-server did not become healthy in 90s:\n{tail}")


@app.function(
    image=gpu_eval_image,
    gpu="T4",
    cpu=4.0,
    memory=8192,
    timeout=1800,
    volumes={"/vol": vol},
)
def verify_async_server_gpu(
    target: str = "cjson",
    version: str = "v2.0.0",
    seed: int = 42,
    minutes: float = 1.5,
    stall_sec: int = 10,
) -> dict:
    vol.reload()
    gguf = Path(
        f"/vol/models/{target}/strategist/{version}/"
        f"neurofuzz-strategist-{target}-{version}-q4_k_m.gguf"
    )
    if not gguf.is_file():
        raise FileNotFoundError(f"Cached GGUF not found: {gguf}")

    gpu_info = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    _log(f"Allocated GPU: {gpu_info}")

    work = Path("/tmp/work_gpu_verify")
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree("/src/neurofuzz", work)

    server_proc = _start_llama_server(gguf, SERVER_PORT)
    server_url = f"http://127.0.0.1:{SERVER_PORT}"

    try:
        _log("=== [STAGE 1/2] Standalone GPU llama-server Check (5 prompts) ===")
        dict_tokens = _load_dict_tokens(work / "targets/cjson/cjson.dict")
        contexts = [
            {"target": "cjson", "recent_tokens": ["{", "}", "null"]},
            {"target": "cjson", "recent_tokens": ["[", "]", "true", "false"]},
            {"target": "cjson", "recent_tokens": ["\\u0000", "1e309", "-0"]},
            {"target": "cjson", "recent_tokens": ['"neurofuzz"', ":", ","]},
            {"target": "cjson", "recent_tokens": ["/*", "*/", "NaN"]},
        ]
        gguf_direct = 0
        fallbacks = 0
        novel_total = 0
        latencies_ms = []
        samples = []
        for idx, ctx in enumerate(contexts, start=1):
            with tempfile.TemporaryDirectory() as tmp:
                ctx_p = Path(tmp) / "ctx.json"
                out_p = Path(tmp) / "out.json"
                meta_p = Path(tmp) / "meta.jsonl"
                ctx_p.write_text(json.dumps(ctx), encoding="utf-8")
                t0 = time.monotonic()
                subprocess.run(
                    [
                        "python3",
                        str(work / "py_ml/src/strategist_infer.py"),
                        "--context",
                        str(ctx_p),
                        "--out",
                        str(out_p),
                        "--server-url",
                        server_url,
                        "--timeout",
                        "30",
                        "--meta-jsonl",
                        str(meta_p),
                    ],
                    check=True,
                )
                ms = round((time.monotonic() - t0) * 1000.0, 1)
                latencies_ms.append(ms)
                meta_rec = json.loads(meta_p.read_text(encoding="utf-8").splitlines()[-1])
                payload = json.loads(out_p.read_text(encoding="utf-8"))
                toks = payload.get("tokens", [])
                novel_here = sum(1 for t in toks if str(t) not in dict_tokens)
                novel_total += novel_here
                if meta_rec.get("source") == "gguf":
                    gguf_direct += 1
                elif meta_rec.get("source") == "heuristic_fallback":
                    fallbacks += 1
                samples.append(
                    {
                        "source": meta_rec.get("source"),
                        "latency_ms": ms,
                        "tokens": toks[:8],
                        "seeds_hex_count": len(payload.get("seeds_hex", [])),
                    }
                )
                _log(
                    f"  [gpu-server {idx}/5] source={meta_rec.get('source')} latency={ms}ms "
                    f"tokens={len(toks)} novel={novel_here} seeds={len(payload.get('seeds_hex', []))} "
                    f"sample={toks[:5]}"
                )

        standalone = {
            "gpu": gpu_info,
            "prompts": len(contexts),
            "gguf_direct_rate": round(gguf_direct / len(contexts), 3),
            "fallback_count": fallbacks,
            "mean_novel_vs_dict": round(novel_total / len(contexts), 2),
            "median_latency_ms": round(statistics.median(latencies_ms), 1),
            "samples": samples[:3],
        }

        _log("=== [STAGE 2/2] Live In-Loop Async GPU Verification (havoc_only vs brain1_trained_brain2) ===")
        env = os.environ.copy()
        env["NEUROFUZZ_TARGET"] = "cjson"
        env["NEUROFUZZ_SANITIZER"] = "none"
        subprocess.run(
            ["cargo", "build", "--release", "-j", "4"],
            cwd=work / "rust_core",
            env=env,
            check=True,
        )
        binary = work / "rust_core/target/release/neurofuzz"

        arm_results = {}
        for arm in ("havoc_only", "brain1_trained_brain2"):
            crashes_dir = Path(f"/tmp/gpu_out/{arm}")
            crashes_dir.mkdir(parents=True, exist_ok=True)
            meta_jsonl = crashes_dir / "strategist_calls.jsonl"
            cmd = [
                str(binary),
                "fuzz",
                "--seeds",
                str(work / "targets/cjson/seeds"),
                "--model",
                str(work / "models/cjson/reflex.onnx"),
                "--dict",
                str(work / "targets/cjson/cjson.dict"),
                "--crashes",
                str(crashes_dir),
                "--minutes",
                str(minutes),
                "--seed",
                str(seed),
                "--target-name",
                "cjson",
            ]
            run_env = os.environ.copy()
            run_env["PYTHONUNBUFFERED"] = "1"
            if arm == "havoc_only":
                run_env["NEUROFUZZ_HAVOC_ONLY"] = "1"
            else:
                cmd.extend(
                    [
                        "--stall-sec",
                        str(stall_sec),
                        "--strategist-cmd",
                        f"python3 {work}/py_ml/src/strategist_infer.py --context {{context}} --out {{out}} "
                        f"--server-url {server_url} --timeout 30 --meta-jsonl {meta_jsonl}",
                    ]
                )

            _log(f"--- START seed={seed} arm={arm} minutes={minutes} stall_sec={stall_sec} ---")
            t0 = time.monotonic()
            proc = subprocess.Popen(
                cmd,
                env=run_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            lines: list[str] = []
            assert proc.stdout is not None
            for line in proc.stdout:
                lines.append(line)
                s = line.rstrip()
                if s:
                    print(f"    [gpu s={seed} {arm}] {s}", flush=True)
            rc = proc.wait()
            elapsed = round(time.monotonic() - t0, 2)
            full_out = "".join(lines)
            if rc != 0:
                raise RuntimeError(f"neurofuzz failed (rc={rc}):\n{full_out[-1000:]}")

            metrics = _parse_fuzz_stdout(full_out)
            strat_calls = 0
            strat_gguf = 0
            strat_fallbacks = 0
            if meta_jsonl.is_file():
                for line in meta_jsonl.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    strat_calls += 1
                    rec = json.loads(line)
                    if rec.get("source") == "gguf":
                        strat_gguf += 1
                    elif rec.get("source") == "heuristic_fallback":
                        strat_fallbacks += 1

            _log(
                f"+++ DONE  seed={seed} arm={arm} elapsed={elapsed}s edges={metrics['total_edges']} "
                f"execs/s={metrics['execs_per_sec']} seeds={metrics['corpus_seeds']} "
                f"strat={strat_calls} (gguf_direct={strat_gguf} fallback={strat_fallbacks}) +++"
            )
            arm_results[arm] = {
                "elapsed_sec": elapsed,
                "strategist_calls": strat_calls,
                "strategist_gguf_direct": strat_gguf,
                "strategist_fallbacks": strat_fallbacks,
                **metrics,
            }

        report = {
            "target": target,
            "version": version,
            "seed": seed,
            "minutes": minutes,
            "stall_sec": stall_sec,
            "standalone_gpu_server": standalone,
            "arms": arm_results,
        }
        out_dir = Path(f"/vol/eval/server_gpu_{target}_v2.1.0")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        vol.commit()
        _log(f"Saved report to {out_dir / 'summary.json'}")
        return report
    finally:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server_proc.kill()


@app.local_entrypoint()
def main(
    target: str = "cjson",
    version: str = "v2.0.0",
    seed: int = 42,
    minutes: float = 1.5,
    stall_sec: int = 10,
    spawn: bool = False,
) -> None:
    """Run CUDA llama-server verification (blocking by default; pass --spawn with `modal run --detach`)."""
    if spawn:
        call = verify_async_server_gpu.spawn(
            target=target,
            version=version,
            seed=seed,
            minutes=minutes,
            stall_sec=stall_sec,
        )
        print(f"SPAWNED_CALL_ID={call.object_id}", flush=True)
        print("Spawned async run (use `modal run --detach ... --spawn` to disconnect safely).", flush=True)
        print("Result path on neurofuzz-vol: /eval/server_gpu_cjson_v2.1.0/summary.json", flush=True)
    else:
        report = verify_async_server_gpu.remote(
            target=target,
            version=version,
            seed=seed,
            minutes=minutes,
            stall_sec=stall_sec,
        )
        print(json.dumps(report, indent=2), flush=True)
