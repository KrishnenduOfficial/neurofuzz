"""Fully detached Modal T4 3-way zero-shot shootout: Base vs v2.0.0 cJSON vs v2.1.0 Universal."""

from __future__ import annotations

import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import modal

app = modal.App("neurofuzz-eval-universal-shootout")
vol = modal.Volume.from_name("neurofuzz-vol", create_if_missing=True)

ORT_VERSION = "1.20.1"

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
        "py_ml/src",
        remote_path="/src/neurofuzz/py_ml/src",
        ignore=["__pycache__", "*.pyc"],
    )
)

DOMAIN_MARKERS: dict[str, tuple[str, ...]] = {
    "libtiff": (
        "ii*", "mm", "ii+", "ifd", "tiff", "lzw", "strip", "tile", "exif",
        "subifd", "packbits", "cmyk", "ycbcr", "fax", "deflate", "jpeg", "tag",
    ),
    "poppler": (
        "%pdf", "xref", "trailer", "startxref", "endobj", "obj", "stream",
        "endstream", "/root", "/pages", "/catalog", "/flatedecode", "/font",
        "/encrypt", "/objstm", "%%eof", "/type",
    ),
    "cjson": ("null", "true", "false", "1e309", "-0", "\\u", "nan", "infinity"),
    "libxml2": ("<?xml", "<!doctype", "<!entity", "cdata", "xmlns", "attlist", "notation", "&#"),
    "sqlite3": ("select", "pragma", "recursive", "trigger", "table", "index", "union", "window", "vacuum"),
    "lua": ("function", "local", "setmetatable", "coroutine", "pcall", "string.", "goto", "lua"),
    "libpng": ("png", "ihdr", "plte", "idat", "iend", "trns", "gama", "phys", "text", "ztxt", "iccp"),
    "zlib": ("789c", "78da", "7801", "1f8b", "gzip", "deflate", "adler", "crc", "fextra", "fname"),
    "openssl": ("begin", "certificate", "x509", "asn1", "pkcs", "crl", "oid", "3080", "3082"),
    "libsndfile": ("riff", "wave", "fmt", "aiff", "flac", "rf64", "ds64", "oggs", "caff", ".snd"),
}

JSON_LEAK_TOKENS = {"null", "true", "false", "1e309", "-0", "\\u0000", "[[[[]]]]"}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _find_llama_server() -> Path:
    for cand in (
        Path("/opt/llama.cpp/build/bin/llama-server"),
        Path("/opt/llama/bin/llama-server"),
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("llama-server binary not found in cached image")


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
        "--parallel",
        "1",
    ]
    _log(f"Starting {server_bin} on :{port} for {gguf.name}...")
    fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)

    health_url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + 90.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="ignore")[-1000:]
            raise RuntimeError(f"llama-server exited early (rc={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(health_url, timeout=2) as resp:
                if resp.status == 200:
                    return proc
        except Exception:
            pass
        time.sleep(0.4)

    proc.terminate()
    tail = log_path.read_text(encoding="utf-8", errors="ignore")[-1000:]
    raise TimeoutError(f"llama-server timed out waiting for /health:\n{tail}")


def _extract_cuda_proof(log_path: Path) -> list[str]:
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    hits = []
    for line in text.splitlines():
        low = line.lower()
        if any(k in low for k in ("offload", "cuda0", "ggml_cuda", "using device")):
            hits.append(line.strip())
    return hits[:6]


def _score_prompt(target: str, expected_tokens: list[str], payload: dict, is_noisy_fn) -> dict:
    toks = [str(t) for t in payload.get("tokens", [])]
    seeds_hex = [str(h) for h in payload.get("seeds_hex", [])]

    decoded_seeds: list[bytes] = []
    clean_seeds = 0
    for h in seeds_hex:
        try:
            raw = bytes.fromhex(h)
        except ValueError:
            continue
        if raw:
            decoded_seeds.append(raw)
            if not is_noisy_fn(raw):
                clean_seeds += 1

    expected_low = {t.lower() for t in expected_tokens}
    markers = DOMAIN_MARKERS.get(target, ())
    combined_text = " ".join(toks).lower()
    combined_bytes_ascii = " ".join(
        b.decode("latin-1", errors="ignore").lower() for b in decoded_seeds
    )
    combined_hex = " ".join(seeds_hex).lower()

    exact_hits = sum(1 for t in toks if t.lower() in expected_low)
    domain_hit = any(
        (m in combined_text) or (m in combined_bytes_ascii) or (m in combined_hex)
        for m in markers
    )
    # Binary magic check for unseen holdouts
    if target == "libtiff":
        if any(b.startswith((b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")) for b in decoded_seeds):
            domain_hit = True
    elif target == "poppler":
        if any(b.startswith(b"%PDF-") for b in decoded_seeds):
            domain_hit = True

    json_leak = False
    if target != "cjson":
        tok_leaks = sum(1 for t in toks if t.lower() in JSON_LEAK_TOKENS)
        seed_leaks = any(b.lstrip().startswith((b"{", b"[")) for b in decoded_seeds)
        json_leak = (tok_leaks >= 2) or (seed_leaks and not domain_hit)

    return {
        "token_count": len(toks),
        "valid_seed_count": len(decoded_seeds),
        "clean_seed_count": clean_seeds,
        "exact_token_hits": exact_hits,
        "domain_hit": domain_hit,
        "json_leak": json_leak,
        "tokens": toks[:8],
        "seeds_preview": [
            b[:40].decode("latin-1", errors="replace") for b in decoded_seeds[:2]
        ],
    }


@app.function(
    image=gpu_eval_image,
    gpu="T4",
    cpu=4.0,
    memory=8192,
    timeout=1800,
    volumes={"/vol": vol},
)
def run_three_way_shootout(version: str = "v2.1.0") -> dict:
    vol.reload()
    sys.path.insert(0, "/src/neurofuzz/py_ml/src")
    from strategist_dataset import is_noisy_blob

    suite_path = Path(f"/vol/models/universal/strategist/{version}/dataset/holdout_eval_suite.json")
    if not suite_path.is_file():
        raise FileNotFoundError(f"Holdout eval suite not found: {suite_path}")
    suite = json.loads(suite_path.read_text(encoding="utf-8"))

    models = [
        (
            "base_qwen_1.5b",
            Path("/vol/models/base/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"),
            8089,
        ),
        (
            "v2.0.0_cjson_only",
            Path("/vol/models/cjson/strategist/v2.0.0/neurofuzz-strategist-cjson-v2.0.0-q4_k_m.gguf"),
            8090,
        ),
        (
            "v2.1.0_universal",
            Path(f"/vol/models/universal/strategist/{version}/neurofuzz-strategist-universal-{version}-q4_k_m.gguf"),
            8091,
        ),
    ]

    gpu_info = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    _log(f"Allocated GPU: {gpu_info} | Suite prompts: {len(suite)}")

    results: dict[str, dict] = {}
    infer_script = "/src/neurofuzz/py_ml/src/strategist_infer.py"

    for model_label, gguf_path, port in models:
        if not gguf_path.is_file():
            raise FileNotFoundError(f"GGUF missing on volume: {gguf_path}")

        log_path = Path(f"/tmp/llama_server_{model_label}.log")
        proc = _start_llama_server(gguf_path, port, log_path)
        server_url = f"http://127.0.0.1:{port}"
        cuda_proof = _extract_cuda_proof(log_path)
        _log(f"[{model_label}] Server ready. CUDA log lines: {cuda_proof[:2]}")

        per_prompt = []
        try:
            for idx, item in enumerate(suite, start=1):
                with tempfile.TemporaryDirectory() as tmp:
                    ctx_p = Path(tmp) / "ctx.json"
                    out_p = Path(tmp) / "out.json"
                    meta_p = Path(tmp) / "meta.jsonl"
                    ctx_p.write_text(json.dumps(item["context"]), encoding="utf-8")

                    t0 = time.monotonic()
                    subprocess.run(
                        [
                            "python3",
                            infer_script,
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
                    meta_rec = json.loads(meta_p.read_text(encoding="utf-8").splitlines()[-1])
                    payload = json.loads(out_p.read_text(encoding="utf-8"))
                    source = meta_rec.get("source")
                    if source == "gguf":
                        score = _score_prompt(
                            item["target"], item["expected_tokens"], payload, is_noisy_blob
                        )
                    else:
                        score = {
                            "domain_hit": False,
                            "clean_seed_count": 0,
                            "exact_token_hits": 0,
                            "json_leak": False,
                            "tokens": [],
                        }
                    row = {
                        "split": item["split"],
                        "target": item["target"],
                        "stage": item["stage"],
                        "source": source,
                        "inference_ok": source == "gguf",
                        "error": meta_rec.get("error"),
                        "latency_ms": ms,
                        **score,
                    }
                    per_prompt.append(row)
                    _log(
                        f"  [{model_label} {idx}/{len(suite)}] {item['split']}/{item['target']} "
                        f"src={row['source']} {ms}ms domain={row['domain_hit']} "
                        f"clean_seeds={row['clean_seed_count']} leak={row['json_leak']} "
                        f"toks={row['tokens'][:4]}"
                    )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            time.sleep(1.0)

        def _agg(rows: list[dict]) -> dict:
            n = max(1, len(rows))
            direct_rows = [r for r in rows if r["source"] == "gguf"]
            n_direct = len(direct_rows)
            non_json_direct = [r for r in direct_rows if r["target"] != "cjson"]
            return {
                "prompts": len(rows),
                "gguf_direct_prompts": n_direct,
                "fallback_prompts": len(rows) - n_direct,
                "gguf_direct_rate": round(n_direct / n, 3),
                "domain_hit_rate": round(
                    sum(1 for r in direct_rows if r["domain_hit"]) / n_direct, 3
                )
                if n_direct
                else 0.0,
                "clean_seed_rate": round(
                    sum(1 for r in direct_rows if r["clean_seed_count"] >= 1) / n_direct, 3
                )
                if n_direct
                else 0.0,
                "mean_exact_token_hits": round(
                    sum(r["exact_token_hits"] for r in direct_rows) / n_direct, 2
                )
                if n_direct
                else 0.0,
                "json_leak_rate_on_non_json": round(
                    sum(1 for r in non_json_direct if r["json_leak"]) / len(non_json_direct), 3
                )
                if non_json_direct
                else 0.0,
                "median_latency_ms": round(statistics.median(r["latency_ms"] for r in rows), 1)
                if rows
                else 0.0,
            }

        unseen_rows = [r for r in per_prompt if r["split"] == "unseen_holdout"]
        seen_rows = [r for r in per_prompt if r["split"] == "seen_probe"]
        results[model_label] = {
            "gguf_path": str(gguf_path),
            "cuda_proof": cuda_proof,
            "overall": _agg(per_prompt),
            "unseen_holdout": _agg(unseen_rows),
            "seen_probe": _agg(seen_rows),
            "unseen_samples": unseen_rows,
        }

    summary = {
        "version": version,
        "gpu": gpu_info,
        "models": results,
    }
    out_dir = Path(f"/vol/eval/universal_shootout_{version}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "shootout_summary.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    _log(f"Saved 3-way shootout summary to {out_file}")
    return summary


@app.local_entrypoint()
def main(version: str = "v2.1.0", spawn: bool = False) -> None:
    """Run 3-way shootout (blocking by default; pass --spawn with `modal run --detach`)."""
    if spawn:
        call = run_three_way_shootout.spawn(version=version)
        print(f"SPAWNED_CALL_ID={call.object_id}", flush=True)
        print("Spawned async run (use `modal run --detach ... --spawn` to disconnect safely).", flush=True)
        print(f"Result path on neurofuzz-vol: /eval/universal_shootout_{version}/shootout_summary.json", flush=True)
    else:
        res = run_three_way_shootout.remote(version=version)
        print(json.dumps(res, indent=2), flush=True)
