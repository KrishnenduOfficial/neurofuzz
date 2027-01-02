"""Merge verified Brain 2 QLoRA adapter -> Q4_K_M GGUF and run live-streamed 4-arm eval."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import modal

app = modal.App("neurofuzz-eval-brain2-combined")
vol = modal.Volume.from_name("neurofuzz-vol", create_if_missing=True)

ORT_VERSION = "1.20.1"

merge_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential", "cmake", "git", "libcurl4-openssl-dev")
    .pip_install(
        "torch",
        "transformers>=4.46.0",
        "peft>=0.13.0",
        "accelerate>=1.0.0",
        "safetensors",
        "sentencepiece",
        "protobuf",
        "gguf",
        "numpy",
    )
    .run_commands(
        "git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /opt/llama.cpp",
        "cmake -S /opt/llama.cpp -B /opt/llama.cpp/build -DLLAMA_CURL=OFF -DGGML_NATIVE=OFF",
        "cmake --build /opt/llama.cpp/build --target llama-quantize -j 4",
    )
)

eval_image = (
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
        "git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /opt/llama.cpp",
        "cmake -S /opt/llama.cpp -B /opt/llama.cpp/build -DLLAMA_CURL=OFF -DGGML_NATIVE=OFF",
        "cmake --build /opt/llama.cpp/build --target llama-cli -j 4",
    )
    .env(
        {
            "PATH": "/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "ORT_ROOT": "/opt/onnxruntime",
            "LD_LIBRARY_PATH": "/opt/onnxruntime/lib",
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
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@app.function(
    image=merge_image,
    gpu="L4",
    timeout=3600,
    volumes={"/vol": vol},
)
def merge_and_quantize_gguf(
    target: str = "cjson",
    base_model: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    version: str = "v2.0.0",
    quant: str = "Q4_K_M",
    force_rebuild: bool = False,
) -> dict:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    vol.reload()
    bundle_dir = Path(f"/vol/models/{target}/strategist/{version}")
    adapter_dir = bundle_dir / "adapter"
    if not (adapter_dir / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"Verified PEFT adapter not found at {adapter_dir}")

    gguf_name = f"neurofuzz-strategist-{target}-{version}-{quant.lower()}.gguf"
    gguf_path = bundle_dir / gguf_name
    meta_path = bundle_dir / f"{gguf_name}.json"

    if gguf_path.is_file() and meta_path.is_file() and not force_rebuild:
        _log(f"Reusing cached GGUF: {gguf_path}")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    work_dir = Path(f"/tmp/merge_{target}_{version}")
    merged_dir = work_dir / "merged_hf"
    f16_path = work_dir / "merged_f16.gguf"
    work_dir.mkdir(parents=True, exist_ok=True)

    _log(f"Loading base model {base_model} + adapter {adapter_dir}...")
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = model.merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))

    del merged, model, base
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    _log("Converting merged HF weights to F16 GGUF...")
    subprocess.run(
        [
            "python3",
            "/opt/llama.cpp/convert_hf_to_gguf.py",
            str(merged_dir),
            "--outfile",
            str(f16_path),
            "--outtype",
            "f16",
        ],
        check=True,
    )
    _log(f"Quantizing F16 GGUF to {quant}...")
    subprocess.run(
        [
            "/opt/llama.cpp/build/bin/llama-quantize",
            str(f16_path),
            str(gguf_path),
            quant,
        ],
        check=True,
    )

    meta = {
        "target": target,
        "version": version,
        "base_model": base_model,
        "quant": quant,
        "gguf_path": str(gguf_path),
        "bytes": gguf_path.stat().st_size,
        "sha256": _sha256_file(gguf_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (bundle_dir / f"{gguf_name}.sha256").write_text(
        f"{meta['sha256']}  {gguf_name}\n", encoding="utf-8"
    )
    vol.commit()
    return meta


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


def _standalone_brain2_check(repo_dir: Path, gguf_path: Path, llama_cli: Path) -> dict:
    _log("=== [STAGE 1/3] Standalone Brain 2 GGUF Check ===")
    help_proc = subprocess.run(
        [str(llama_cli), "--help"],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=15,
        check=False,
    )
    help_text = (help_proc.stdout or "") + "\n" + (help_proc.stderr or "")
    smoke_cmd = [
        str(llama_cli),
        "-m",
        str(gguf_path),
        "-p",
        'Output ONLY valid JSON with keys "tokens" and "seeds_hex" for cJSON fuzzing.',
        "-n",
        "48",
    ]
    if "--single-turn" in help_text:
        smoke_cmd.append("--single-turn")
    elif "--no-conversation" in help_text:
        smoke_cmd.append("--no-conversation")
    elif "-no-cnv" in help_text:
        smoke_cmd.append("-no-cnv")
    if "--simple-io" in help_text:
        smoke_cmd.append("--simple-io")

    _log("Running llama-cli smoke test...")
    t_smoke = time.monotonic()
    smoke = subprocess.run(
        smoke_cmd,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=90,
    )
    if smoke.returncode != 0 or not smoke.stdout.strip():
        raise RuntimeError(
            f"llama-cli smoke test failed (rc={smoke.returncode}): {smoke.stderr[-500:]}"
        )
    _log(f"llama-cli smoke test OK in {time.monotonic() - t_smoke:.1f}s")

    dict_tokens = _load_dict_tokens(repo_dir / "targets/cjson/cjson.dict")
    contexts = [
        {"target": "cjson", "stall_sec": 10, "corpus_seeds": 120, "recent_tokens": ["{", "}", "null"]},
        {"target": "cjson", "stall_sec": 20, "corpus_seeds": 250, "recent_tokens": ["[", "]", "true", "false"]},
        {"target": "cjson", "stall_sec": 30, "corpus_seeds": 370, "recent_tokens": ["\\u0000", "1e309", "-0"]},
        {"target": "cjson", "stall_sec": 45, "corpus_seeds": 410, "recent_tokens": ['"neurofuzz"', ":", ","]},
        {"target": "cjson", "stall_sec": 60, "corpus_seeds": 500, "recent_tokens": ["/*", "*/", "NaN"]},
    ]

    report = {
        "llama_cli_smoke_ok": True,
        "smoke_flags": smoke_cmd[5:],
        "smoke_preview": smoke.stdout.strip()[:160],
    }
    for mode, extra_args in (
        ("heuristic", []),
        (
            "trained_qlora_gguf",
            ["--llama-cli", str(llama_cli), "--gguf", str(gguf_path), "--timeout", "120"],
        ),
    ):
        valid_json = 0
        gguf_direct = 0
        fallbacks = 0
        total_tokens = 0
        novel_tokens = 0
        latencies_ms = []
        raw_outputs = []
        for idx, ctx_data in enumerate(contexts, start=1):
            with tempfile.TemporaryDirectory() as tmp:
                ctx_p = Path(tmp) / "ctx.json"
                out_p = Path(tmp) / "out.json"
                meta_p = Path(tmp) / "meta.jsonl"
                ctx_p.write_text(json.dumps(ctx_data), encoding="utf-8")
                t0 = time.monotonic()
                subprocess.run(
                    [
                        "python3",
                        str(repo_dir / "py_ml/src/strategist_infer.py"),
                        "--context",
                        str(ctx_p),
                        "--out",
                        str(out_p),
                        "--meta-jsonl",
                        str(meta_p),
                        *extra_args,
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
                latencies_ms.append(elapsed_ms)
                meta_entry = json.loads(meta_p.read_text(encoding="utf-8").splitlines()[-1])
                src = meta_entry.get("source")
                if src == "gguf":
                    gguf_direct += 1
                elif src == "heuristic_fallback":
                    fallbacks += 1
                payload = json.loads(out_p.read_text(encoding="utf-8"))
                toks = payload.get("tokens", [])
                novel_here = sum(1 for t in toks if str(t) not in dict_tokens)
                if isinstance(payload, dict) and isinstance(toks, list):
                    valid_json += 1
                    total_tokens += len(toks)
                    novel_tokens += novel_here
                    raw_outputs.append(
                        {
                            "source": src,
                            "error": meta_entry.get("error"),
                            "threads": meta_entry.get("threads"),
                            "raw_preview": meta_entry.get("raw_preview", "")[:180],
                            "tokens": toks[:8],
                            "seeds_hex_count": len(payload.get("seeds_hex", [])),
                        }
                    )
                _log(
                    f"  [standalone {mode} {idx}/{len(contexts)}] source={src} "
                    f"latency={elapsed_ms/1000:.2f}s threads={meta_entry.get('threads')} "
                    f"tokens={len(toks)} novel={novel_here} seeds={len(payload.get('seeds_hex', []))} "
                    f"err={meta_entry.get('error')} sample={toks[:5]}"
                )
        report[mode] = {
            "prompts": len(contexts),
            "valid_json_rate": round(valid_json / len(contexts), 3),
            "gguf_direct_rate": round(gguf_direct / len(contexts), 3),
            "fallback_count": fallbacks,
            "mean_tokens": round(total_tokens / len(contexts), 2),
            "mean_novel_vs_dict": round(novel_tokens / len(contexts), 2),
            "median_latency_ms": round(statistics.median(latencies_ms), 1),
            "samples": raw_outputs[:3],
        }
    return report


def _build_neurofuzz(repo_dir: Path, label: str) -> Path:
    _log(f"Building release neurofuzz binary ({label})...")
    env = os.environ.copy()
    env["NEUROFUZZ_TARGET"] = "cjson"
    env["NEUROFUZZ_SANITIZER"] = "none"
    subprocess.run(
        ["cargo", "build", "--release", "-j", "4"],
        cwd=repo_dir / "rust_core",
        env=env,
        check=True,
    )
    return repo_dir / "rust_core/target/release/neurofuzz"


def _run_four_arms_suite(
    suite_label: str,
    repo_dir: Path,
    binary: Path,
    seeds_dir: Path,
    gguf_path: Path,
    llama_cli: Path,
    seeds: list[int],
    minutes: float,
    stall_sec: int,
    out_root: Path,
    minimize_first_crash: bool = False,
) -> dict:
    arms = [
        "havoc_only",
        "brain1_reflex",
        "brain1_heuristic",
        "brain1_trained_brain2",
    ]
    total_runs = len(seeds) * len(arms)
    run_idx = 0
    rows = []

    for seed in seeds:
        for arm in arms:
            run_idx += 1
            crashes_dir = out_root / f"seed_{seed}" / arm
            crashes_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                str(binary),
                "fuzz",
                "--seeds",
                str(seeds_dir),
                "--model",
                str(repo_dir / "models/cjson/reflex.onnx"),
                "--dict",
                str(repo_dir / "targets/cjson/cjson.dict"),
                "--crashes",
                str(crashes_dir),
                "--minutes",
                str(minutes),
                "--seed",
                str(seed),
                "--target-name",
                "cjson",
            ]
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            meta_jsonl = crashes_dir / "strategist_calls.jsonl"
            if arm == "havoc_only":
                env["NEUROFUZZ_HAVOC_ONLY"] = "1"
            elif arm == "brain1_heuristic":
                cmd.extend(
                    [
                        "--stall-sec",
                        str(stall_sec),
                        "--strategist-cmd",
                        f"python3 {repo_dir}/py_ml/src/strategist_infer.py --context {{context}} --out {{out}} --meta-jsonl {meta_jsonl}",
                    ]
                )
            elif arm == "brain1_trained_brain2":
                cmd.extend(
                    [
                        "--stall-sec",
                        str(stall_sec),
                        "--strategist-cmd",
                        f"python3 {repo_dir}/py_ml/src/strategist_infer.py --context {{context}} --out {{out}} "
                        f"--llama-cli {llama_cli} --gguf {gguf_path} --timeout 120 --meta-jsonl {meta_jsonl}",
                    ]
                )

            _log(
                f"--- [{suite_label} {run_idx}/{total_runs}] START seed={seed} arm={arm} "
                f"minutes={minutes} stall_sec={stall_sec} ---"
            )
            t0 = time.monotonic()
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            stdout_lines: list[str] = []
            assert proc.stdout is not None
            for line in proc.stdout:
                stdout_lines.append(line)
                stripped = line.rstrip()
                if stripped:
                    print(f"    [{suite_label} s={seed} {arm}] {stripped}", flush=True)
            rc = proc.wait()
            elapsed = round(time.monotonic() - t0, 2)
            stdout_full = "".join(stdout_lines)
            if rc != 0:
                raise RuntimeError(
                    f"neurofuzz failed (rc={rc}) for {suite_label} seed={seed} arm={arm}:\n"
                    f"{stdout_full[-1000:]}"
                )

            metrics = _parse_fuzz_stdout(stdout_full)
            crash_bins = sorted(crashes_dir.glob("*.bin"))
            crash_jsons = sorted(crashes_dir.glob("*.json"))
            min_bytes = None
            raw_bytes = None
            if minimize_first_crash and crash_bins:
                raw_bytes = crash_bins[0].stat().st_size
                min_out = crashes_dir / "minimized.bin"
                subprocess.run(
                    [str(binary), "minimize", "--input", str(crash_bins[0]), "--out", str(min_out)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if min_out.is_file():
                    min_bytes = min_out.stat().st_size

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

            poc_str = f" poc={raw_bytes}->{min_bytes}B" if raw_bytes is not None else ""
            _log(
                f"+++ [{suite_label} {run_idx}/{total_runs}] DONE  seed={seed} arm={arm} "
                f"elapsed={elapsed}s edges={metrics['total_edges']} execs/s={metrics['execs_per_sec']} "
                f"seeds={metrics['corpus_seeds']} crashes={len(crash_jsons)}{poc_str} "
                f"strat={strat_calls} (gguf_direct={strat_gguf} fallback={strat_fallbacks}) +++"
            )

            rows.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "elapsed_sec": elapsed,
                    "crash_files": len(crash_jsons),
                    "raw_poc_bytes": raw_bytes,
                    "min_poc_bytes": min_bytes,
                    "strategist_calls": strat_calls,
                    "strategist_gguf_direct": strat_gguf,
                    "strategist_fallbacks": strat_fallbacks,
                    **metrics,
                }
            )

    summary = {}
    for arm in arms:
        arm_rows = [r for r in rows if r["arm"] == arm]
        summary[arm] = {
            "runs": len(arm_rows),
            "median_total_edges": statistics.median(r["total_edges"] for r in arm_rows),
            "median_execs_per_sec": round(
                statistics.median(r["execs_per_sec"] for r in arm_rows), 1
            ),
            "median_corpus_seeds": statistics.median(r["corpus_seeds"] for r in arm_rows),
            "total_unique_crashes": sum(r["crash_files"] for r in arm_rows),
            "median_saliency_calls": statistics.median(r["saliency_calls"] for r in arm_rows),
            "median_cache_hits": statistics.median(r["saliency_cache_hits"] for r in arm_rows),
            "total_strategist_calls": sum(r["strategist_calls"] for r in arm_rows),
            "total_strategist_gguf_direct": sum(r["strategist_gguf_direct"] for r in arm_rows),
            "total_strategist_fallbacks": sum(r["strategist_fallbacks"] for r in arm_rows),
        }
    return {"summary": summary, "runs": rows}


@app.function(
    image=eval_image,
    cpu=8.0,
    memory=8192,
    timeout=3600,
    volumes={"/vol": vol},
)
def eval_four_arms(
    gguf_path: str,
    target: str = "cjson",
    version: str = "v2.0.0",
    seeds_csv: str = "42,43,44",
    minutes: float = 2.0,
    stall_sec: int = 10,
    run_cve: bool = True,
    cve_minutes: float = 0.35,
    standalone_only: bool = False,
) -> dict:
    vol.reload()
    gguf = Path(gguf_path)
    if not gguf.is_file():
        raise FileNotFoundError(f"Quantized GGUF not found on volume: {gguf}")

    llama_cli = Path("/opt/llama.cpp/build/bin/llama-cli")
    seeds = [int(s.strip()) for s in seeds_csv.split(",") if s.strip()]

    work_patched = Path("/tmp/work_patched")
    if work_patched.exists():
        shutil.rmtree(work_patched)
    shutil.copytree("/src/neurofuzz", work_patched)

    standalone = _standalone_brain2_check(work_patched, gguf, llama_cli)
    if standalone_only:
        return {
            "target": target,
            "version": version,
            "gguf_path": str(gguf),
            "standalone_brain2": standalone,
            "patched_cjson_4arm": None,
            "cve_2019_1010239_4arm": None,
        }

    _log("=== [STAGE 2/3] Patched cJSON 4-Arm Suite ===")
    patched_bin = _build_neurofuzz(work_patched, "patched_cjson")
    eval_out = Path(f"/vol/eval/combined_{target}_{version}")
    eval_out.mkdir(parents=True, exist_ok=True)

    patched_results = _run_four_arms_suite(
        suite_label="patched",
        repo_dir=work_patched,
        binary=patched_bin,
        seeds_dir=work_patched / "targets/cjson/seeds",
        gguf_path=gguf,
        llama_cli=llama_cli,
        seeds=seeds,
        minutes=minutes,
        stall_sec=stall_sec,
        out_root=Path("/tmp/out_patched"),
        minimize_first_crash=False,
    )

    cve_results = None
    if run_cve:
        _log("=== [STAGE 3/3] CVE-2019-1010239 (cJSON v1.7.8) 4-Arm Suite ===")
        work_cve = Path("/tmp/work_cve")
        if work_cve.exists():
            shutil.rmtree(work_cve)
        shutil.copytree("/src/neurofuzz", work_cve)

        subprocess.run(
            [
                "curl",
                "-fsSL",
                "https://raw.githubusercontent.com/DaveGamble/cJSON/v1.7.8/cJSON.c",
                "-o",
                str(work_cve / "targets/cjson/vendor/cJSON.c"),
            ],
            check=True,
        )
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "https://raw.githubusercontent.com/DaveGamble/cJSON/v1.7.8/cJSON.h",
                "-o",
                str(work_cve / "targets/cjson/vendor/cJSON.h"),
            ],
            check=True,
        )
        (work_cve / "targets/cjson/harness.cpp").write_text(
            """#include <cstddef>
#include <cstdint>
#include <cstring>
#include "cJSON.h"

extern "C" int nf_target_fuzz_one(const uint8_t* data, size_t len) {
    if (data == nullptr || len == 0) return 0;
    static char buf[65536];
    const size_t n = len < (sizeof(buf) - 1) ? len : (sizeof(buf) - 1);
    std::memcpy(buf, data, n);
    buf[n] = '\\0';
    cJSON* root = cJSON_Parse(buf);
    if (root != nullptr) {
        volatile cJSON* item = cJSON_GetObjectItemCaseSensitive(root, "neurofuzz");
        (void)item;
        cJSON_Delete(root);
    }
    return 0;
}
""",
            encoding="utf-8",
        )
        cve_bin = _build_neurofuzz(work_cve, "cve_2019_1010239")
        cve_seeds = Path("/tmp/cve_seeds")
        cve_seeds.mkdir(parents=True, exist_ok=True)
        (cve_seeds / "valid_object.json").write_text(
            '{"neurofuzz":"ok","count":42}', encoding="utf-8"
        )

        cve_results = _run_four_arms_suite(
            suite_label="cve",
            repo_dir=work_cve,
            binary=cve_bin,
            seeds_dir=cve_seeds,
            gguf_path=gguf,
            llama_cli=llama_cli,
            seeds=seeds,
            minutes=cve_minutes,
            stall_sec=5,
            out_root=Path("/tmp/out_cve"),
            minimize_first_crash=True,
        )

    final_report = {
        "target": target,
        "version": version,
        "gguf_path": str(gguf),
        "seeds": seeds,
        "standalone_brain2": standalone,
        "patched_cjson_4arm": patched_results,
        "cve_2019_1010239_4arm": cve_results,
    }
    report_path = eval_out / "combined_eval_summary.json"
    report_path.write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    _log(f"Saved full report to {report_path}")
    return final_report


@app.local_entrypoint()
def main(
    target: str = "cjson",
    version: str = "v2.0.0",
    seeds: str = "42,43,44",
    minutes: float = 2.0,
    stall_sec: int = 10,
    run_cve: bool = True,
    cve_minutes: float = 0.35,
    force_rebuild: bool = False,
    skip_merge: bool = False,
    standalone_only: bool = False,
) -> None:
    if skip_merge:
        gguf_path = (
            f"/vol/models/{target}/strategist/{version}/"
            f"neurofuzz-strategist-{target}-{version}-q4_k_m.gguf"
        )
        print("Using cached GGUF:", gguf_path, flush=True)
    else:
        gguf_meta = merge_and_quantize_gguf.remote(
            target=target,
            version=version,
            force_rebuild=force_rebuild,
        )
        print("GGUF Ready:", json.dumps(gguf_meta, indent=2), flush=True)
        gguf_path = gguf_meta["gguf_path"]

    report = eval_four_arms.remote(
        gguf_path=gguf_path,
        target=target,
        version=version,
        seeds_csv=seeds,
        minutes=minutes,
        stall_sec=stall_sec,
        run_cve=run_cve,
        cve_minutes=cve_minutes,
        standalone_only=standalone_only,
    )
    print("Standalone Brain 2 Summary:", flush=True)
    print(json.dumps(report["standalone_brain2"], indent=2), flush=True)
    if report.get("patched_cjson_4arm"):
        print("Patched cJSON Summary:", flush=True)
        print(json.dumps(report["patched_cjson_4arm"]["summary"], indent=2), flush=True)
    if report.get("cve_2019_1010239_4arm"):
        print("CVE-2019-1010239 Summary:", flush=True)
        print(json.dumps(report["cve_2019_1010239_4arm"]["summary"], indent=2), flush=True)
