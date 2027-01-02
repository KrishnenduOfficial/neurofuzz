"""Fully detached Modal L4 job: train universal 8-family Brain 2 QLoRA + export Q4_K_M GGUFs."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

app = modal.App("neurofuzz-train-universal-brain2")
vol = modal.Volume.from_name("neurofuzz-vol", create_if_missing=True)

# Matches eval_brain2_combined.py merge_image layers first so Modal reuses cached llama-quantize.
train_universal_image = (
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
    .pip_install("bitsandbytes", "trl", "datasets")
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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _export_hf_dir_to_q4km(hf_dir: Path, gguf_out: Path, work_f16: Path, quant: str = "Q4_K_M") -> dict:
    gguf_out.parent.mkdir(parents=True, exist_ok=True)
    _log(f"Converting {hf_dir.name} -> F16 GGUF...")
    subprocess.run(
        [
            "python3",
            "/opt/llama.cpp/convert_hf_to_gguf.py",
            str(hf_dir),
            "--outfile",
            str(work_f16),
            "--outtype",
            "f16",
        ],
        check=True,
    )
    _log(f"Quantizing F16 GGUF -> {gguf_out.name} ({quant})...")
    subprocess.run(
        [
            "/opt/llama.cpp/build/bin/llama-quantize",
            str(work_f16),
            str(gguf_out),
            quant,
        ],
        check=True,
    )
    work_f16.unlink(missing_ok=True)
    sha = _sha256_file(gguf_out)
    meta = {
        "gguf_path": str(gguf_out),
        "quant": quant,
        "bytes": gguf_out.stat().st_size,
        "sha256": sha,
    }
    (gguf_out.parent / f"{gguf_out.name}.sha256").write_text(
        f"{sha}  {gguf_out.name}\n", encoding="utf-8"
    )
    (gguf_out.parent / f"{gguf_out.name}.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return meta


@app.function(
    image=train_universal_image,
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=3600,
    volumes={"/vol": vol},
)
def train_and_export_universal(
    base_model: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    version: str = "v2.1.0",
    examples_per_family: int = 128,
    val_per_family: int = 16,
    epochs: int = 3,
    learning_rate: float = 1.5e-4,
    seed: int = 42,
    quant: str = "Q4_K_M",
) -> dict:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.monotonic()
    vol.reload()

    work = Path("/tmp/work_universal")
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree("/src/neurofuzz", work)
    sys.path.insert(0, str(work / "py_ml/src"))

    from strategist_dataset import (
        HOLDOUT_FAMILIES,
        TRAIN_FAMILIES,
        build_holdout_eval_suite,
        build_universal_dataset,
        write_jsonl,
    )
    from train_strategist import train_qlora

    bundle_dir = Path(f"/vol/models/universal/strategist/{version}")
    ds_dir = bundle_dir / "dataset"
    ds_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build clean 8-family train/val splits + 2-family unseen holdout eval suite
    extra_dirs = {
        fam: work / "targets" / fam / "seeds"
        for fam in TRAIN_FAMILIES
        if (work / "targets" / fam / "seeds").is_dir()
    }
    train_ex, val_ex = build_universal_dataset(
        examples_per_family=examples_per_family,
        val_per_family=val_per_family,
        seed=seed,
        extra_seed_dirs=extra_dirs,
    )
    train_jsonl = ds_dir / "universal_train.jsonl"
    val_jsonl = ds_dir / "universal_val.jsonl"
    holdout_json = ds_dir / "holdout_eval_suite.json"
    n_train = write_jsonl(train_ex, train_jsonl)
    n_val = write_jsonl(val_ex, val_jsonl)
    holdout_suite = build_holdout_eval_suite()
    holdout_json.write_text(json.dumps(holdout_suite, indent=2) + "\n", encoding="utf-8")
    _log(
        f"Dataset ready: {n_train} train, {n_val} val across {len(TRAIN_FAMILIES)} families; "
        f"{len(holdout_suite)} holdout/probe prompts (unseen={list(HOLDOUT_FAMILIES)})."
    )

    # 2. Train 4-bit NF4 QLoRA universal adapter with epoch val-loss evaluation
    _log(f"Starting QLoRA training ({base_model}, epochs={epochs}, lr={learning_rate})...")
    manifest_path = train_qlora(
        dataset_path=train_jsonl,
        val_dataset_path=val_jsonl,
        out_dir=bundle_dir,
        target_name="universal",
        base_model=base_model,
        version=version,
        epochs=epochs,
        lora_r=16,
        lora_alpha=32,
        learning_rate=learning_rate,
        dry_run=False,
    )
    train_metrics = json.loads((bundle_dir / "train_metrics.json").read_text(encoding="utf-8"))
    _log(f"QLoRA training complete. Metrics: {json.dumps(train_metrics)}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Export unmodified base Q4_K_M GGUF once (for zero-shot holdout shootout)
    base_dir = Path("/vol/models/base")
    base_gguf = base_dir / f"qwen2.5-coder-1.5b-instruct-{quant.lower()}.gguf"
    base_meta_path = base_dir / f"{base_gguf.name}.json"

    _log(f"Loading FP16 base model {base_model} for GGUF exports...")
    tokenizer = AutoTokenizer.from_pretrained(str(bundle_dir / "adapter"))
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    if base_gguf.is_file() and base_meta_path.is_file():
        _log(f"Reusing cached base GGUF: {base_gguf}")
        base_gguf_meta = json.loads(base_meta_path.read_text(encoding="utf-8"))
    else:
        base_hf_tmp = Path("/tmp/base_hf")
        if base_hf_tmp.exists():
            shutil.rmtree(base_hf_tmp)
        base.save_pretrained(str(base_hf_tmp), safe_serialization=True)
        tokenizer.save_pretrained(str(base_hf_tmp))
        base_gguf_meta = _export_hf_dir_to_q4km(
            base_hf_tmp, base_gguf, Path("/tmp/base_f16.gguf"), quant=quant
        )
        shutil.rmtree(base_hf_tmp, ignore_errors=True)

    # 4. Merge universal LoRA adapter -> FP16 -> Q4_K_M GGUF
    _log("Merging universal LoRA adapter into base weights...")
    merged_hf_tmp = Path("/tmp/universal_merged_hf")
    if merged_hf_tmp.exists():
        shutil.rmtree(merged_hf_tmp)
    peft_model = PeftModel.from_pretrained(base, str(bundle_dir / "adapter"))
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(merged_hf_tmp), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_hf_tmp))

    del merged, peft_model, base
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    univ_gguf = bundle_dir / f"neurofuzz-strategist-universal-{version}-{quant.lower()}.gguf"
    univ_gguf_meta = _export_hf_dir_to_q4km(
        merged_hf_tmp, univ_gguf, Path("/tmp/universal_f16.gguf"), quant=quant
    )
    shutil.rmtree(merged_hf_tmp, ignore_errors=True)

    summary = {
        "version": version,
        "base_model": base_model,
        "train_families": list(TRAIN_FAMILIES),
        "holdout_families": list(HOLDOUT_FAMILIES),
        "train_examples": n_train,
        "val_examples": n_val,
        "holdout_eval_prompts": len(holdout_suite),
        "manifest_path": str(manifest_path),
        "train_metrics": train_metrics,
        "universal_gguf": univ_gguf_meta,
        "base_gguf": base_gguf_meta,
        "elapsed_sec": round(time.monotonic() - t_start, 1),
    }
    (bundle_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    vol.commit()
    _log(f"Universal Brain 2 export finished in {summary['elapsed_sec']}s.")
    return summary


@app.local_entrypoint()
def main(
    version: str = "v2.1.0",
    examples_per_family: int = 128,
    val_per_family: int = 16,
    epochs: int = 3,
    lr: float = 1.5e-4,
    spawn: bool = False,
) -> None:
    """Train & export Universal Brain 2 (blocking by default; pass --spawn with `modal run --detach`)."""
    if spawn:
        call = train_and_export_universal.spawn(
            version=version,
            examples_per_family=examples_per_family,
            val_per_family=val_per_family,
            epochs=epochs,
            learning_rate=lr,
        )
        print(f"SPAWNED_CALL_ID={call.object_id}", flush=True)
        print("Spawned async run (use `modal run --detach ... --spawn` to disconnect safely).", flush=True)
        print(f"Summary path on neurofuzz-vol: /models/universal/strategist/{version}/train_summary.json", flush=True)
    else:
        res = train_and_export_universal.remote(
            version=version,
            examples_per_family=examples_per_family,
            val_per_family=val_per_family,
            epochs=epochs,
            learning_rate=lr,
        )
        print(json.dumps(res, indent=2), flush=True)
