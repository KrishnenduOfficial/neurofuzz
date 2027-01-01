"""Brain 2 (Strategist) 4-bit QLoRA fine-tuning and manifest exporter for NeuroFuzz v2.0.

Defaults to Apache-2.0 `Qwen/Qwen2.5-Coder-1.5B-Instruct` with 4-bit NF4 QLoRA.
Supports `--dry-run` for local 8 GB CPU validation without downloading base weights.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from strategist_dataset import sha256_file

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def write_adapter_manifest(
    out_dir: Path,
    target_name: str,
    version: str,
    base_model: str,
    artifact_files: list[Path],
) -> Path:
    """Writes a SHA-256 verified manifest.json consumable by `neurofuzz update --verify-manifest`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts = []
    for path in sorted(artifact_files):
        if path.is_file():
            artifacts.append(
                {
                    "filename": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "target": target_name,
        "version": version,
        "base_model": base_model,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "artifacts": artifacts,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def validate_dataset_jsonl(dataset_path: Path) -> int:
    count = 0
    with dataset_path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, 1):
            raw = raw.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            msgs = obj.get("messages")
            if not isinstance(msgs, list) or len(msgs) < 3:
                raise ValueError(f"{dataset_path}:{line_no}: expected >= 3 chat messages")
            count += 1
    if count == 0:
        raise ValueError(f"{dataset_path}: dataset contains 0 examples")
    return count


def train_qlora(
    dataset_path: Path,
    out_dir: Path,
    target_name: str,
    base_model: str = DEFAULT_BASE_MODEL,
    version: str = "v2.0.0",
    epochs: int = 2,
    lora_r: int = 16,
    lora_alpha: int = 32,
    dry_run: bool = False,
) -> Path:
    num_examples = validate_dataset_jsonl(dataset_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    if dry_run:
        stub_cfg = out_dir / "adapter_config.json"
        stub_cfg.write_text(
            json.dumps(
                {
                    "dry_run": True,
                    "base_model_name_or_path": base_model,
                    "r": lora_r,
                    "lora_alpha": lora_alpha,
                    "num_examples": num_examples,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return write_adapter_manifest(out_dir, target_name, version, base_model, [stub_cfg])

    # Heavy GPU dependencies imported lazily so CPU-only tests stay lightweight.
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
    from trl import SFTTrainer

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)

    ds = load_dataset("json", data_files=str(dataset_path), split="train")
    train_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=10,
        save_strategy="no",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        report_to="none",
    )
    trainer = SFTTrainer(
        model=model,
        args=train_args,
        train_dataset=ds,
        processing_class=tokenizer,
    )
    trainer.train()

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    artifacts = [p for p in adapter_dir.iterdir() if p.is_file()]
    return write_adapter_manifest(out_dir, target_name, version, base_model, artifacts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Brain 2 Strategist QLoRA adapter")
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--target", required=True)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--version", default="v2.0.0")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    manifest = train_qlora(
        dataset_path=args.dataset,
        out_dir=args.out_dir,
        target_name=args.target,
        base_model=args.base_model,
        version=args.version,
        epochs=args.epochs,
        dry_run=args.dry_run,
    )
    print(f"Strategist manifest written to {manifest}")


if __name__ == "__main__":
    main()
