"""Detached Modal GPU job to fine-tune NeuroFuzz v2.0 Brain 2 (Strategist) QLoRA adapter."""

from __future__ import annotations

import importlib.util
import sys
import tarfile
from pathlib import Path

import modal

app = modal.App("neurofuzz-train-strategist")
vol = modal.Volume.from_name("neurofuzz-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers>=4.46.0",
        "peft>=0.13.0",
        "bitsandbytes>=0.44.0",
        "trl>=0.12.0",
        "datasets>=3.0.0",
        "accelerate>=1.0.0",
    )
    .add_local_dir("py_ml/src", remote_path="/root/py_ml_src")
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@app.function(
    image=image,
    gpu="L4",
    timeout=3600,
    volumes={"/vol": vol},
)
def train_strategist_remote(
    target: str = "cjson",
    base_model: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    version: str = "v2.0.0",
    epochs: int = 2,
) -> str:
    src_dir = Path("/root/py_ml_src")
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    dataset_mod = _load_module("strategist_dataset", src_dir / "strategist_dataset.py")
    trainer_mod = _load_module("nf_train_strategist", src_dir / "train_strategist.py")

    archive = Path(f"/vol/warmup_data/{target}.tar.gz")
    if not archive.is_file():
        raise FileNotFoundError(f"Warmup archive not found on volume: {archive}")

    work_dir = Path(f"/tmp/strategist_{target}")
    extract_dir = work_dir / "warmup"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(path=extract_dir, filter="data")

    blobs = dataset_mod.load_warmup_inputs(extract_dir)
    examples = dataset_mod.build_strategist_examples(target_name=target, seed_blobs=blobs)
    dataset_path = work_dir / "strategist_train.jsonl"
    dataset_mod.write_jsonl(examples, dataset_path)

    out_dir = Path(f"/vol/models/{target}/strategist/{version}")
    manifest_path = trainer_mod.train_qlora(
        dataset_path=dataset_path,
        out_dir=out_dir,
        target_name=target,
        base_model=base_model,
        version=version,
        epochs=epochs,
        dry_run=False,
    )
    vol.commit()
    return str(manifest_path)


@app.local_entrypoint()
def main(
    target: str = "cjson",
    base_model: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    version: str = "v2.0.0",
    epochs: int = 2,
) -> None:
    manifest = train_strategist_remote.remote(
        target=target,
        base_model=base_model,
        version=version,
        epochs=epochs,
    )
    print(f"Remote Brain 2 Strategist trained & verified at: {manifest}")
