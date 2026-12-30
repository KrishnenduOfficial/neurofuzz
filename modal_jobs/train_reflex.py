"""Detached Modal GPU training pipeline for NeuroFuzz Brain 1 (The Reflex).

Runs end-to-end preprocessing (`preprocess.py`), GPU training (`train.py`), and
combined forward + input-gradient ONNX export (`export_onnx.py`) on a Modal T4 GPU
backed by the persistent `neurofuzz-vol` Volume.

Usage (from repository root — recommended single-archive upload):
    tar -czf /tmp/cjson.tar.gz -C warmup_data/cjson .
    modal volume put --force neurofuzz-vol /tmp/cjson.tar.gz /warmup_data/cjson.tar.gz
    modal run --detach modal_jobs/train_reflex.py --target cjson
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

APP_NAME = "neurofuzz-train-reflex"
VOLUME_NAME = "neurofuzz-vol"
VOL_MOUNT = Path("/vol")

# Phase 3 exit gate targets (docs/SPEC.md & docs/tasks/PHASE-3-TASKS.md)
GATE_MIN_MACRO_F1 = 0.55
GATE_MIN_TEST_ACCURACY = 0.90
GATE_MAX_ONNX_MB = 20.0
GATE_MAX_TRAIN_SECONDS = 300.0

_PY_ML_SRC = Path(__file__).resolve().parent.parent / "py_ml" / "src"

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch==2.16.0",
    "numpy==2.6.0",
    "scikit-learn==1.10.0",
    "onnx==1.24.0",
    "onnxruntime==1.32.0",
)
if _PY_ML_SRC.is_dir():
    image = image.add_local_dir(
        str(_PY_ML_SRC),
        remote_path="/app/src",
        ignore=["__pycache__", "*.pyc"],
    )

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _stage_warmup_to_local_tmp(base_dir: Path, target: str) -> Path:
    """Stage warm-up pairs onto local container SSD (`/tmp`) to avoid FUSE RPC overhead.

    1. Prefers `/vol/warmup_data/<target>.tar.gz` (single sequential read + fast local extract).
    2. Falls back to parallel copying of raw `/vol/warmup_data/<target>` files into `/tmp`.
    """
    local_raw = Path("/tmp/neurofuzz_raw") / target
    if local_raw.exists():
        shutil.rmtree(local_raw)
    local_raw.mkdir(parents=True, exist_ok=True)

    archive_candidates = [
        VOL_MOUNT / "warmup_data" / f"{target}.tar.gz",
        base_dir / f"{target}.tar.gz",
    ]
    for archive in archive_candidates:
        if archive.is_file():
            t0 = time.perf_counter()
            print(f"[0/3] Extracting {archive} -> {local_raw} ...", flush=True)
            with tarfile.open(archive, "r:gz") as tar:
                tar.extractall(path=local_raw, filter="data")
            elapsed = time.perf_counter() - t0
            print(f"      Extracted archive in {elapsed:.2f}s", flush=True)
            if any(local_raw.glob("input_*.bin")):
                return local_raw
            nested_extracted = local_raw / target
            if nested_extracted.is_dir() and any(nested_extracted.glob("input_*.bin")):
                return nested_extracted
            raise FileNotFoundError(f"Archive {archive} contained no input_*.bin files.")

    # Fallback: locate raw directory on Volume and copy files in parallel to local SSD.
    src_dir: Path | None = None
    if base_dir.is_dir():
        if any(base_dir.glob("input_*.bin")):
            src_dir = base_dir
        elif (base_dir / target).is_dir() and any((base_dir / target).glob("input_*.bin")):
            src_dir = base_dir / target

    if src_dir is None:
        raise FileNotFoundError(
            f"Warm-up data for '{target}' not found on Modal Volume '{VOLUME_NAME}'. "
            f"Upload /warmup_data/{target}.tar.gz (recommended) or /warmup_data/{target}."
        )

    t0 = time.perf_counter()
    filenames = [
        entry.name
        for entry in os.scandir(src_dir)
        if entry.is_file() and entry.name.endswith(".bin")
    ]
    print(
        f"[0/3] Staging {len(filenames)} raw files from {src_dir} -> {local_raw} (64 threads) ...",
        flush=True,
    )

    def _copy_one(name: str) -> None:
        shutil.copyfile(src_dir / name, local_raw / name)

    with ThreadPoolExecutor(max_workers=64) as pool:
        list(pool.map(_copy_one, filenames))

    print(
        f"      Staged {len(filenames)} files to local SSD in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    return local_raw


@app.function(
    image=image,
    gpu="T4",
    timeout=600,
    volumes={str(VOL_MOUNT): vol},
)
def train_reflex_gpu(
    target: str = "cjson",
    epochs: int = 140,
    batch_size: int = 64,
    lr: float = 1.2e-3,
    max_pos_weight: float = 10.0,
    weight_decay: float = 3e-2,
    dropout: float = 0.3,
    seed: int = 42,
) -> dict[str, float | int | str | bool]:
    """Preprocess warm-up data, train Brain 1 on GPU, export reflex.onnx, and commit to Volume."""
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    from src.export_onnx import export_checkpoint_to_onnx
    from src.preprocess import preprocess_dataset
    from src.train import train_reflex

    vol.reload()

    pipeline_start = time.perf_counter()
    raw_dir = _stage_warmup_to_local_tmp(VOL_MOUNT / "warmup_data" / target, target)
    work_dir = Path("/tmp/neurofuzz_work") / target
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    model_out_dir = VOL_MOUNT / "models" / target
    model_out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Preprocess warm-up (input, bitmap) pairs from local SSD into dataset.npz + edge_map.json
    print(f"[1/3] Preprocessing warm-up pairs from {raw_dir} ...", flush=True)
    prep_summary = preprocess_dataset(
        input_dir=raw_dir,
        out_dir=work_dir,
        input_len=1024,
        val_ratio=0.2,
        seed=seed,
    )
    print(
        f"      pairs={prep_summary.num_pairs} (train={prep_summary.num_train}, "
        f"val={prep_summary.num_val}, active_edges={prep_summary.num_active_edges})",
        flush=True,
    )

    # Copy edge_map.json directly into persistent volume output
    vol_edge_map = model_out_dir / "edge_map.json"
    shutil.copy2(prep_summary.edge_map_path, vol_edge_map)

    # 2. Train ReflexSurrogate on Modal T4 GPU
    print(
        f"[2/3] Training ReflexSurrogate on GPU for {epochs} epochs "
        f"(batch_size={batch_size}, lr={lr}, max_pos_weight={max_pos_weight}, dropout={dropout}, wd={weight_decay}) ...",
        flush=True,
    )
    metrics = train_reflex(
        dataset_path=prep_summary.dataset_path,
        out_dir=model_out_dir,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
        max_pos_weight=max_pos_weight,
        weight_decay=weight_decay,
        dropout=dropout,
    )

    # 3. Export combined forward + input-gradient reflex.onnx
    print("[3/3] Exporting combined forward + input-gradient reflex.onnx ...", flush=True)
    weights_path = model_out_dir / "reflex_weights.pt"
    onnx_path = model_out_dir / "reflex.onnx"
    export_summary = export_checkpoint_to_onnx(
        weights_path=weights_path,
        out_path=onnx_path,
        edge_map_path=vol_edge_map,
        max_size_mb=GATE_MAX_ONNX_MB,
    )

    total_seconds = round(time.perf_counter() - pipeline_start, 3)

    # Enrich metrics.json with ONNX export size, total pipeline duration, and Phase 3 gate status
    test_accuracy = float(metrics["test_accuracy"])
    micro_f1 = float(metrics["micro_f1"])
    macro_f1 = float(metrics["macro_f1"])
    train_seconds = float(metrics["train_seconds"])
    onnx_size_mb = round(export_summary.size_mb, 3)

    gate_passed = (
        macro_f1 >= GATE_MIN_MACRO_F1
        and test_accuracy >= GATE_MIN_TEST_ACCURACY
        and onnx_size_mb < GATE_MAX_ONNX_MB
        and train_seconds < GATE_MAX_TRAIN_SECONDS
    )

    final_metrics: dict[str, float | int | str | bool] = {
        **metrics,
        "target": target,
        "onnx_size_mb": onnx_size_mb,
        "onnx_size_bytes": int(export_summary.size_bytes),
        "total_pipeline_seconds": total_seconds,
        "phase3_gate_passed": gate_passed,
    }
    (model_out_dir / "metrics.json").write_text(
        json.dumps(final_metrics, indent=2) + "\n",
        encoding="utf-8",
    )

    # 4. Persist all artifacts on the Modal Volume before container exit
    vol.commit()

    print("=== Brain 1 (The Reflex) Modal Training Summary ===", flush=True)
    print(f"target                 : {target}", flush=True)
    print(f"device                 : {final_metrics['device']}", flush=True)
    print(f"active_edges           : {final_metrics['num_active_edges']}", flush=True)
    print(f"test_accuracy          : {test_accuracy:.4f} (gate >= {GATE_MIN_TEST_ACCURACY:.2f})", flush=True)
    print(f"micro_f1               : {micro_f1:.4f}", flush=True)
    print(f"macro_f1               : {macro_f1:.4f} (gate >= {GATE_MIN_MACRO_F1:.2f})", flush=True)
    print(f"train_seconds          : {train_seconds:.2f}s (gate < {GATE_MAX_TRAIN_SECONDS:.0f}s)", flush=True)
    print(f"total_pipeline_seconds : {total_seconds:.2f}s", flush=True)
    print(f"reflex.onnx size       : {onnx_size_mb:.2f} MB (gate < {GATE_MAX_ONNX_MB:.0f} MB)", flush=True)
    print(f"phase3_gate_passed     : {gate_passed}", flush=True)
    print(
        f"volume_artifacts       : /models/{target}/{{reflex.onnx,edge_map.json,metrics.json,reflex_weights.pt}}",
        flush=True,
    )

    return final_metrics


@app.local_entrypoint()
def main(
    target: str = "cjson",
    epochs: int = 140,
    batch_size: int = 64,
    lr: float = 1.2e-3,
    max_pos_weight: float = 10.0,
    weight_decay: float = 3e-2,
    dropout: float = 0.3,
    seed: int = 42,
) -> None:
    """CLI entrypoint for `modal run --detach modal_jobs/train_reflex.py --target cjson`."""
    result = train_reflex_gpu.remote(
        target=target,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        max_pos_weight=max_pos_weight,
        weight_decay=weight_decay,
        dropout=dropout,
        seed=seed,
    )
    print(json.dumps(result, indent=2), flush=True)
