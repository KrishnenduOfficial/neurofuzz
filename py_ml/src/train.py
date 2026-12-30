"""Training and validation pipeline for NeuroFuzz Brain 1 (The Reflex).

Loads preprocessed `dataset.npz` from `P3-T1`, trains `ReflexSurrogate` with
clamped class-weighted `BCEWithLogitsLoss` and `AdamW`, evaluates validation
Accuracy, Micro-F1, and Macro-F1, and writes `reflex_weights.pt` + `metrics.json`.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.model import ReflexSurrogate

DEFAULT_EPOCHS = 50
DEFAULT_BATCH_SIZE = 64
DEFAULT_LR = 1e-3
DEFAULT_SEED = 42
POS_WEIGHT_MIN = 1.0
POS_WEIGHT_MAX = 20.0


def set_deterministic_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible training runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_pos_weight(
    y_train: np.ndarray,
    min_weight: float = POS_WEIGHT_MIN,
    max_weight: float = POS_WEIGHT_MAX,
) -> torch.Tensor:
    """Compute per-edge pos_weight = (num_neg / max(num_pos, 1)) clamped to [1.0, 20.0]."""
    if y_train.ndim != 2 or y_train.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D Y_train, got shape {y_train.shape}")

    num_samples = float(y_train.shape[0])
    num_pos = y_train.astype(np.float64).sum(axis=0)
    num_neg = num_samples - num_pos
    denom = np.maximum(num_pos, 1.0)
    weights = np.clip(num_neg / denom, min_weight, max_weight)
    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    x_val: np.ndarray,
    y_val: np.ndarray,
    criterion: nn.Module,
    device: torch.device,
    batch_size: int = 256,
) -> dict[str, float]:
    """Evaluate validation loss, element-wise accuracy, Micro-F1, and Macro-F1."""
    model.eval()
    val_ds = TensorDataset(
        torch.from_numpy(x_val.astype(np.float32, copy=False)),
        torch.from_numpy(y_val.astype(np.float32, copy=False)),
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    total_loss = 0.0
    total_examples = 0
    pred_chunks: list[np.ndarray] = []

    for xb, yb in val_loader:
        xb = xb.to(device)
        yb = yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)
        total_loss += float(loss.item()) * xb.shape[0]
        total_examples += int(xb.shape[0])
        preds = (torch.sigmoid(logits) >= 0.5).to(torch.uint8).cpu().numpy()
        pred_chunks.append(preds)

    y_pred = np.concatenate(pred_chunks, axis=0)
    y_true = (y_val != 0).astype(np.uint8)

    val_loss = total_loss / max(total_examples, 1)
    test_accuracy = float((y_pred == y_true).mean())
    micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    return {
        "val_loss": val_loss,
        "test_accuracy": test_accuracy,
        "micro_f1": micro_f1,
        "macro_f1": macro_f1,
    }


def train_reflex(
    dataset_path: Path,
    out_dir: Path,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    seed: int = DEFAULT_SEED,
    device_override: str | None = None,
) -> dict[str, float | int | str]:
    """Train ReflexSurrogate on `dataset.npz` and persist `reflex_weights.pt` + `metrics.json`."""
    if epochs <= 0:
        raise ValueError(f"epochs must be positive, got {epochs}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if lr <= 0.0:
        raise ValueError(f"lr must be positive, got {lr}")
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    set_deterministic_seed(seed)

    if device_override is not None:
        device = torch.device(device_override)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with np.load(dataset_path) as data:
        x_train = data["X_train"].astype(np.float32, copy=False)
        x_val = data["X_val"].astype(np.float32, copy=False)
        y_train = data["Y_train"].astype(np.uint8, copy=False)
        y_val = data["Y_val"].astype(np.uint8, copy=False)

    input_len = int(x_train.shape[1])
    num_active_edges = int(y_train.shape[1])

    model = ReflexSurrogate(
        num_active_edges=num_active_edges,
        input_len=input_len,
    ).to(device)

    pos_weight = compute_pos_weight(y_train).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    train_ds = TensorDataset(
        torch.from_numpy(x_train),
        torch.from_numpy(y_train.astype(np.float32)),
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, len(train_ds)),
        shuffle=True,
        generator=generator,
    )

    best_score: tuple[float, float] = (-1.0, float("-inf"))
    best_epoch = 0
    best_metrics: dict[str, float] = {}
    best_state_dict: dict[str, torch.Tensor] | None = None

    start_time = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * xb.shape[0]
            seen += int(xb.shape[0])

        train_loss = running_loss / max(seen, 1)
        val_metrics = evaluate_model(model, x_val, y_val, criterion, device)

        # Rank checkpoints primarily by Macro-F1, breaking ties by lower validation loss.
        score = (val_metrics["macro_f1"], -val_metrics["val_loss"])
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_metrics = {**val_metrics, "train_loss": train_loss}
            best_state_dict = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

    elapsed_sec = time.perf_counter() - start_time
    assert best_state_dict is not None

    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "reflex_weights.pt"
    metrics_path = out_dir / "metrics.json"

    # Store only plain Python primitives + CPU tensors so torch.load(..., weights_only=True) works.
    checkpoint = {
        "input_len": input_len,
        "num_active_edges": num_active_edges,
        "best_epoch": best_epoch,
        "state_dict": best_state_dict,
    }
    torch.save(checkpoint, weights_path)

    metrics_payload: dict[str, float | int | str] = {
        "test_accuracy": float(best_metrics["test_accuracy"]),
        "micro_f1": float(best_metrics["micro_f1"]),
        "macro_f1": float(best_metrics["macro_f1"]),
        "val_loss": float(best_metrics["val_loss"]),
        "train_loss": float(best_metrics["train_loss"]),
        "best_epoch": int(best_epoch),
        "epochs": int(epochs),
        "num_train": int(x_train.shape[0]),
        "num_val": int(x_val.shape[0]),
        "num_active_edges": int(num_active_edges),
        "param_count": int(model.count_parameters()),
        "device": str(device),
        "train_seconds": round(elapsed_sec, 3),
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")

    return metrics_payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train Brain 1 (ReflexSurrogate) on a preprocessed NeuroFuzz dataset."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to preprocessed dataset.npz from py_ml/src/preprocess.py.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for reflex_weights.pt and metrics.json.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help=f"Number of training epochs (default: {DEFAULT_EPOCHS}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Mini-batch size (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=DEFAULT_LR,
        help=f"AdamW learning rate (default: {DEFAULT_LR}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Deterministic RNG seed (default: {DEFAULT_SEED}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metrics = train_reflex(
        dataset_path=args.dataset,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )
    print(
        f"Training complete (device={metrics['device']}, epochs={metrics['epochs']}, "
        f"best_epoch={metrics['best_epoch']}, params={metrics['param_count']:,}): "
        f"test_accuracy={metrics['test_accuracy']:.4f}, "
        f"micro_f1={metrics['micro_f1']:.4f}, "
        f"macro_f1={metrics['macro_f1']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
