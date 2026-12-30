"""Unit tests for py_ml/src/model.py and py_ml/src/train.py (P3-T2)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.model import ReflexSurrogate
from src.train import POS_WEIGHT_MAX, POS_WEIGHT_MIN, compute_pos_weight, main


def test_reflex_surrogate_shape_and_parameter_budget() -> None:
    model_small = ReflexSurrogate(num_active_edges=16)
    x = torch.rand((4, 1024), dtype=torch.float32)
    logits = model_small(x)
    assert logits.shape == (4, 16)
    assert model_small.count_parameters() > 2_000_000

    # Confirm 2M-4M parameter budget across typical active-edge counts (500..3500).
    params_500 = ReflexSurrogate(num_active_edges=500).count_parameters()
    params_3500 = ReflexSurrogate(num_active_edges=3500).count_parameters()
    assert 2_000_000 <= params_500 <= 4_000_000
    assert 2_000_000 <= params_3500 <= 4_000_000


def test_compute_pos_weight_clamps_extreme_imbalance() -> None:
    # Edge 0: 0 positives -> clamped to 20.0 (no inf/div-by-zero)
    # Edge 1: 1 positive out of 100 -> 99/1 clamped to 20.0
    # Edge 2: 50 positives out of 100 -> 1.0
    # Edge 3: 100 positives out of 100 -> 0/100 clamped to 1.0
    y = np.zeros((100, 4), dtype=np.uint8)
    y[0, 1] = 1
    y[:50, 2] = 1
    y[:, 3] = 1

    weights = compute_pos_weight(y)
    assert weights.shape == (4,)
    assert torch.isfinite(weights).all()
    assert float(weights.min()) >= POS_WEIGHT_MIN
    assert float(weights.max()) <= POS_WEIGHT_MAX
    assert np.isclose(float(weights[0]), POS_WEIGHT_MAX)
    assert np.isclose(float(weights[1]), POS_WEIGHT_MAX)
    assert np.isclose(float(weights[2]), 1.0)
    assert np.isclose(float(weights[3]), POS_WEIGHT_MIN)


def test_two_epoch_synthetic_cpu_training_writes_checkpoint_and_metrics(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(42)
    num_samples = 32
    num_active = 16

    x = rng.random((num_samples, 1024), dtype=np.float32)
    # Construct learnable synthetic labels with some rare edges to exercise pos_weight.
    y = (x[:, :num_active] > 0.5).astype(np.uint8)
    y[:, 0] = 0
    y[0, 0] = 1

    dataset_path = tmp_path / "dataset.npz"
    np.savez_compressed(
        dataset_path,
        X_train=x[:26],
        X_val=x[26:],
        Y_train=y[:26],
        Y_val=y[26:],
    )

    out_dir = tmp_path / "train_out"
    rc = main(
        [
            "--dataset",
            str(dataset_path),
            "--out-dir",
            str(out_dir),
            "--epochs",
            "2",
            "--batch-size",
            "8",
            "--lr",
            "1e-3",
            "--seed",
            "42",
        ]
    )
    assert rc == 0

    weights_path = out_dir / "reflex_weights.pt"
    metrics_path = out_dir / "metrics.json"
    assert weights_path.is_file()
    assert metrics_path.is_file()

    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    assert checkpoint["input_len"] == 1024
    assert checkpoint["num_active_edges"] == num_active

    reloaded = ReflexSurrogate(num_active_edges=num_active)
    reloaded.load_state_dict(checkpoint["state_dict"])

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    for key in ("test_accuracy", "micro_f1", "macro_f1"):
        assert key in metrics
        assert isinstance(metrics[key], float)
        assert 0.0 <= metrics[key] <= 1.0
    assert metrics["param_count"] == reloaded.count_parameters()
