"""Unit tests for py_ml/src/preprocess.py (P3-T1)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest

from src.preprocess import BITMAP_SIZE, main, preprocess_dataset


def _write_synthetic_pairs(
    raw_dir: Path,
    count: int = 20,
    active_edges: tuple[int, ...] = (5, 128, 4096, 65_535),
) -> None:
    """Create `count` synthetic (input_NNNNNN.bin, bitmap_NNNNNN.bin) pairs."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        # Mix short, exact, and longer-than-1024 inputs including boundary byte values 0 and 255.
        if i % 3 == 0:
            payload = bytes([0, 255, i % 256, (i * 17) % 256])
        elif i % 3 == 1:
            payload = bytes((i + j) % 256 for j in range(1200))
        else:
            payload = bytes([127] * 1024)

        (raw_dir / f"input_{i:06d}.bin").write_bytes(payload)

        bitmap = bytearray(BITMAP_SIZE)
        # Ensure every requested active edge fires at least once with varying non-zero hit counts.
        bitmap[active_edges[i % len(active_edges)]] = (i % 5) + 1
        if i % 2 == 0:
            bitmap[active_edges[0]] = 255
        (raw_dir / f"bitmap_{i:06d}.bin").write_bytes(bitmap)


def test_preprocess_shapes_normalization_and_active_edge_filtering(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "processed"
    expected_edges = (5, 128, 4096, 65_535)
    _write_synthetic_pairs(raw_dir, count=20, active_edges=expected_edges)

    rc = main(
        [
            "--input-dir",
            str(raw_dir),
            "--out-dir",
            str(out_dir),
            "--input-len",
            "1024",
            "--val-ratio",
            "0.2",
            "--seed",
            "42",
        ]
    )
    assert rc == 0

    data = np.load(out_dir / "dataset.npz")
    x_train = data["X_train"]
    x_val = data["X_val"]
    y_train = data["Y_train"]
    y_val = data["Y_val"]

    k = len(expected_edges)
    assert x_train.shape == (16, 1024)
    assert x_val.shape == (4, 1024)
    assert y_train.shape == (16, k)
    assert y_val.shape == (4, k)

    assert x_train.dtype == np.float32
    assert x_val.dtype == np.float32
    assert y_train.dtype == np.uint8
    assert y_val.dtype == np.uint8

    # Normalization bounds [0.0, 1.0] and binarized labels {0, 1}.
    assert float(x_train.min()) >= 0.0 and float(x_train.max()) <= 1.0
    assert float(x_val.min()) >= 0.0 and float(x_val.max()) <= 1.0
    assert set(np.unique(y_train).tolist()).issubset({0, 1})
    assert set(np.unique(y_val).tolist()).issubset({0, 1})

    # All-zero columns stripped and edge_map.json matches schema & K.
    edge_map = json.loads((out_dir / "edge_map.json").read_text(encoding="utf-8"))
    assert edge_map == {
        "input_len": 1024,
        "active_edges": list(expected_edges),
        "num_active": k,
    }


def test_preprocess_deterministic_split_with_same_seed(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    _write_synthetic_pairs(raw_dir, count=20)

    preprocess_dataset(raw_dir, out_a, seed=1337)
    preprocess_dataset(raw_dir, out_b, seed=1337)

    a = np.load(out_a / "dataset.npz")
    b = np.load(out_b / "dataset.npz")
    for key in ("X_train", "X_val", "Y_train", "Y_val"):
        assert np.array_equal(a[key], b[key])

    assert (out_a / "edge_map.json").read_text(encoding="utf-8") == (
        out_b / "edge_map.json"
    ).read_text(encoding="utf-8")


def test_preprocess_skips_unmatched_input_with_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    _write_synthetic_pairs(raw_dir, count=20)
    (raw_dir / "input_999999.bin").write_bytes(b"orphan_input")

    with caplog.at_level(logging.WARNING):
        summary = preprocess_dataset(raw_dir, out_dir, seed=42)

    assert summary.num_pairs == 20
    assert any("input_999999.bin" in rec.message for rec in caplog.records)


def test_preprocess_error_conditions(tmp_path: Path) -> None:
    # 1. Fewer than 10 valid pairs raises ValueError.
    too_few_dir = tmp_path / "too_few"
    _write_synthetic_pairs(too_few_dir, count=9)
    with pytest.raises(ValueError, match="at least 10"):
        preprocess_dataset(too_few_dir, tmp_path / "out_few")

    # 2. All-zero bitmaps (0 active edges) raises ValueError.
    empty_bm_dir = tmp_path / "empty_bm"
    empty_bm_dir.mkdir()
    zeros = bytes(BITMAP_SIZE)
    for i in range(10):
        (empty_bm_dir / f"input_{i:06d}.bin").write_bytes(b"abc")
        (empty_bm_dir / f"bitmap_{i:06d}.bin").write_bytes(zeros)
    with pytest.raises(ValueError, match="0 active edges"):
        preprocess_dataset(empty_bm_dir, tmp_path / "out_empty")

    # 3. Invalid bitmap length (!= 65536 bytes) raises ValueError.
    bad_len_dir = tmp_path / "bad_len"
    _write_synthetic_pairs(bad_len_dir, count=10)
    (bad_len_dir / "bitmap_000003.bin").write_bytes(b"\x01" * 100)
    with pytest.raises(ValueError, match="expected exact 65536 bytes"):
        preprocess_dataset(bad_len_dir, tmp_path / "out_bad_len")
