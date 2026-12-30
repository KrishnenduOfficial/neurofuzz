"""Warm-up dataset preprocessor for NeuroFuzz Brain 1 (The Reflex).

Reads `(input_NNNNNN.bin, bitmap_NNNNNN.bin)` pairs harvested by `neurofuzz warmup`,
normalizes raw input bytes to fixed-length `float32` vectors in `[0.0, 1.0]`, strips
all-zero columns from the 65,536-byte coverage bitmaps, and writes a deterministic
train/validation split (`dataset.npz`) alongside `edge_map.json`.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

BITMAP_SIZE = 65_536
MIN_VALID_PAIRS = 10
DEFAULT_INPUT_LEN = 1024
DEFAULT_VAL_RATIO = 0.2
DEFAULT_SEED = 42

_INPUT_PATTERN = re.compile(r"^input_(\d+)\.bin$")

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PreprocessSummary:
    """Metadata summary returned after preprocessing completes."""

    num_pairs: int
    num_train: int
    num_val: int
    input_len: int
    num_active_edges: int
    dataset_path: Path
    edge_map_path: Path


def discover_pairs(input_dir: Path) -> list[tuple[int, Path, Path]]:
    """Find matching `(input_<N>.bin, bitmap_<N>.bin)` pairs sorted by numeric suffix.

    Logs a warning and skips any `input_<N>.bin` file missing its bitmap counterpart.
    """
    if not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")

    matched: list[tuple[int, Path, Path]] = []
    for entry in input_dir.iterdir():
        if not entry.is_file():
            continue
        match = _INPUT_PATTERN.match(entry.name)
        if match is None:
            continue

        suffix = match.group(1)
        bitmap_path = input_dir / f"bitmap_{suffix}.bin"
        if not bitmap_path.is_file():
            logger.warning(
                "Skipping %s: missing matching bitmap file %s",
                entry.name,
                bitmap_path.name,
            )
            continue

        matched.append((int(suffix), entry, bitmap_path))

    # Sort numerically by suffix (tie-breaking on filename for deterministic order).
    matched.sort(key=lambda item: (item[0], item[1].name))
    return matched


def _load_bitmap(bitmap_path: Path) -> np.ndarray:
    """Read a raw 65,536-byte bitmap file and raise ValueError on any size mismatch."""
    raw = bitmap_path.read_bytes()
    if len(raw) != BITMAP_SIZE:
        raise ValueError(
            f"Bitmap {bitmap_path.name} has {len(raw)} bytes; expected exact {BITMAP_SIZE} bytes"
        )
    return np.frombuffer(raw, dtype=np.uint8)


def _normalize_input(input_path: Path, input_len: int) -> np.ndarray:
    """Read raw input bytes, truncate or right-pad with 0 to `input_len`, scale to [0.0, 1.0]."""
    raw = input_path.read_bytes()[:input_len]
    vec = np.zeros(input_len, dtype=np.float32)
    if raw:
        vec[: len(raw)] = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 255.0
    return vec


def preprocess_dataset(
    input_dir: Path,
    out_dir: Path,
    input_len: int = DEFAULT_INPUT_LEN,
    val_ratio: float = DEFAULT_VAL_RATIO,
    seed: int = DEFAULT_SEED,
) -> PreprocessSummary:
    """Preprocess warm-up pairs into `dataset.npz` and `edge_map.json`."""
    if input_len <= 0:
        raise ValueError(f"input_len must be positive, got {input_len}")
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be strictly between 0 and 1, got {val_ratio}")

    pairs = discover_pairs(input_dir)
    num_pairs = len(pairs)
    if num_pairs < MIN_VALID_PAIRS:
        raise ValueError(
            f"Found only {num_pairs} valid (input, bitmap) pairs in {input_dir}; "
            f"at least {MIN_VALID_PAIRS} pairs are required"
        )

    # Pass 1: Validate every bitmap length and accumulate active edge columns in 64 KB RAM.
    active_mask = np.zeros(BITMAP_SIZE, dtype=np.bool_)
    for _, _, bitmap_path in pairs:
        bitmap = _load_bitmap(bitmap_path)
        active_mask |= bitmap != 0

    active_edges = np.flatnonzero(active_mask)
    num_active = int(active_edges.size)
    if num_active == 0:
        raise ValueError(
            f"All {num_pairs} bitmaps in {input_dir} are completely empty (0 active edges)"
        )

    # Pass 2: Materialize only active edge columns to keep RAM usage well below 2 GB.
    x_all = np.empty((num_pairs, input_len), dtype=np.float32)
    y_all = np.empty((num_pairs, num_active), dtype=np.uint8)

    for idx, (_, input_path, bitmap_path) in enumerate(pairs):
        x_all[idx] = _normalize_input(input_path, input_len)
        bitmap = _load_bitmap(bitmap_path)
        y_all[idx] = (bitmap[active_edges] != 0).astype(np.uint8)

    # Deterministic shuffle and 80/20 (configurable) train/validation split.
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_pairs)

    val_count = int(round(num_pairs * val_ratio))
    val_count = max(1, min(val_count, num_pairs - 1))
    train_count = num_pairs - val_count

    train_idx = perm[:train_count]
    val_idx = perm[train_count:]

    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = out_dir / "dataset.npz"
    edge_map_path = out_dir / "edge_map.json"

    np.savez_compressed(
        dataset_path,
        X_train=x_all[train_idx],
        X_val=x_all[val_idx],
        Y_train=y_all[train_idx],
        Y_val=y_all[val_idx],
    )

    edge_map = {
        "input_len": int(input_len),
        "active_edges": [int(edge_idx) for edge_idx in active_edges.tolist()],
        "num_active": num_active,
    }
    edge_map_path.write_text(json.dumps(edge_map, indent=2) + "\n", encoding="utf-8")

    return PreprocessSummary(
        num_pairs=num_pairs,
        num_train=train_count,
        num_val=val_count,
        input_len=input_len,
        num_active_edges=num_active,
        dataset_path=dataset_path,
        edge_map_path=edge_map_path,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Preprocess NeuroFuzz warm-up (input, bitmap) pairs for Brain 1 training."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing input_NNNNNN.bin and bitmap_NNNNNN.bin pairs.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for dataset.npz and edge_map.json.",
    )
    parser.add_argument(
        "--input-len",
        type=int,
        default=DEFAULT_INPUT_LEN,
        help=f"Fixed normalized input length in bytes (default: {DEFAULT_INPUT_LEN}).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=DEFAULT_VAL_RATIO,
        help=f"Validation split ratio in (0, 1) (default: {DEFAULT_VAL_RATIO}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Deterministic RNG seed for train/val shuffling (default: {DEFAULT_SEED}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_arg_parser().parse_args(argv)
    summary = preprocess_dataset(
        input_dir=args.input_dir,
        out_dir=args.out_dir,
        input_len=args.input_len,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print(
        f"Preprocessed {summary.num_pairs} pairs "
        f"(train={summary.num_train}, val={summary.num_val}, "
        f"input_len={summary.input_len}, active_edges={summary.num_active_edges}) "
        f"-> {summary.dataset_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
