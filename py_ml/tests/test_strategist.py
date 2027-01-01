"""Unit tests for Brain 2 (Strategist) dataset builder, dry-run QLoRA manifest, and offline inference."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from strategist_dataset import build_strategist_examples, write_jsonl
from strategist_infer import heuristic_stall_break
from train_strategist import train_qlora


def test_strategist_dataset_and_dry_run_manifest(tmp_path: Path) -> None:
    blobs = [
        b'{"a": 1, "ok": true}',
        b'[1, 2, 3, null]',
        b'{"nested": {"k": -0}}',
        b'"escaped\\u0000string"',
        b'[false, 1e309]',
    ]
    examples = build_strategist_examples("cjson", blobs, harness_snippet="cJSON_Parse(buf);")
    assert len(examples) >= 1
    assert len(examples[0]["messages"]) == 3

    ds_path = tmp_path / "train.jsonl"
    assert write_jsonl(examples, ds_path) == len(examples)

    manifest_path = train_qlora(
        dataset_path=ds_path,
        out_dir=tmp_path / "bundle",
        target_name="cjson",
        dry_run=True,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["target"] == "cjson"
    assert len(manifest["artifacts"]) == 1
    assert len(manifest["artifacts"][0]["sha256"]) == 64


def test_strategist_offline_heuristic_returns_tokens_and_seeds() -> None:
    res = heuristic_stall_break({"target": "cjson", "sample_seeds_hex": ["7b7d"]})
    assert len(res["tokens"]) >= 3
    assert len(res["seeds_hex"]) >= 1
    assert bytes.fromhex(res["seeds_hex"][0]).startswith(b"{")
