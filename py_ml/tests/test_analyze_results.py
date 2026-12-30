"""Unit tests for modal_jobs/analyze_results.py using synthetic Parquet telemetry."""

from __future__ import annotations

import csv
import importlib.util
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
ANALYZE_SCRIPT = REPO_ROOT / "modal_jobs" / "analyze_results.py"

PARQUET_SCHEMA = pa.schema(
    [
        ("fuzzer_name", pa.string()),
        ("target", pa.string()),
        ("seed_id", pa.int64()),
        ("elapsed_sec", pa.float64()),
        ("total_edges", pa.int64()),
        ("total_execs", pa.int64()),
        ("unique_crashes", pa.int64()),
    ]
)


def _load_analyze_module():
    spec = importlib.util.spec_from_file_location("analyze_results", ANALYZE_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_synthetic_parquet(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=PARQUET_SCHEMA)
    pq.write_table(table, path)


def test_analyze_results_generates_tables_and_plot_without_crashes(tmp_path: Path) -> None:
    parquet_root = tmp_path / "parquet"
    out_dir = tmp_path / "report"

    for seed_id, nf_final, afl_final in [(0, 260, 160), (1, 270, 165), (2, 280, 170)]:
        _write_synthetic_parquet(
            parquet_root / "cjson" / f"neurofuzz_seed{seed_id}.parquet",
            [
                {
                    "fuzzer_name": "neurofuzz",
                    "target": "cjson",
                    "seed_id": seed_id,
                    "elapsed_sec": 5.0,
                    "total_edges": nf_final - 40,
                    "total_execs": 125_000,
                    "unique_crashes": 0,
                },
                {
                    "fuzzer_name": "neurofuzz",
                    "target": "cjson",
                    "seed_id": seed_id,
                    "elapsed_sec": 10.0,
                    "total_edges": nf_final,
                    "total_execs": 250_000,
                    "unique_crashes": 0,
                },
            ],
        )
        _write_synthetic_parquet(
            parquet_root / "cjson" / f"aflpp_seed{seed_id}.parquet",
            [
                {
                    "fuzzer_name": "aflpp",
                    "target": "cjson",
                    "seed_id": seed_id,
                    "elapsed_sec": 5.0,
                    "total_edges": afl_final - 20,
                    "total_execs": 60_000,
                    "unique_crashes": 0,
                },
                {
                    "fuzzer_name": "aflpp",
                    "target": "cjson",
                    "seed_id": seed_id,
                    "elapsed_sec": 10.0,
                    "total_edges": afl_final,
                    "total_execs": 120_000,
                    "unique_crashes": 0,
                },
            ],
        )

    proc = subprocess.run(
        [
            sys.executable,
            str(ANALYZE_SCRIPT),
            "--parquet-dir",
            str(parquet_root),
            "--out-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"analyze_results.py failed:\n{proc.stderr}"

    md_path = out_dir / "summary_table.md"
    csv_path = out_dir / "summary_table.csv"
    png_path = out_dir / "coverage_cjson.png"

    assert md_path.is_file() and md_path.stat().st_size > 0
    assert csv_path.is_file() and csv_path.stat().st_size > 0
    assert png_path.is_file() and png_path.stat().st_size > 1_000
    assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    md_text = md_path.read_text(encoding="utf-8")
    assert "`cjson`" in md_text
    assert "`neurofuzz`" in md_text
    assert "`aflpp`" in md_text
    assert "| N/A |" in md_text

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 2
    by_fuzzer = {row["fuzzer_name"]: row for row in rows}
    assert float(by_fuzzer["neurofuzz"]["median_final_edges"]) == pytest.approx(270.0)
    assert float(by_fuzzer["neurofuzz"]["ci95_edges"]) > 0.0
    assert float(by_fuzzer["neurofuzz"]["median_execs_per_sec"]) == pytest.approx(25_000.0)
    assert int(by_fuzzer["neurofuzz"]["total_unique_crashes"]) == 0
    assert by_fuzzer["neurofuzz"]["min_time_to_first_crash_sec"] == ""

    assert float(by_fuzzer["aflpp"]["median_final_edges"]) == pytest.approx(165.0)
    assert float(by_fuzzer["aflpp"]["median_execs_per_sec"]) == pytest.approx(12_000.0)


def test_analyze_results_tracks_first_crash_time_across_seeds(tmp_path: Path) -> None:
    mod = _load_analyze_module()
    parquet_root = tmp_path / "parquet"
    out_dir = tmp_path / "report"

    _write_synthetic_parquet(
        parquet_root / "zlib" / "neurofuzz_seed0.parquet",
        [
            {
                "fuzzer_name": "neurofuzz",
                "target": "zlib",
                "seed_id": 0,
                "elapsed_sec": 15.0,
                "total_edges": 300,
                "total_execs": 400_000,
                "unique_crashes": 0,
            },
            {
                "fuzzer_name": "neurofuzz",
                "target": "zlib",
                "seed_id": 0,
                "elapsed_sec": 45.0,
                "total_edges": 320,
                "total_execs": 1_200_000,
                "unique_crashes": 1,
            },
        ],
    )
    _write_synthetic_parquet(
        parquet_root / "zlib" / "neurofuzz_seed1.parquet",
        [
            {
                "fuzzer_name": "neurofuzz",
                "target": "zlib",
                "seed_id": 1,
                "elapsed_sec": 30.0,
                "total_edges": 310,
                "total_execs": 800_000,
                "unique_crashes": 2,
            },
        ],
    )

    rows = mod.analyze_parquet_dir(parquet_root, out_dir)
    assert len(rows) == 1
    assert rows[0]["target"] == "zlib"
    assert rows[0]["total_unique_crashes"] == 3
    assert rows[0]["min_time_to_first_crash_sec"] == pytest.approx(30.0)
    assert (out_dir / "coverage_zlib.png").is_file()


def test_analyze_results_raises_on_empty_directory(tmp_path: Path) -> None:
    mod = _load_analyze_module()
    empty_dir = tmp_path / "empty_parquet"
    empty_dir.mkdir()

    with pytest.raises(FileNotFoundError):
        mod.analyze_parquet_dir(empty_dir, tmp_path / "report")
