"""DuckDB Parquet analytics and Matplotlib coverage plotter for NeuroFuzz benchmarks.

Queries standardized 7-column Parquet trial logs produced by `bench_afl_vs_nf.py`,
computes per-(target, fuzzer_name) summary statistics (median/mean edges, 95% CI,
median execs/sec, unique crashes, and time-to-first-crash), writes `summary_table.md`
and `summary_table.csv`, and renders headless PNG coverage-over-time plots
(`coverage_<target>.png`).

Usage:
    python3 modal_jobs/analyze_results.py --parquet-dir benchmarks_out --out-dir benchmarks_report
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SUMMARY_COLUMNS = (
    "target",
    "fuzzer_name",
    "trials",
    "median_final_edges",
    "mean_final_edges",
    "ci95_edges",
    "median_execs_per_sec",
    "total_unique_crashes",
    "min_time_to_first_crash_sec",
)

FUZZER_STYLES: dict[str, dict[str, str]] = {
    "neurofuzz": {"label": "NeuroFuzz", "color": "#1f77b4"},
    "aflpp": {"label": "AFL++", "color": "#d62728"},
}

SUMMARY_SQL = """
WITH per_trial AS (
    SELECT
        target,
        fuzzer_name,
        seed_id,
        MAX(total_edges) AS final_edges,
        MAX(total_execs) AS final_execs,
        MAX(elapsed_sec) AS max_elapsed_sec,
        CASE
            WHEN MAX(elapsed_sec) > 0 THEN CAST(MAX(total_execs) AS DOUBLE) / MAX(elapsed_sec)
            ELSE 0.0
        END AS execs_per_sec,
        MAX(unique_crashes) AS trial_crashes,
        MIN(CASE WHEN unique_crashes > 0 THEN elapsed_sec ELSE NULL END) AS first_crash_sec
    FROM telemetry
    GROUP BY target, fuzzer_name, seed_id
)
SELECT
    target,
    fuzzer_name,
    COUNT(*) AS trials,
    MEDIAN(final_edges) AS median_final_edges,
    AVG(final_edges) AS mean_final_edges,
    CASE
        WHEN COUNT(*) > 1
            THEN 1.96 * COALESCE(STDDEV_SAMP(final_edges), 0.0) / SQRT(COUNT(*))
        ELSE 0.0
    END AS ci95_edges,
    MEDIAN(execs_per_sec) AS median_execs_per_sec,
    CAST(SUM(trial_crashes) AS BIGINT) AS total_unique_crashes,
    MIN(first_crash_sec) AS min_time_to_first_crash_sec
FROM per_trial
GROUP BY target, fuzzer_name
ORDER BY
    target ASC,
    CASE fuzzer_name
        WHEN 'neurofuzz' THEN 0
        WHEN 'aflpp' THEN 1
        ELSE 2
    END,
    fuzzer_name ASC
"""

TIMESERIES_SQL = """
SELECT
    target,
    fuzzer_name,
    seed_id,
    elapsed_sec,
    total_edges
FROM telemetry
ORDER BY target ASC, fuzzer_name ASC, seed_id ASC, elapsed_sec ASC
"""


def _discover_parquet_files(parquet_dir: Path) -> list[str]:
    if not parquet_dir.exists():
        raise FileNotFoundError(f"Parquet directory does not exist: {parquet_dir}")
    files = sorted(str(p.resolve()) for p in parquet_dir.rglob("*.parquet") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No .parquet files found under: {parquet_dir}")
    return files


def _write_summary_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SUMMARY_COLUMNS))
        writer.writeheader()
        for row in rows:
            crash_sec = row["min_time_to_first_crash_sec"]
            writer.writerow(
                {
                    "target": row["target"],
                    "fuzzer_name": row["fuzzer_name"],
                    "trials": row["trials"],
                    "median_final_edges": f"{row['median_final_edges']:.2f}",
                    "mean_final_edges": f"{row['mean_final_edges']:.2f}",
                    "ci95_edges": f"{row['ci95_edges']:.2f}",
                    "median_execs_per_sec": f"{row['median_execs_per_sec']:.2f}",
                    "total_unique_crashes": row["total_unique_crashes"],
                    "min_time_to_first_crash_sec": (
                        "" if crash_sec is None else f"{crash_sec:.3f}"
                    ),
                }
            )


def _write_summary_markdown(rows: list[dict[str, Any]], out_path: Path) -> None:
    lines = [
        "| Target | Fuzzer | Trials | Median Final Edges | Mean Final Edges | 95% CI (Edges) | Median Execs/s | Total Unique Crashes | Min Time to First Crash (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in rows:
        crash_sec = row["min_time_to_first_crash_sec"]
        crash_str = "N/A" if crash_sec is None else f"{crash_sec:.2f}"
        lines.append(
            f"| `{row['target']}` | `{row['fuzzer_name']}` | {row['trials']} "
            f"| {row['median_final_edges']:.1f} | {row['mean_final_edges']:.1f} "
            f"| ±{row['ci95_edges']:.1f} | {row['median_execs_per_sec']:,.1f} "
            f"| {row['total_unique_crashes']} | {crash_str} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _sample_step_curve(times: np.ndarray, edges: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Evaluate a cumulative step-function edge curve onto a common time grid."""
    idx = np.searchsorted(times, grid, side="right") - 1
    sampled = np.where(idx >= 0, edges[np.clip(idx, 0, len(edges) - 1)], 0.0)
    return sampled.astype(np.float64)


def _plot_target_coverage(
    target: str,
    fuzzer_series: dict[str, dict[int, tuple[list[float], list[int]]]],
    out_path: Path,
) -> None:
    max_t = 0.0
    for seed_map in fuzzer_series.values():
        for times, _ in seed_map.values():
            if times:
                max_t = max(max_t, max(times))

    if max_t <= 0.0:
        max_t = 1.0

    num_points = int(min(240, max(25, round(max_t / 5.0) + 1)))
    grid_sec = np.linspace(0.0, max_t, num_points)
    use_minutes = max_t >= 120.0
    x_vals = grid_sec / 60.0 if use_minutes else grid_sec
    x_label = "Elapsed Time (minutes)" if use_minutes else "Elapsed Time (seconds)"

    fig, ax = plt.subplots(figsize=(8.5, 4.8))

    ordered_fuzzers = sorted(
        fuzzer_series.keys(),
        key=lambda name: (0 if name == "neurofuzz" else 1 if name == "aflpp" else 2, name),
    )

    max_seeds = 0
    for fuzzer_name in ordered_fuzzers:
        seed_map = fuzzer_series[fuzzer_name]
        max_seeds = max(max_seeds, len(seed_map))
        curves = []
        for _, (times, edges) in sorted(seed_map.items()):
            t_arr = np.asarray(times, dtype=np.float64)
            e_arr = np.asarray(edges, dtype=np.float64)
            curves.append(_sample_step_curve(t_arr, e_arr, grid_sec))

        matrix = np.vstack(curves)
        median_curve = np.median(matrix, axis=0)
        low_curve = np.min(matrix, axis=0)
        high_curve = np.max(matrix, axis=0)

        style = FUZZER_STYLES.get(fuzzer_name, {"label": fuzzer_name, "color": "#2ca02c"})
        label = (
            f"{style['label']} (median, n={len(curves)})"
            if len(curves) > 1
            else f"{style['label']} (n=1)"
        )
        ax.plot(x_vals, median_curve, label=label, color=style["color"], linewidth=2.2)
        if len(curves) > 1:
            ax.fill_between(
                x_vals,
                low_curve,
                high_curve,
                color=style["color"],
                alpha=0.18,
                label=f"{style['label']} min–max range",
            )

    ax.set_title(f"Edge Coverage Over Time — {target} (seeds={max_seeds})")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Discovered Coverage Edges")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def analyze_parquet_dir(parquet_dir: Path, out_dir: Path) -> list[dict[str, Any]]:
    """Query all Parquet benchmark logs under `parquet_dir` and emit tables and PNG plots."""
    parquet_files = _discover_parquet_files(parquet_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    try:
        con.read_parquet(parquet_files).create_view("telemetry", replace=True)

        raw_summary = con.execute(SUMMARY_SQL).fetchall()
        summary_rows: list[dict[str, Any]] = []
        for rec in raw_summary:
            summary_rows.append(
                {
                    "target": str(rec[0]),
                    "fuzzer_name": str(rec[1]),
                    "trials": int(rec[2]),
                    "median_final_edges": float(rec[3]),
                    "mean_final_edges": float(rec[4]),
                    "ci95_edges": float(rec[5]),
                    "median_execs_per_sec": float(rec[6]),
                    "total_unique_crashes": int(rec[7]),
                    "min_time_to_first_crash_sec": (
                        None if rec[8] is None else float(rec[8])
                    ),
                }
            )

        _write_summary_csv(summary_rows, out_dir / "summary_table.csv")
        _write_summary_markdown(summary_rows, out_dir / "summary_table.md")

        ts_rows = con.execute(TIMESERIES_SQL).fetchall()
    finally:
        con.close()

    by_target: dict[str, dict[str, dict[int, tuple[list[float], list[int]]]]] = {}
    for target, fuzzer_name, seed_id, elapsed_sec, total_edges in ts_rows:
        target_str = str(target)
        fuzzer_str = str(fuzzer_name)
        seed_int = int(seed_id)
        fuzzer_map = by_target.setdefault(target_str, {})
        seed_map = fuzzer_map.setdefault(fuzzer_str, {})
        times, edges = seed_map.setdefault(seed_int, ([], []))
        times.append(float(elapsed_sec))
        edges.append(int(total_edges))

    for target, fuzzer_series in sorted(by_target.items()):
        _plot_target_coverage(target, fuzzer_series, out_dir / f"coverage_{target}.png")

    return summary_rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze NeuroFuzz vs. AFL++ Parquet benchmarks with DuckDB and Matplotlib."
    )
    parser.add_argument(
        "--parquet-dir",
        type=Path,
        required=True,
        help="Directory tree containing benchmark .parquet files.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for summary_table.md, summary_table.csv, and coverage_<target>.png.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rows = analyze_parquet_dir(args.parquet_dir, args.out_dir)
    print(f"Analyzed {len(rows)} (target, fuzzer) groups -> {args.out_dir}")
    print((args.out_dir / "summary_table.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
