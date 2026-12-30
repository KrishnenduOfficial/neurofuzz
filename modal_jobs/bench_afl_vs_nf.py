"""Parallel multi-seed CPU benchmark runner comparing NeuroFuzz vs. stock AFL++ on Modal.

Pre-compiles all three targets (`cjson`, `zlib`, `libpng`) for both NeuroFuzz and
AFL++ persistent mode inside the cached Ubuntu 24.04 Modal image, fans out fixed-seed
trials in parallel via `.starmap()`, and writes standardized 7-column Parquet logs to
`/vol/benchmarks/<target>/<fuzzer_name>_seed<seed_id>.parquet` on `neurofuzz-vol`.

Usage (from repository root):
    modal run --detach modal_jobs/bench_afl_vs_nf.py --targets cjson --seeds 1 --minutes 5
    modal run --detach modal_jobs/bench_afl_vs_nf.py --targets cjson,zlib,libpng --seeds 3 --minutes 30
"""

from __future__ import annotations

import base64
import csv
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "neurofuzz-bench-afl-vs-nf"
VOLUME_NAME = "neurofuzz-vol"
VOL_MOUNT = Path("/vol")
WORKSPACE_DIR = Path("/workspace")
BINS_DIR = Path("/opt/neurofuzz_bins")

ORT_VERSION = "1.32.0"
RUST_TOOLCHAIN = "1.101.0"
SUPPORTED_TARGETS = ("cjson", "zlib", "libpng")
SUPPORTED_FUZZERS = ("neurofuzz", "aflpp")

_REPO_ROOT = Path(__file__).resolve().parent.parent

_BUILD_ALL_TARGETS_SCRIPT = r"""
set -euo pipefail
mkdir -p /opt/neurofuzz_bins /tmp/afl_build

# 1. Build all three NeuroFuzz release binaries
cd /workspace/rust_core
for target in cjson zlib libpng; do
  echo "[image] Building neurofuzz_${target}..."
  NEUROFUZZ_TARGET="${target}" cargo build --release -j 2
  cp target/release/neurofuzz "/opt/neurofuzz_bins/neurofuzz_${target}"
done
cargo clean

# 2. Create shared AFL++ persistent-mode driver calling nf_target_fuzz_one
cat <<'CPP' > /tmp/afl_build/afl_driver.cpp
#include <cstddef>
#include <cstdint>
#include <unistd.h>

extern "C" int nf_target_fuzz_one(const uint8_t* data, size_t len);

__AFL_FUZZ_INIT();

int main() {
#ifdef __AFL_HAVE_MANUAL_CONTROL
    __AFL_INIT();
#endif
    unsigned char* buf = __AFL_FUZZ_TESTCASE_BUF;
    while (__AFL_LOOP(10000)) {
        int len = __AFL_FUZZ_TESTCASE_LEN;
        if (len > 0) {
            (void)nf_target_fuzz_one(buf, static_cast<size_t>(len));
        }
    }
    return 0;
}
CPP

cd /workspace
echo "[image] Building afl_cjson..."
afl-clang-fast -O2 -I targets/cjson/vendor -c targets/cjson/vendor/cJSON.c -o /tmp/afl_build/cJSON.o
afl-clang-fast++ -std=c++20 -O2 -I targets/cjson \
  /tmp/afl_build/afl_driver.cpp \
  targets/cjson/harness.cpp \
  /tmp/afl_build/cJSON.o \
  -lm -o /opt/neurofuzz_bins/afl_cjson

ZLIB_SRCS="adler32.c compress.c crc32.c deflate.c infback.c inffast.c inflate.c inftrees.c trees.c uncompr.c zutil.c"
echo "[image] Building afl_zlib..."
ZLIB_AFL_OBJS=""
for src in ${ZLIB_SRCS}; do
  obj="/tmp/afl_build/zlib_afl_${src%.c}.o"
  afl-clang-fast -O2 -I targets/zlib/vendor -c "targets/zlib/vendor/${src}" -o "${obj}"
  ZLIB_AFL_OBJS="${ZLIB_AFL_OBJS} ${obj}"
done
afl-clang-fast++ -std=c++20 -O2 -I targets/zlib -I targets/zlib/vendor \
  /tmp/afl_build/afl_driver.cpp \
  targets/zlib/harness.cpp \
  ${ZLIB_AFL_OBJS} \
  -lm -o /opt/neurofuzz_bins/afl_zlib

PNG_SRCS="png.c pngerror.c pngget.c pngmem.c pngpread.c pngread.c pngrio.c pngrtran.c pngrutil.c pngset.c pngtrans.c pngwio.c pngwrite.c pngwtran.c pngwutil.c"
echo "[image] Building afl_libpng..."
PNG_AFL_OBJS=""
for src in ${PNG_SRCS}; do
  obj="/tmp/afl_build/png_afl_${src%.c}.o"
  afl-clang-fast -O2 -DPNG_INTEL_SSE_OPT=0 -I targets/libpng/vendor -I targets/zlib/vendor \
    -c "targets/libpng/vendor/${src}" -o "${obj}"
  PNG_AFL_OBJS="${PNG_AFL_OBJS} ${obj}"
done
ZLIB_PLAIN_OBJS=""
for src in ${ZLIB_SRCS}; do
  obj="/tmp/afl_build/zlib_plain_${src%.c}.o"
  clang -O2 -I targets/zlib/vendor -c "targets/zlib/vendor/${src}" -o "${obj}"
  ZLIB_PLAIN_OBJS="${ZLIB_PLAIN_OBJS} ${obj}"
done
afl-clang-fast++ -std=c++20 -O2 -I targets/libpng -I targets/libpng/vendor -I targets/zlib/vendor \
  /tmp/afl_build/afl_driver.cpp \
  targets/libpng/harness.cpp \
  ${PNG_AFL_OBJS} \
  ${ZLIB_PLAIN_OBJS} \
  -lm -o /opt/neurofuzz_bins/afl_libpng

rm -rf /tmp/afl_build
ls -lh /opt/neurofuzz_bins
"""


def _build_image() -> modal.Image:
    img = (
        modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
        .env({"DEBIAN_FRONTEND": "noninteractive"})
        .apt_install(
            "build-essential",
            "clang",
            "llvm",
            "nasm",
            "cmake",
            "curl",
            "ca-certificates",
            "afl++",
        )
        .run_commands(
            f"curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain {RUST_TOOLCHAIN}",
            f"mkdir -p /opt && curl -fsSL https://github.com/microsoft/onnxruntime/releases/download/v{ORT_VERSION}/onnxruntime-linux-x64-{ORT_VERSION}.tgz -o /tmp/ort.tgz && tar -xzf /tmp/ort.tgz -C /opt && rm -f /tmp/ort.tgz",
        )
        .env(
            {
                "PATH": "/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                "ORT_ROOT": f"/opt/onnxruntime-linux-x64-{ORT_VERSION}",
            }
        )
        .pip_install("pyarrow==27.0.0")
    )

    if (_REPO_ROOT / "rust_core").is_dir():
        img = (
            img.add_local_dir(str(_REPO_ROOT / "asm"), remote_path="/workspace/asm", copy=True)
            .add_local_dir(
                str(_REPO_ROOT / "cpp_engine"),
                remote_path="/workspace/cpp_engine",
                copy=True,
            )
            .add_local_dir(
                str(_REPO_ROOT / "rust_core"),
                remote_path="/workspace/rust_core",
                copy=True,
                ignore=["target", "target/**"],
            )
            .add_local_dir(
                str(_REPO_ROOT / "targets"),
                remote_path="/workspace/targets",
                copy=True,
            )
            .add_local_file(
                str(_REPO_ROOT / "rust-toolchain.toml"),
                remote_path="/workspace/rust-toolchain.toml",
                copy=True,
            )
            .run_commands(
                f"echo {base64.b64encode(_BUILD_ALL_TARGETS_SCRIPT.encode()).decode()} | base64 -d > /tmp/build_bins.sh && bash /tmp/build_bins.sh && rm -f /tmp/build_bins.sh"
            )
        )

    return img


image = _build_image()
app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _copy_clean_seeds(src_dir: Path, dst_dir: Path) -> Path:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for item in sorted(src_dir.iterdir()):
        if not item.is_file() or item.name.startswith(".") or item.stat().st_size == 0:
            continue
        shutil.copy2(item, dst_dir / item.name)
        count += 1
    if count == 0:
        raise FileNotFoundError(f"No non-empty starter seeds found in {src_dir}")
    return dst_dir


def _write_parquet(rows: list[dict[str, Any]], out_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema(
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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, out_path, compression="snappy")


def _parse_neurofuzz_csv(csv_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for rec in reader:
            rows.append(
                {
                    "fuzzer_name": str(rec["fuzzer_name"]).strip(),
                    "target": str(rec["target"]).strip(),
                    "seed_id": int(rec["seed_id"]),
                    "elapsed_sec": float(rec["elapsed_sec"]),
                    "total_edges": int(rec["total_edges"]),
                    "total_execs": int(rec["total_execs"]),
                    "unique_crashes": int(rec["unique_crashes"]),
                }
            )
    if not rows:
        raise RuntimeError(f"NeuroFuzz telemetry CSV `{csv_path}` contained 0 rows")
    return rows


def _parse_afl_stats(stats_path: Path) -> dict[str, str]:
    stats: dict[str, str] = {}
    if not stats_path.is_file():
        return stats
    for line in stats_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        stats[key.strip()] = val.strip()
    return stats


def _parse_afl_telemetry(
    afl_default_dir: Path,
    target: str,
    seed_id: int,
    fallback_elapsed: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    plot_path = afl_default_dir / "plot_data"
    stats_path = afl_default_dir / "fuzzer_stats"

    if plot_path.is_file():
        lines = [
            ln.strip()
            for ln in plot_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if ln.strip()
        ]
        if lines and lines[0].startswith("#"):
            header = [col.strip() for col in lines[0].lstrip("#").split(",")]
            col_idx = {name: idx for idx, name in enumerate(header)}

            time_key = "relative_time" if "relative_time" in col_idx else "unix_time"
            edges_key = "edges_found" if "edges_found" in col_idx else "corpus_count"
            execs_key = "total_execs" if "total_execs" in col_idx else "execs_done"
            crash_key = "saved_crashes" if "saved_crashes" in col_idx else "unique_crashes"

            t0: float | None = None
            for line in lines[1:]:
                if line.startswith("#"):
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < len(header):
                    continue
                raw_t = float(parts[col_idx[time_key]])
                if time_key == "unix_time":
                    if t0 is None:
                        t0 = raw_t
                    elapsed_sec = max(0.0, raw_t - t0)
                else:
                    elapsed_sec = max(0.0, raw_t)

                rows.append(
                    {
                        "fuzzer_name": "aflpp",
                        "target": target,
                        "seed_id": int(seed_id),
                        "elapsed_sec": elapsed_sec,
                        "total_edges": int(float(parts[col_idx[edges_key]])),
                        "total_execs": int(float(parts[col_idx[execs_key]])),
                        "unique_crashes": int(float(parts[col_idx[crash_key]])),
                    }
                )

    stats = _parse_afl_stats(stats_path)
    if stats:
        final_elapsed = float(stats.get("run_time", fallback_elapsed))
        final_edges = int(float(stats.get("edges_found", stats.get("corpus_count", "0"))))
        final_execs = int(float(stats.get("execs_done", "0")))
        final_crashes = int(
            float(stats.get("saved_crashes", stats.get("unique_crashes", "0")))
        )
        if not rows or final_elapsed > rows[-1]["elapsed_sec"] or final_execs > rows[-1]["total_execs"]:
            rows.append(
                {
                    "fuzzer_name": "aflpp",
                    "target": target,
                    "seed_id": int(seed_id),
                    "elapsed_sec": final_elapsed,
                    "total_edges": final_edges,
                    "total_execs": final_execs,
                    "unique_crashes": final_crashes,
                }
            )

    if not rows:
        raise RuntimeError(
            f"AFL++ produced neither plot_data rows nor fuzzer_stats in {afl_default_dir}"
        )
    return rows


@app.function(
    image=image,
    cpu=2.0,
    memory=2048,
    timeout=7200,
    volumes={str(VOL_MOUNT): vol},
)
def run_trial(fuzzer_name: str, target: str, seed_id: int, minutes: float) -> dict[str, Any]:
    """Execute one fixed-seed trial for `neurofuzz` or `aflpp` and save Parquet telemetry."""
    if fuzzer_name not in SUPPORTED_FUZZERS:
        raise ValueError(f"Unsupported fuzzer '{fuzzer_name}'. Expected one of {SUPPORTED_FUZZERS}")
    if target not in SUPPORTED_TARGETS:
        raise ValueError(f"Unsupported target '{target}'. Expected one of {SUPPORTED_TARGETS}")
    if minutes <= 0:
        raise ValueError(f"minutes must be > 0, got {minutes}")

    vol.reload()

    trial_root = Path(f"/tmp/trial_{fuzzer_name}_{target}_s{seed_id}")
    if trial_root.exists():
        shutil.rmtree(trial_root)
    trial_root.mkdir(parents=True, exist_ok=True)

    seeds_dir = _copy_clean_seeds(
        WORKSPACE_DIR / "targets" / target / "seeds",
        trial_root / "seeds",
    )

    t0 = time.perf_counter()
    if fuzzer_name == "neurofuzz":
        vol_model = VOL_MOUNT / "models" / target / "reflex.onnx"
        if not vol_model.is_file():
            raise FileNotFoundError(
                f"Trained Brain 1 model not found at `{vol_model}`. "
                f"Run `modal run --detach modal_jobs/train_reflex.py --target {target}` first."
            )
        local_model = trial_root / "reflex.onnx"
        shutil.copy2(vol_model, local_model)

        csv_path = trial_root / "telemetry.csv"
        crashes_dir = trial_root / "crashes"
        nf_bin = BINS_DIR / f"neurofuzz_{target}"

        cmd = [
            str(nf_bin),
            "fuzz",
            "--seeds",
            str(seeds_dir),
            "--model",
            str(local_model),
            "--crashes",
            str(crashes_dir),
            "--minutes",
            str(minutes),
            "--seed",
            str(seed_id),
            "--target-name",
            target,
            "--telemetry-csv",
            str(csv_path),
        ]
        print(f"[{fuzzer_name}/{target}/seed={seed_id}] Running: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True, timeout=int(minutes * 60) + 180)
        rows = _parse_neurofuzz_csv(csv_path)
    else:
        afl_out = trial_root / "afl_out"
        afl_bin = BINS_DIR / f"afl_{target}"
        duration_sec = max(5, int(round(minutes * 60)))

        env = os.environ.copy()
        env.update(
            {
                "AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES": "1",
                "AFL_SKIP_CPUFREQ": "1",
                "AFL_NO_UI": "1",
                "AFL_NO_AFFINITY": "1",
                "AFL_MAP_SIZE": "65536",
            }
        )
        cmd = [
            "afl-fuzz",
            "-i",
            str(seeds_dir),
            "-o",
            str(afl_out),
            "-s",
            str(seed_id),
            "-V",
            str(duration_sec),
            "--",
            str(afl_bin),
        ]
        print(f"[{fuzzer_name}/{target}/seed={seed_id}] Running: {' '.join(cmd)}", flush=True)
        proc = subprocess.run(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=duration_sec + 180,
            check=False,
        )
        if proc.returncode != 0:
            tail = "\n".join(proc.stdout.splitlines()[-40:])
            raise RuntimeError(
                f"afl-fuzz exited with code {proc.returncode} for {target} seed={seed_id}:\n{tail}"
            )
        rows = _parse_afl_telemetry(
            afl_out / "default",
            target=target,
            seed_id=seed_id,
            fallback_elapsed=time.perf_counter() - t0,
        )

    wall_sec = time.perf_counter() - t0
    out_parquet = VOL_MOUNT / "benchmarks" / target / f"{fuzzer_name}_seed{seed_id}.parquet"
    _write_parquet(rows, out_parquet)
    vol.commit()

    final = rows[-1]
    summary = {
        "fuzzer_name": fuzzer_name,
        "target": target,
        "seed_id": seed_id,
        "rows": len(rows),
        "final_edges": final["total_edges"],
        "final_execs": final["total_execs"],
        "unique_crashes": final["unique_crashes"],
        "wall_sec": round(wall_sec, 2),
        "parquet_path": str(out_parquet),
    }
    print(f"[DONE] {summary}", flush=True)
    return summary


@app.local_entrypoint()
def main(
    targets: str = "cjson,zlib,libpng",
    seeds: int = 3,
    minutes: float = 30.0,
    fuzzers: str = "neurofuzz,aflpp",
) -> None:
    target_list = [t.strip().lower() for t in targets.split(",") if t.strip()]
    fuzzer_list = [f.strip().lower() for f in fuzzers.split(",") if f.strip()]

    for t in target_list:
        if t not in SUPPORTED_TARGETS:
            raise ValueError(f"Unknown target '{t}'. Supported: {SUPPORTED_TARGETS}")
    for f in fuzzer_list:
        if f not in SUPPORTED_FUZZERS:
            raise ValueError(f"Unknown fuzzer '{f}'. Supported: {SUPPORTED_FUZZERS}")
    if seeds < 1:
        raise ValueError(f"--seeds must be >= 1, got {seeds}")

    jobs: list[tuple[str, str, int, float]] = [
        (fuzzer_name, target, seed_id, minutes)
        for target in target_list
        for fuzzer_name in fuzzer_list
        for seed_id in range(seeds)
    ]

    print(
        f"Launching {len(jobs)} parallel Modal benchmark trials: "
        f"targets={target_list} fuzzers={fuzzer_list} seeds=0..{seeds - 1} minutes={minutes}",
        flush=True,
    )

    results = list(run_trial.starmap(jobs))
    print("\n=== Benchmark Trial Summary ===", flush=True)
    for res in results:
        print(
            f"{res['target']:<7} {res['fuzzer_name']:<10} seed={res['seed_id']} "
            f"rows={res['rows']:<4} edges={res['final_edges']:<6} "
            f"execs={res['final_execs']:<10} crashes={res['unique_crashes']} "
            f"wall={res['wall_sec']:.1f}s -> {res['parquet_path']}",
            flush=True,
        )
