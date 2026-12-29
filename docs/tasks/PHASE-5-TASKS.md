# PHASE-5-TASKS.md — Multi-Seed Modal Benchmarking and DuckDB Analytics

**Phase Goal:** Add instrumented `zlib` and `libpng` QA targets alongside `cJSON`, enable structured telemetry logging in `neurofuzz fuzz`, run reproducible multi-seed parallel CPU benchmarks against stock AFL++ on Modal, and generate quantitative coverage and crash reports using DuckDB over Parquet.

**Phase Exit Gate:**
- Multi-seed Modal benchmark completes cleanly across all 3 targets (`cJSON`, `zlib`, `libpng`) within the Modal free-tier credit budget.
- `modal_jobs/analyze_results.py` queries the Parquet logs with DuckDB and generates reproducible summary tables (median edge coverage, 95% confidence intervals, time-to-first-crash) and PNG coverage-over-time plots without manual intervention.

---

## P5-T1: `zlib` and `libpng` QA Target Harnesses and `build.rs` Target Selection

- **ID:** `P5-T1`
- **Goal:** Add instrumented C++ harnesses and minimal starter seeds for `zlib` and `libpng`, and update `rust_core/build.rs` to select the target library via a `NEUROFUZZ_TARGET` environment variable (`cjson`, `zlib`, or `libpng`).
- **Dependencies:** `P4-T4` (Phase 4 complete and CI green)
- **Files to Create or Edit:**
  - Create: `targets/zlib/harness.cpp`
  - Create: `targets/zlib/seeds/seed_01.bin`
  - Create: `targets/libpng/harness.cpp`
  - Create: `targets/libpng/seeds/seed_01.png`
  - Edit: `rust_core/build.rs` (read `NEUROFUZZ_TARGET`, default `"cjson"`, compile and link selected target)
  - Edit: `docs/PROGRESS.md`

### Exact Steps and Commands
1. Install system development headers or verify source availability in WSL2 Ubuntu (`sudo apt-get install -y zlib1g-dev libpng-dev` for header reference; for SanitizerCoverage instrumentation, fetch pinned open-source source tarballs of `zlib` and `libpng` — mark exact release tags `VERIFY` before pinning).
2. Create `targets/zlib/harness.cpp` implementing `extern "C" int nf_target_fuzz_one(const uint8_t* data, size_t len)`:
   - Allocates a fixed `65536`-byte output buffer and calls `uncompress(...)` on `(data, len)`.
   - Returns `0` regardless of decompression error code (only crashes or ASan faults are flagged).
3. Create `targets/zlib/seeds/seed_01.bin` containing a valid zlib-compressed `"hello neurofuzz"` payload (generated with `python3 -c 'import zlib; open("targets/zlib/seeds/seed_01.bin","wb").write(zlib.compress(b"hello neurofuzz"))'`).
4. Create `targets/libpng/harness.cpp` implementing `extern "C" int nf_target_fuzz_one(const uint8_t* data, size_t len)`:
   - Uses `png_create_read_struct`, `png_create_info_struct`, and a custom in-memory `png_set_read_fn` callback to parse the PNG header and image rows from `(data, len)`, then cleans up with `png_destroy_read_struct`.
5. Create `targets/libpng/seeds/seed_01.png` containing a minimal valid 1x1 pixel PNG file.
6. Update `rust_core/build.rs`:
   - Read `std::env::var("NEUROFUZZ_TARGET").unwrap_or_else(|_| "cjson".to_string())`.
   - Emit `cargo:rerun-if-env-changed=NEUROFUZZ_TARGET`.
   - Match `"cjson"`, `"zlib"`, or `"libpng"` to compile the corresponding harness and library source files with `-fsanitize-coverage=trace-pc-guard`, panicking with a clear message on unknown target names.
7. Verify all three target builds inside WSL2 Ubuntu (using `-j 2`):
   ```bash
   cd rust_core
   NEUROFUZZ_TARGET=cjson cargo test -j 2
   NEUROFUZZ_TARGET=zlib cargo build --release -j 2
   NEUROFUZZ_TARGET=libpng cargo build --release -j 2
   ```

### Inputs, Outputs, Edge Cases, and Error Handling
- **Inputs:** `NEUROFUZZ_TARGET` environment variable (`cjson`, `zlib`, or `libpng`).
- **Outputs:** Compiled `neurofuzz` binary linked against the chosen instrumented target.
- **Edge Cases & Error Handling:**
  - `targets/libpng/harness.cpp` must install `setjmp(png_jmpbuf(png_ptr))` so malformed PNG inputs trigger a clean libpng error return instead of `abort()`.
  - `targets/zlib/harness.cpp` must cap output buffer allocation at `65536` bytes so zip-bomb inputs cannot exhaust the 8GB laptop RAM.

### Tests and Pass Criteria
- `NEUROFUZZ_TARGET=cjson cargo test -j 2` passes.
- `NEUROFUZZ_TARGET=zlib cargo build --release -j 2` and `NEUROFUZZ_TARGET=libpng cargo build --release -j 2` exit `0` with zero compiler errors.
- Running a 5-second `neurofuzz warmup` on both `zlib` and `libpng` discovers `> 0` edges without crashing the harness.

### Git Commit Message
```text
feat(targets): add instrumented zlib and libpng harnesses and build.rs target selector
```

### Ready-to-Copy Prompt
```text
Read docs/PROGRESS.md, AGENTS.md, docs/ARCHITECTURE.md (Section 2), and docs/tasks/PHASE-5-TASKS.md (only subtask P5-T1).
Execute subtask P5-T1 inside WSL2 Ubuntu:
1. Create targets/zlib/harness.cpp and targets/zlib/seeds/seed_01.bin (valid zlib stream).
2. Create targets/libpng/harness.cpp (with setjmp error handler) and targets/libpng/seeds/seed_01.png (minimal 1x1 PNG).
3. Update rust_core/build.rs to select cjson, zlib, or libpng via NEUROFUZZ_TARGET (defaulting to cjson).
Do NOT modify Modal benchmark scripts or DuckDB analytics yet.
Verify all three targets compile cleanly with cargo build --release -j 2 and NEUROFUZZ_TARGET=cjson cargo test -j 2.
Update docs/PROGRESS.md to mark P5-T1 complete and set P5-T2 as the next task, then stop.
```

---

## P5-T2: Structured Telemetry Logging in `neurofuzz fuzz`

- **ID:** `P5-T2`
- **Goal:** Add an optional `--telemetry-csv <PATH>` flag to `neurofuzz fuzz` so benchmark runs record time-series metrics (`fuzzer_name,target,seed_id,elapsed_sec,total_edges,total_execs,unique_crashes`) every 5 seconds for Parquet conversion and DuckDB analysis.
- **Dependencies:** `P5-T1`
- **Files to Create or Edit:**
  - Edit: `rust_core/src/main.rs` (add `--telemetry-csv` and `--target-name` flags to `fuzz` subcommand)
  - Edit: `docs/PROGRESS.md`

### Exact Steps and Commands
1. Update the `fuzz` subcommand in `rust_core/src/main.rs`:
   - Add optional flags: `--telemetry-csv <PATH>` and `--target-name <STRING>` (default `"cjson"`).
   - If `--telemetry-csv` is provided, create parent directories if needed, open the file, and write the CSV header:
     `fuzzer_name,target,seed_id,elapsed_sec,total_edges,total_execs,unique_crashes`
   - Every 5 seconds (on the same tick as terminal stats) and once on clean exit, append a row with `fuzzer_name = "neurofuzz"` and flush the writer.
2. Add a unit test verifying CSV header and row formatting with exact column count (`7` columns).
3. Verify inside WSL2 Ubuntu:
   ```bash
   cd rust_core
   cargo fmt --check
   cargo clippy --all-targets -- -D warnings
   cargo test -j 2
   ```

### Inputs, Outputs, Edge Cases, and Error Handling
- **Inputs:** `--telemetry-csv` file path and `--target-name` string.
- **Outputs:** Flushed CSV telemetry file matching the exact schema in `docs/ARCHITECTURE.md` Section 4.
- **Edge Cases & Error Handling:**
  - If `--telemetry-csv` is omitted, no file is created and normal terminal output continues unchanged.
  - Flush the CSV writer on every 5-second tick so an early termination still preserves all prior time-series data.

### Tests and Pass Criteria
- `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test -j 2` exit `0`.
- A 10-second `neurofuzz fuzz --telemetry-csv /tmp/nf_test.csv` run produces a valid 7-column CSV with at least 2 data rows.

### Git Commit Message
```text
feat(cli): add structured 5-second CSV telemetry logging to neurofuzz fuzz
```

### Ready-to-Copy Prompt
```text
Read docs/PROGRESS.md, AGENTS.md, docs/ARCHITECTURE.md (Section 4), and docs/tasks/PHASE-5-TASKS.md (only subtask P5-T2).
Execute subtask P5-T2 inside WSL2 Ubuntu:
1. Add --telemetry-csv and --target-name flags to the fuzz subcommand in rust_core/src/main.rs.
2. Write the 7-column header (fuzzer_name,target,seed_id,elapsed_sec,total_edges,total_execs,unique_crashes) and flush one row every 5 seconds plus on exit.
3. Add a unit test verifying CSV formatting.
Do NOT write Modal benchmark or DuckDB scripts yet.
Verify with: cd rust_core && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test -j 2.
Update docs/PROGRESS.md to mark P5-T2 complete and set P5-T3 as the next task, then stop.
```

---

## P5-T3: Parallel Multi-Seed Modal Benchmark Runner (`modal_jobs/bench_afl_vs_nf.py`)

- **ID:** `P5-T3`
- **Goal:** Create `modal_jobs/bench_afl_vs_nf.py` to run parallel, fixed-seed CPU trials comparing **NeuroFuzz** against **stock AFL++** across `cJSON`, `zlib`, and `libpng` on Modal, converting all trial logs to Parquet on the persistent Modal Volume.
- **Dependencies:** `P5-T2`
- **Files to Create or Edit:**
  - Edit: `modal_jobs/requirements.txt` (add `pyarrow`, `duckdb`, `matplotlib` — pin exact versions, `VERIFY`)
  - Create: `modal_jobs/bench_afl_vs_nf.py`
  - Edit: `docs/PROGRESS.md`

### Exact Steps and Commands
1. Update `modal_jobs/requirements.txt` to include `pyarrow`, `duckdb`, and `matplotlib` (`VERIFY` latest stable versions).
2. Create `modal_jobs/bench_afl_vs_nf.py`:
   - Define a Modal `Image` (`ubuntu:24.04` or `debian_slim`) installing `nasm`, `clang`, `cmake`, `cargo`, `afl++` (`VERIFY` apt package name on Ubuntu 24.04), `pyarrow`, and the pinned Linux x64 ONNX Runtime tarball.
   - Attach `modal.Volume.from_name("neurofuzz-vol", create_if_missing=True)` at `/vol`.
   - Define `@app.function(cpu=2, memory=2048, timeout=7200, volumes={"/vol": vol})` named `run_trial(fuzzer_name: str, target: str, seed_id: int, minutes: int)`:
     - If `fuzzer_name == "neurofuzz"`: runs `neurofuzz fuzz` with `/vol/models/<target>/reflex.onnx` and `--telemetry-csv`.
     - If `fuzzer_name == "aflpp"`: compiles the target with `afl-clang-fast`, runs `afl-fuzz` with fixed seed (`-s <seed_id>`), and parses `fuzzer_stats` / `plot_data` into the exact same 7-column schema (`fuzzer_name,target,seed_id,elapsed_sec,total_edges,total_execs,unique_crashes`).
     - Writes `/vol/benchmarks/<target>/<fuzzer_name>_seed<seed_id>.parquet` via `pyarrow` and calls `vol.commit()`.
   - Define `@app.local_entrypoint()` accepting `--targets cjson,zlib,libpng`, `--seeds 3`, and `--minutes 30` (configurable so a cheap 10-minute dry run can be tested before a longer run), fanning out all `(fuzzer, target, seed)` combinations in parallel via `run_trial.starmap(...)`.
3. Run a syntax check locally and execute a short dry run on Modal:
   ```bash
   python3 -m py_compile modal_jobs/bench_afl_vs_nf.py
   modal run --detach modal_jobs/bench_afl_vs_nf.py --targets cjson --seeds 1 --minutes 5
   ```

### Inputs, Outputs, Edge Cases, and Error Handling
- **Inputs:** Target list (`cjson,zlib,libpng`), number of random seeds, trial duration in minutes, and pre-trained `reflex.onnx` models on `/vol/models/<target>/`.
- **Outputs:** Standardized `.parquet` telemetry files in `/vol/benchmarks/<target>/`.
- **Edge Cases & Error Handling:**
  - Always set `AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES=1` and `AFL_SKIP_CPUFREQ=1` in the Modal container environment so `afl-fuzz` does not abort inside containerized Linux.
  - Ensure `zlib` and `libpng` have completed their Phase 3 `train_reflex.py` GPU runs on Modal before running full 3-target benchmarks.
  - Always use `modal run --detach` so local disconnects do not cancel running containers.

### Tests and Pass Criteria
- `python3 -m py_compile modal_jobs/bench_afl_vs_nf.py` exits `0`.
- Dry run (`--targets cjson --seeds 1 --minutes 5`) completes cleanly on Modal and writes both `neurofuzz_seed0.parquet` and `aflpp_seed0.parquet` to `/vol/benchmarks/cjson/`.

### Git Commit Message
```text
feat(modal): add parallel multi-seed NeuroFuzz vs AFL++ benchmark runner
```

### Ready-to-Copy Prompt
```text
Read docs/PROGRESS.md, AGENTS.md, docs/ARCHITECTURE.md (Section 4), and docs/tasks/PHASE-5-TASKS.md (only subtask P5-T3).
Execute subtask P5-T3:
1. Update modal_jobs/requirements.txt with pyarrow, duckdb, and matplotlib (marking unverified versions).
2. Create modal_jobs/bench_afl_vs_nf.py defining the Ubuntu 24.04 Modal image, run_trial function (supporting both neurofuzz and aflpp with AFL container env vars), Parquet export, and parallel starmap entrypoint.
3. Verify Python syntax with python3 -m py_compile modal_jobs/bench_afl_vs_nf.py.
Do NOT implement modal_jobs/analyze_results.py yet.
Update docs/PROGRESS.md to mark P5-T3 complete and set P5-T4 as the next task, then stop.
```

---

## P5-T4: DuckDB Parquet Analytics, Plots (`modal_jobs/analyze_results.py`), and Phase 5 Exit Gate

- **ID:** `P5-T4`
- **Goal:** Create `modal_jobs/analyze_results.py` to query all benchmark Parquet files with DuckDB, compute median edge coverage, 95% confidence intervals, and time-to-first-crash tables, render PNG coverage-over-time plots, and complete the full 3-target benchmark exit gate.
- **Dependencies:** `P5-T3`
- **Files to Create or Edit:**
  - Create: `modal_jobs/analyze_results.py`
  - Create: `py_ml/tests/test_analyze_results.py` (unit test with synthetic Parquet files)
  - Edit: `docs/PROGRESS.md`

### Exact Steps and Commands
1. Create `modal_jobs/analyze_results.py` with CLI flags `--parquet-dir` and `--out-dir`:
   - Uses `duckdb.connect()` to query `read_parquet('<parquet-dir>/**/*.parquet')`.
   - Computes per-`(target, fuzzer_name)` summary table:
     - `median_final_edges`, `mean_final_edges`, `ci95_edges`
     - `median_execs_per_sec`
     - `total_unique_crashes`
     - `min_time_to_first_crash_sec` (null if `0` crashes)
   - Writes `summary_table.md` (ready to embed in `README.md`) and `summary_table.csv` into `--out-dir`.
   - Generates one PNG coverage-over-time plot per target (`coverage_<target>.png`) using `matplotlib` (median line + shaded min/max or 95% CI band for `neurofuzz` vs. `aflpp`).
2. Create `py_ml/tests/test_analyze_results.py` generating synthetic Parquet files for `neurofuzz` and `aflpp` in `tmp_path`, invoking `analyze_results.py`, and asserting `summary_table.md`, `summary_table.csv`, and `coverage_cjson.png` are created and non-empty.
3. Run unit tests locally, then run the full 3-target Modal benchmark and download Parquet logs for analysis:
   ```bash
   cd py_ml && source .venv/bin/activate && pytest -v tests/test_analyze_results.py && deactivate
   modal run --detach modal_jobs/bench_afl_vs_nf.py --targets cjson,zlib,libpng --seeds 3 --minutes 30
   mkdir -p benchmarks_out
   modal volume get neurofuzz-vol /benchmarks benchmarks_out/
   python3 modal_jobs/analyze_results.py --parquet-dir benchmarks_out --out-dir benchmarks_report
   ```

### Inputs, Outputs, Edge Cases, and Error Handling
- **Inputs:** Directory tree of `.parquet` benchmark logs from `P5-T3`.
- **Outputs:** `summary_table.md`, `summary_table.csv`, and `coverage_<target>.png` plots.
- **Edge Cases & Error Handling:**
  - Use `matplotlib.use("Agg")` headless backend so plotting never requires an X11/GUI display in WSL2 or CI.
  - Handle `0` crashes gracefully (display `"N/A"` for `min_time_to_first_crash_sec` instead of raising a SQL/Python null error).
  - Raise a clear `FileNotFoundError` if `--parquet-dir` contains zero `.parquet` files.

### Tests and Pass Criteria
- `pytest -v tests/test_analyze_results.py` exits `0`.
- Full 3-target (`cjson`, `zlib`, `libpng`) multi-seed Modal benchmark completes within Modal free-tier credit limits.
- `benchmarks_report/summary_table.md` and all three `coverage_<target>.png` plots are generated cleanly.
- GitHub Actions CI passes 100% green after pushing.

### Git Commit Message
```text
feat(analytics): add DuckDB Parquet benchmark analyzer and coverage plots
```

### Ready-to-Copy Prompt
```text
Read docs/PROGRESS.md, AGENTS.md, docs/SPEC.md (Section 5), and docs/tasks/PHASE-5-TASKS.md (only subtask P5-T4).
Execute subtask P5-T4:
1. Create modal_jobs/analyze_results.py using DuckDB over Parquet and headless matplotlib (Agg) to output summary_table.md, summary_table.csv, and coverage_<target>.png plots.
2. Create py_ml/tests/test_analyze_results.py using synthetic Parquet data and verify with pytest -v tests/test_analyze_results.py.
Do NOT start Phase 6 documentation or release tasks yet.
Update docs/PROGRESS.md to mark P5-T4 and Phase 5 complete (or pending full Modal benchmark run) and set Phase 6 (P6-T1) as the next task, then stop.
```