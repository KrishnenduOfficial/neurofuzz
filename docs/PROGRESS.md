# PROGRESS.md — NeuroFuzz v1.0 Build Tracker

> **Agent Rule:** Read this file first at the start of every session. Update it as the **final step** of every session before stopping.

---

## 1. Current Status
- **Active Phase:** Complete — `v1.0.0` Released
- **Current Task:** None (`v1.0.0` Complete)
- **Last Completed Task:** `P6-T3` (Final release gate verification, `v1.0.0` annotated tag, and GitHub Release)
- **CI/CD Status:** 100% Green on `main` and `v1.0.0` (`ubuntu-24.04`)
- **Blockers:** None

---

## 2. Phase Overview

| Phase | Name | Status | Exit Gate |
| :--- | :--- | :--- | :--- |
| **Phase 1** | Project Setup, Polyglot Build Pipeline, and CI/CD | **Complete** (`P1-T1`–`P1-T4`) | Local `cargo test -j 2` + `pytest` pass; GitHub Actions `ubuntu-24.04` CI green |
| **Phase 2** | Baseline Polyglot Fuzzing Engine and Warm-Up Pipeline | **Complete** (`P2-T1`–`P2-T4`) | `neurofuzz warmup` runs at >= 2,000 execs/sec on `cJSON` (< 2GB RAM), yields >= 1,000 pairs |
| **Phase 3** | Brain 1 (The Reflex) Training, Evaluation, and ONNX Export | **Complete** (`P3-T1`–`P3-T4`) | Macro-F1 >= 0.55, Accuracy >= 90%, `reflex.onnx` < 20 MB, numerical grad check passes |
| **Phase 4** | Native C++ ONNX Saliency and Rust UCB1 Bandit Scheduler | **Complete** (`P4-T1`–`P4-T4`) | C++ top-32 saliency < 5ms/batch on CPU; Bandit shifts to neural arm on stall; 10-min `fuzz` clean |
| **Phase 5** | Multi-Seed Modal Benchmarking and DuckDB Analytics | **Complete** (`P5-T1`–`P5-T4`) | Multi-seed NeuroFuzz vs. AFL++ on `cJSON`, `zlib`, `libpng` completes; DuckDB plots generated |
| **Phase 6** | Final Testing, Documentation, and v1.0.0 Release | **Complete** (`P6-T1`–`P6-T3`) | All `docs/SPEC.md` Section 5 criteria verified; `v1.0.0` tagged with green CI |

---

## 3. Next Immediate Action
- **Status:** `v2.0.0`, `v2.0.1`, and `v2.1.0` core engineering (async Brain 2 Strategist, universal 8-family `Q4_K_M` GGUF, windowed `PlateauTracker`, and HexHive Magma v1.3 canary runner) complete on `feat/v2.1.0-async-strategist`.
- **Completed:** Cold-start Magma v1.3 plateau wave (`libpng`: **4.60x** mean edges / **5x** CVE reach via async Universal Brain 2; `libxml2`: continuous growth above plateau threshold) and all 7 CodeRabbit review fixes (merged in PR #21).
- **Release Gate:** Merge final `v2.1.0` docs PR with green CI, tag `v2.1.0` on `main`, and stream the checksummed `940.4 MiB` universal GGUF + `LICENSE` + `NOTICE` directly from `neurofuzz-vol` to GitHub Releases.

---

## 4. Verified Local WSL2 Toolchains (`P1-T1`)
- `nasm`: `NASM version 3.01`
- `clang++`: `Ubuntu clang version 21.1.8 (6ubuntu1)`
- `cmake`: `cmake version 4.2.3`
- `rustc`: `rustc 1.101.0 (4fe83d837 2026-12-22)` (`rustfmt`, `clippy` installed; pinned in `rust-toolchain.toml`)
- `cargo`: `cargo 1.101.0 (6b5fa4792 2026-12-16)`
- `python3`: `Python 3.14.4`

---

## 5. Session Log

| Date | Task ID | Summary | Verification Result | Commit Hash |
| :--- | :--- | :--- | :--- | :--- |
| 2026-12-30 | `SETUP` | Created `AGENTS.md`, `SPEC.md`, `ARCHITECTURE.md`, `PLAN.md`, `DECISIONS.md`, `PROGRESS.md`. | Docs reviewed and approved | — |
| 2026-12-30 | `P1-T1` | Created repo directory skeleton (`.gitkeep`), Apache-2.0 `LICENSE`, `.gitignore`, and pinned `rust-toolchain.toml` (`1.101.0`). | `nasm`, `clang++`, `cmake`, `rustc`, `cargo`, `python3` all exited `0`; `git status` clean | 4e3334b |
| 2026-12-30 | `P1-T2` | Added NASM stubs (`rdtscp_timer.asm`, `bitmap_diff_avx2.asm`), C++20 FFI header/runner, `rust_core/build.rs`, and Rust FFI smoke tests. | `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test -j 2` exited `0` (5/5 tests passed) | 248b96a |
| 2026-12-30 | `P1-T3` | Configured `py_ml/` (`pyproject.toml`, `requirements.txt`, `src/__init__.py`, `tests/test_smoke.py`) with pinned dependencies (`numpy==2.6.0, scikit-learn==1.10.0, pytest==9.2.0`). | `pytest -v` exited `0` (3/3 passed); `py_ml/.venv/` ignored by git | 84bf0bd |
| 2026-12-30 | `P1-T4` | Added `.github/workflows/ci.yml` pinned to `ubuntu-24.04` (`rust-native-ci` + `python-ml-ci`) and completed Phase 1 Exit Gate. | Local `cargo test -j 2` & `pytest -v` passed; GitHub Actions `ubuntu-24.04` 100% green | 0100f03 |
| 2026-12-30 | `P2-T1` | Implemented 65,536-byte AVX2 SIMD bitmap diff kernel (`asm/bitmap_diff_avx2.asm`) and safe `[u8; 65536]` Rust wrapper with 4 unit tests (`rust_core/src/ffi.rs`). | `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test -j 2` exited `0` (9/9 tests passed) | fb5ee19 |
| 2026-12-30 | `P2-T2` | Added SanitizerCoverage 64KB callback (`coverage_callback.cpp`), signal-safe persistent runner (`target_runner.cpp`), vendored `cJSON` `v1.7.19` harness + seed, and updated `build.rs` + FFI coverage tests. | `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test -j 2` exited `0` (10/10 tests passed) | 38af1a9 |
| 2026-12-30 | `P2-T3` | Added pinned crates (`rand 0.10.5`, `serde 1.0.230`, `serde_json 1.0.157`, `sha2 0.11.3`) and implemented `corpus.rs`, `mutator.rs`, and `triage.rs` with unit tests. | `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test -j 2` exited `0` (16/16 tests passed) | e9da93b |
| 2026-12-30 | `P2-T4` | Added `clap` CLI (`warmup`, `triage`, offline-safe `update` stub), `ctrlc` signal handling, and safe `ffi::copy_current_bitmap`; completed Phase 2 Exit Gate on `cJSON` (20-min run). | `cargo fmt/clippy/test` (20/20) + release build passed; `>161k execs/sec`, `max_rss_kb=3656` (~3.6 MB), `15,000` valid 65,536-byte pairs (`998 MB`) | 1cd83d0 |
| 2026-12-30 | `P3-T1` | Implemented two-pass streaming warm-up dataset preprocessor (`py_ml/src/preprocess.py`) and unit tests (`py_ml/tests/test_preprocess.py`) outputting `dataset.npz` and `edge_map.json`. | `pytest -v tests/test_preprocess.py` (4/4 passed) and `pytest -v` (7/7 passed) exited `0` | b566e96 |
| 2026-12-30 | `P3-T2` | Pinned CPU-safe `torch==2.16.0+cpu`, `onnx==1.24.0`, and `onnxruntime==1.32.0`; implemented `ReflexSurrogate` (`py_ml/src/model.py`), class-weighted BCE trainer (`py_ml/src/train.py`), and CPU unit tests (`py_ml/tests/test_model_train.py`). | `pytest -v tests/test_model_train.py` (3/3 passed in 15.07s) and `pytest -v` (10/10 passed in 27.59s) exited `0` | 32c953e |
| 2026-12-30 | `P3-T3` | Implemented combined forward + analytical `dY/dX` ONNX opset-17 exporter (`py_ml/src/export_onnx.py`) and ONNX Runtime / PyTorch autograd parity tests (`py_ml/tests/test_model_export.py`). | `pytest -v tests/test_model_export.py` (2/2 passed in 7.81s, `atol=1e-4` parity) and `pytest -v` (12/12 passed in 12.63s) exited `0` | 97e6fa8 |
| 2026-12-30 | `P3-T4` | Added detached Modal T4 GPU training job (`modal_jobs/train_reflex.py`, `modal_jobs/requirements.txt`) with local-SSD staging, upgraded `ReflexSurrogate` to 3-conv + coarse/mean/max pooling with exact analytical ONNX backward pass, and passed Phase 3 Exit Gate on `cJSON`. | `pytest -v` (12/12 passed); Modal T4: `Macro-F1=0.5531`, `Accuracy=93.42%`, `Micro-F1=0.8655`, `train=169.67s`, `reflex.onnx=8.23 MB` (`phase3_gate_passed=true`) | e4e746b |
| 2026-12-30 | `P4-T1` | Integrated pinned ONNX Runtime C++ `v1.32.0` (`cpp_engine/include/onnx_saliency.h`, `cpp_engine/src/onnx_saliency.cpp`), linked `libonnxruntime.so` via `ORT_ROOT` in `rust_core/build.rs` and GitHub Actions CI, and added FFI guard/smoke tests. | `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test -j 2` (22/22 passed; local `reflex.onnx` cold-ish single-call `11.271 ms`) | 542318d |
| 2026-12-30 | `P4-T2` | Added public `NfSaliencyDirective` and safe RAII `OnnxSaliencyHandle` (`load`, `top32_saliency`, `Drop`) in `rust_core/src/ffi.rs`, plus `HavocMutator::mutate_with_saliency` and 3 unit tests in `rust_core/src/mutator.rs`. | `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test -j 2` (26/26 passed in 0.69s) | 68b0e01 |
| 2026-12-30 | `P4-T3` | Implemented `Ucb1Bandit` (`Arm::Havoc` vs. `Arm::NeuralSaliency`) optimizing `new_edges` per million `exec_cycles` in `rust_core/src/bandit.rs`, declared `mod bandit;` in `rust_core/src/main.rs`, and added 3 unit tests. | `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test -j 2` (29/29 passed; stall test shifted >75% pulls to `NeuralSaliency`) | a425bda |
| 2026-12-30 | `P4-T4` | Implemented `neurofuzz fuzz` CLI subcommand (with `--bench-saliency` and 10k-entry corpus cap) wiring `Ucb1Bandit`, `OnnxSaliencyHandle`, `HavocMutator`, and `CrashTriager`, and passed the Phase 4 Exit Gate on `cJSON`. | `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test -j 2` (30/30 passed); bench `avg_saliency_ms=3.477 ms` (`p50=3.409 ms`, `p95=4.272 ms`); 10-min `cJSON`: `13,445,089` execs, `90` seeds, Peak RSS `55.9 MB` (`57,220 KB`), `0` sockets, exit `0` | b0b5aed |
| 2026-12-30 | `P5-T1` | Vendored `zlib v1.4` and `libpng v1.6.59` core C sources, added instrumented harnesses (`targets/zlib/harness.cpp`, `targets/libpng/harness.cpp`) and starter seeds (`seed_01.bin`, `seed_01.png`), and added `NEUROFUZZ_TARGET` (`cjson`|`zlib`|`libpng`) selection to `rust_core/build.rs`. | `cjson`: 30/30 tests (`0.55s`); `zlib` release build + 5s warmup: `92,026 execs/s`, `274` edges, `0` crashes; `libpng` release build + 5s warmup: `110,414 execs/s`, `350` edges, `0` crashes | 3f9984d |
| 2026-12-30 | `P5-T2` | Added `--telemetry-csv` and `--target-name` flags plus `TelemetryCsvWriter` to `neurofuzz fuzz` in `rust_core/src/main.rs` (flushing 7-column schema every 5s and on exit) and added CSV formatting unit tests. | `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `NEUROFUZZ_TARGET=cjson cargo test -j 2` (31/31 passed in 0.46s); 10.8s release smoke wrote 7-column header + 3 flushed rows (`153` edges, `430,305` execs) | 032aad5 |
| 2026-12-30 | `P5-T3` | Pinned `pyarrow==27.0.0`, `duckdb==2.0.1`, `matplotlib==3.11.2` in `modal_jobs/requirements.txt` and implemented `modal_jobs/bench_afl_vs_nf.py` pre-compiling all 3 targets for NeuroFuzz and AFL++ persistent mode (`__AFL_LOOP(10000)`) with parallel `.starmap()` Parquet export. | `python3 -m py_compile modal_jobs/bench_afl_vs_nf.py`; 5-min `cjson` Modal dry run (`ap-DJawqqYNtRR7BU6Dg8iPpI`): `neurofuzz_seed0.parquet` (`60` rows, `267` edges, `8,409,921` execs) & `aflpp_seed0.parquet` (`49` rows, `163` edges, `3,775,010` execs) | 7f3bf07 |
| 2026-12-31 | `P5-T4` | Implemented DuckDB Parquet analyzer and headless Matplotlib coverage plotter (`modal_jobs/analyze_results.py`), added unit tests (`py_ml/tests/test_analyze_results.py`), wired `modal_jobs/requirements.txt` into `python-ml-ci`, trained `zlib`/`libpng` Brain 1 models, and completed the 18-trial 30-min Modal benchmark exit gate (`ap-uXxcJxB0FKFyvb7SByYKVu`). | `pytest -v` (15/15 passed); Modal 3-seed 30-min medians — `cjson`: NF `267.0` (`26.5k/s`) vs AFL++ `165.0` (`13.2k/s`), `zlib`: NF `304.0` (`26.7k/s`) vs AFL++ `323.0` (`11.8k/s`), `libpng`: NF `355.0` (`26.2k/s`) vs AFL++ `379.0` (`11.8k/s`); generated `summary_table.md/csv` and all 3 `coverage_<target>.png` plots | af43d16 |
| 2026-12-31 | `P6-T1` | Added 4 end-to-end CLI integration tests (`update`, `warmup`, `triage`, missing-model `fuzz`) in `rust_core/tests/cli_integration.rs` and documented the v1.0 offline `strace`, `ffi.rs` unsafe-isolation, C++ exception-trap, and target timeout/memory audit in `docs/SECURITY_AUDIT.md`. | `cargo fmt --check`, `NEUROFUZZ_TARGET=cjson cargo clippy --all-targets -- -D warnings`, `NEUROFUZZ_TARGET=cjson cargo test -j 2` (31/31 unit + 4/4 integration passed); `strace -e trace=network` confirmed 0 network syscalls across `update`, `warmup`, and `fuzz` | 42f4255 |
| 2026-12-31 | `P6-T2` | Added full `README.md` (polyglot architecture diagram, WSL2 Ubuntu setup, `cJSON` quickstart, CLI flag reference, Phase 5 DuckDB benchmark table, testing, security guarantee, Apache-2.0 license) and Keep a Changelog `CHANGELOG.md` for `v1.0.0` (`F1`–`F7`). | Automated link audit passed (0 broken relative links); automated CLI parity check passed (all 12 documented flags matched `./rust_core/target/release/neurofuzz --help`) | f218807 |
| 2026-12-31 | `P6-T3` | Verified all 6 `docs/SPEC.md` Section 5 release criteria, ran final full Rust + Python test suites, finalized `docs/PROGRESS.md`, tagged `v1.0.0`, and published the GitHub Release. | `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test -j 2` (31/31 unit + 4/4 CLI integration passed); `pytest -v` (15/15 passed); GitHub Actions `ubuntu-24.04` CI 100% green | `v1.0.0` |
| 2026-12-31 | `v2.0.0` | Completed Milestones 2A–2D (AVX2 hit-buckets, per-seed saliency cache, cost-aware UCB1, persistent forkserver + ASan/UBSan, `libfuzzer` shim, 13-op mutator, `repro`/`minimize`, Brain 2 QLoRA pipeline, `CVE-2019-1010239` 3-arm proof). | `cargo fmt/clippy/test` & `pytest` passed; `v2.0.0` tagged | `0a17dd0` |
| 2027-01-01 | `v2.0.1` | Verified `cjson` Brain 2 adapter (`47 MB`) and `Q4_K_M` GGUF (`934.69 MiB`); ran Modal 4-arm evaluation documenting `+90%` novel tokens and `-59%` synchronous CPU stall. | `neurofuzz update --verify-manifest` & 4-arm eval passed; `v2.0.1` tagged | `6a42644` |
| 2027-01-02 | `v2.1.0-CORE` | Implemented async Brain 2 worker, persistent `llama-server` HTTP backend, universal 8-family `Q4_K_M` GGUF, windowed `PlateauTracker` (`--plateau-edges`), and HexHive Magma v1.3 `MAP_SHARED` canary runner (`libpng` + `libxml2`: `24/24` runs, 5 CVEs triggered). | `cargo fmt/clippy/test` & `pytest` passed; cold-start plateau wave launched on Modal T4 | `519f9b7` |
| 2027-01-02 | `v2.1.0-DOCS` | Updated `README.md`, `CHANGELOG.md`, `docs/PROGRESS.md`, and `docs/RELEASE_NOTES_v2.1.0.md` with verified `v2.1.0` GGUF SHA-256 pending cold-start Magma results. | Relative link check + `pytest` (21/21) verified | — |
