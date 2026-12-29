# PLAN.md — NeuroFuzz v1.0 Phased Implementation Plan

This plan breaks **NeuroFuzz v1.0** into 6 sequential phases. Every phase is scoped to respect the local hardware budget (Dell Latitude 5511, Intel i5 10th Gen, 8GB RAM, WSL2 Ubuntu) while offloading GPU training and multi-seed benchmarks to Modal.

---

## Phase 1: Project Setup, Polyglot Build Pipeline, and GitHub Actions CI/CD
**Goal:** Establish the repository structure, pin toolchains, verify that Rust (`Cargo` + `build.rs`) compiles and links both an `x86_64` Assembly (`NASM`) object and a C++20 (`Clang`) static library on Linux, and activate GitHub Actions CI/CD on `ubuntu-24.04`.

**Deliverables:**
- Repository skeleton matching `docs/ARCHITECTURE.md`, Apache-2.0 `LICENSE`, `.gitignore`, and `rust-toolchain.toml`.
- Stubbed `asm/bitmap_diff_avx2.asm`, `asm/rdtscp_timer.asm`, `cpp_engine/include/neurofuzz_ffi.h`, and `cpp_engine/src/target_runner.cpp`.
- `rust_core/Cargo.toml`, `rust_core/build.rs`, and `rust_core/src/ffi.rs` linking the Assembly and C++ artifacts.
- `py_ml/pyproject.toml`, `py_ml/requirements.txt`, and a smoke test in `py_ml/tests/`.
- `.github/workflows/ci.yml` running on `ubuntu-24.04` (Rust `fmt`, `clippy`, `test`; NASM + Clang build; Python `pytest`).

**Exit Test:**
- Local WSL2 build (`cargo test -j 2` inside `rust_core/` and `pytest` inside `py_ml/`) passes with zero warnings and under 1GB RAM.
- Pushing to GitHub triggers `.github/workflows/ci.yml` and passes 100% green on `ubuntu-24.04`.

---

## Phase 2: Baseline Polyglot Fuzzing Engine and Warm-Up Pipeline
**Goal:** Build a fast, coverage-guided persistent-mode fuzzer (without AI) and the `neurofuzz warmup` command to harvest `(input_bytes, edge_bitmap)` training datasets from open-source C/C++ QA targets.

**Deliverables:**
- Full AVX2 SIMD 64KB bitmap diffing in `asm/bitmap_diff_avx2.asm` and cycle-accurate timing in `asm/rdtscp_timer.asm`.
- SanitizerCoverage callback (`cpp_engine/src/coverage_callback.cpp`) and persistent-mode target runner with timeout/memory guards (`cpp_engine/src/target_runner.cpp`).
- Rust corpus manager (`corpus.rs`), Havoc mutator (`mutator.rs`), crash deduplicator (`triage.rs`), CLI (`main.rs`), and offline-safe `update` stub (`update.rs`).
- Instrumented `cJSON` QA harness (`targets/cjson/harness.cpp`) and starter seed (`targets/cjson/seeds/seed_01.json`).

**Exit Test:**
- `neurofuzz warmup --target cjson --minutes 20` runs locally in WSL2 at **>= 2,000 executions/second** while staying under **2GB RAM**.
- The run produces at least **1,000 unique `(input_NNNN.bin, bitmap_NNNN.bin)` pairs** with valid 65,536-byte bitmaps and zero unhandled crashes in the fuzzer itself.

---

## Phase 3: Brain 1 (The Reflex) Training, Evaluation, and ONNX Export
**Goal:** Build the Python ML pipeline to preprocess warm-up pairs, train the 2M–4M parameter 1D-CNN + 2-layer MLP surrogate model on Colab or Modal GPU, verify Macro-F1 quality, and export a combined forward + input-gradient (`dY/dX`) ONNX model.

**Deliverables:**
- `py_ml/src/preprocess.py`: normalizes inputs to `1024` bytes (`[0.0, 1.0]`), filters active edges, writes `dataset.npz` (80/20 split) and `edge_map.json`.
- `py_ml/src/model.py` and `py_ml/src/train.py`: 1D-CNN + 2-layer MLP trained with class-weighted BCE loss, reporting Test Accuracy, Micro-F1, and Macro-F1.
- `py_ml/src/export_onnx.py`: traces and exports `reflex.onnx` with both `edge_probs` and `input_grads` outputs.
- `modal_jobs/train_reflex.py`: detached Modal GPU training script backed by a persistent Modal Volume.
- Unit tests in `py_ml/tests/test_preprocess.py` and `py_ml/tests/test_model_export.py`.

**Exit Test:**
- Training on the Phase 2 `cJSON` warm-up dataset completes in **under 5 minutes** on a Modal T4/L4 GPU.
- Validation metrics meet the SPEC gate: **Macro-F1 >= 0.55** and **Test Accuracy >= 90%**.
- Exported `reflex.onnx` is **under 20 MB** and passes `onnx.checker.check_model` plus numerical gradient verification against PyTorch autograd.

---

## Phase 4: Native C++ ONNX Saliency and Rust UCB1 Bandit Scheduler
**Goal:** Close the neural-guided fuzzing loop completely in native code (zero Python runtime dependency during fuzzing) by loading `reflex.onnx` in C++ and scheduling Havoc vs. Neural mutations in Rust.

**Deliverables:**
- `cpp_engine/include/onnx_saliency.h` and `cpp_engine/src/onnx_saliency.cpp`: loads `reflex.onnx` via ONNX Runtime C++ API, runs CPU inference, and extracts top-32 byte offsets and gradient directions (`+1` or `-1`).
- Gradient-guided byte mutator added to `rust_core/src/mutator.rs`.
- UCB1 Multi-Armed Bandit scheduler (`rust_core/src/bandit.rs`) optimizing `new_edges / exec_cycles`.
- `neurofuzz fuzz` CLI subcommand wiring the Bandit, C++ ONNX saliency engine, and crash triage together.

**Exit Test:**
- C++ ONNX Runtime computes top-32 byte saliency in **under 5 milliseconds per batch** on CPU inside WSL2.
- Unit test confirms `rust_core::bandit` shifts mutation budget toward `Arm::NeuralSaliency` when `Arm::Havoc` experiences a simulated coverage stall.
- `neurofuzz fuzz` runs end-to-end on `cJSON` for 10 minutes with zero memory leaks and zero outbound network calls.

---

## Phase 5: Multi-Seed Modal Benchmarking and DuckDB Analytics
**Goal:** Prove NeuroFuzz's performance quantitatively against stock AFL++ across three open-source C/C++ QA targets (`cJSON`, `zlib`, `libpng`) using reproducible Modal CPU containers and DuckDB analytics.

**Deliverables:**
- Instrumented harnesses and starter seeds for `zlib` (`targets/zlib/`) and `libpng` (`targets/libpng/`).
- `modal_jobs/bench_afl_vs_nf.py`: runs parallel, fixed-seed CPU benchmark trials of NeuroFuzz vs. stock AFL++ and logs coverage/crash telemetry to Parquet on the Modal Volume.
- `modal_jobs/analyze_results.py`: queries Parquet logs with DuckDB to generate median edge-coverage tables, 95% confidence intervals, time-to-first-crash comparisons, and PNG plots.

**Exit Test:**
- Multi-seed Modal benchmark completes cleanly across all 3 targets (`cJSON`, `zlib`, `libpng`) within the Modal free-tier credit budget.
- DuckDB script generates reproducible summary tables and coverage-over-time plots from the Parquet logs without manual intervention.

---

## Phase 6: Final Testing, Documentation, and v1.0.0 Release
**Goal:** Verify all SPEC requirements, harden edge-case handling, write complete user documentation, and publish the `v1.0.0` GitHub Release.

**Deliverables:**
- End-to-end integration test suite covering `warmup`, `fuzz`, `triage`, and `update` CLI commands.
- Security audit checklist verification: zero outbound network calls in the core binary, audited `rust_core/src/ffi.rs` bounds checks, and strict target memory/timeout limits.
- Complete `README.md` with architecture diagram, WSL2 setup guide, usage examples, and Phase 5 benchmark results.
- GitHub Release tag `v1.0.0` with changelog and verified green CI.

**Exit Test:**
- Every measurable "Done" criterion in `docs/SPEC.md` Section 5 is verified and checked off.
- `.github/workflows/ci.yml` passes 100% green on the `v1.0.0` tag.