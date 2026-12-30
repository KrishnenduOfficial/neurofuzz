# Changelog

All notable changes to NeuroFuzz are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-31

### Added
- **F1 — Polyglot Persistent-Mode Fuzzing Engine:** Integrated x86_64 NASM AVX2 64 KB bitmap diffing (`nf_bitmap_diff_avx2`) and `RDTSCP` cycle counter (`nf_read_rdtscp`), C++20 persistent target runner with `setitimer`/`SIGALRM` timeouts and `sigsetjmp` signal recovery (`SIGSEGV`, `SIGABRT`, `SIGFPE`, `SIGILL`, `SIGBUS`), and memory-safe Rust orchestrator with a 64 MiB bounded corpus and Havoc mutator.
- **F2 — Warm-Up Dataset Harvest Pipeline:** Added `neurofuzz warmup` to run deterministic Havoc fuzzing without AI and save coverage-expanding `(input_NNNNNN.bin, bitmap_NNNNNN.bin)` pairs (exact 65,536-byte bitmaps) for Brain 1 training.
- **F3 — Brain 1 (The Reflex) Training & ONNX Export Pipeline:** Added PyTorch preprocessing (`py_ml/src/preprocess.py`), residual dilated 1D-CNN surrogate model (`py_ml/src/model.py`, `py_ml/src/train.py`), combined forward + input-gradient ONNX export (`py_ml/src/export_onnx.py`), and detached Modal T4 GPU training (`modal_jobs/train_reflex.py`).
- **F4 — Native C++ Gradient-Guided Byte Saliency:** Integrated ONNX Runtime C++ (`v1.32.0`) in `cpp_engine/src/onnx_saliency.cpp` with safe Rust FFI wrapper (`rust_core/src/ffi.rs`) and gradient-directed byte mutation (`mutate_with_saliency`) achieving sub-5 ms top-32 saliency latency on CPU.
- **F5 — Adaptive Bandit Scheduler (The Boss):** Implemented deterministic UCB1 Multi-Armed Bandit (`rust_core/src/bandit.rs`) dynamically balancing Havoc and Brain 1 neural arms based on new edges per CPU cycle (`nf_read_rdtscp`), automatically shifting to neural saliency when Havoc stalls.
- **F6 — Offline-First CLI, Crash Triage & Update Stub:** Implemented `neurofuzz warmup`, `neurofuzz fuzz` (with `--telemetry-csv`, `--target-name`, and `--bench-saliency`), `neurofuzz triage` (JSON crash summary table), and offline `neurofuzz update` stub reserved for v2.0 Brain 2 LoRA adapters.
- **F7 — GitHub Actions CI/CD, Multi-Target QA & Modal Benchmarking Suite:** Vendored `cJSON`, `zlib v1.4`, and `libpng v1.6.59` QA harnesses selectable via `NEUROFUZZ_TARGET`; added parallel multi-seed NeuroFuzz vs. stock AFL++ Modal benchmark runner (`modal_jobs/bench_afl_vs_nf.py`), DuckDB Parquet analyzer and Matplotlib coverage plotter (`modal_jobs/analyze_results.py`), end-to-end CLI integration tests (`rust_core/tests/cli_integration.rs`), and dual-job `ubuntu-24.04` GitHub Actions CI (`.github/workflows/ci.yml`).
- **Security & Documentation:** Completed `strace` offline verification, FFI/sandbox audit (`docs/SECURITY_AUDIT.md`), full `README.md`, and Apache-2.0 `LICENSE`.
