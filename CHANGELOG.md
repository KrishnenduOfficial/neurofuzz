# Changelog

All notable changes to NeuroFuzz are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.1.0] - 2027-01-02

### Added
- **Asynchronous Brain 2 Strategist Worker:** Moved local Brain 2 Strategist execution off the native fuzzing hot loop (`rust_core/src/strategist.rs`, `rust_core/src/main.rs`) to eliminate the `-59%` throughput stall observed in `v2.0.1` synchronous CPU calls.
- **Windowed Coverage-Plateau Triggering:** Replaced strict zero-edge stall resets with `PlateauTracker` and `--plateau-edges <N>` (default `5`) over `--stall-sec` windows so Brain 2 triggers on low-growth plateaus on large targets.
- **Persistent `llama-server` Backend & Universal Brain 2 (`v2.1.0`):** Added `--server-url` persistent HTTP inference, `-ngl` GPU offload, `max_tokens=512` default, and GBNF speed fix in `py_ml/src/strategist_infer.py`, alongside an 8-family universal QLoRA training pipeline (`modal_jobs/train_universal_brain2.py`) and 3-way GPU zero-shot shootout (`modal_jobs/eval_universal_brain2_shootout.py`).
- **HexHive Magma v1.3 Evaluation Suite:** Added `modal_jobs/eval_magma_v1_3.py` integrating canary-patched `libpng` and `libxml2` via `NEUROFUZZ_TARGET=external` + `NEUROFUZZ_HARNESS_API=libfuzzer` with `MAP_SHARED` per-CVE reach/trigger counters (`%MAGMA_BUG%` patch substitution), T4 CUDA JIT warm-up, and both rich-corpus and cold-start benchmark modes.

### Fixed
- Substituted `%MAGMA_BUG%` placeholders per patch stem before applying HexHive Magma bug patches.
- Added startup CUDA PTX JIT warm-up in `llama-server` runners and pinned server threads (`-t 4 -tb 4`) on 4-vCPU containers.
- Updated `transformers` v5 `TrainingArguments` compatibility (`warmup_steps`) and Brain 1 `PYTHONPATH` / 64 MB ONNX export ceiling for 12.5k-edge targets (`libxml2`).

## [2.0.1] - 2027-01-01

### Added
- Verified Brain 2 `cjson` QLoRA adapter bundle (`47 MB`, 6 files) and aligned `Q4_K_M` GGUF inference (`934.69 MiB`) with offline schema verification.
- Added combined Modal 4-arm evaluation (`modal_jobs/eval_brain2_combined.py`) and documented empirical results in `docs/CVE_BENCHMARKS.md` (`+90%` novel tokens vs. `cjson.dict`, `3/3` `CVE-2019-1010239` triggers across all arms).

## [2.0.0] - 2026-12-31

### Added
- **Milestone 2A (Throughput & Saliency):** Upgraded `asm/bitmap_diff_avx2.asm` to AFL-style 8-bit hit-count buckets, constrained ONNX saliency to in-bounds bytes (`0..min(len, 1024)`), added per-seed saliency caching (`99.5%–99.7%` hit rate), energy-weighted corpus scheduling, and cost-aware UCB1 (`2.69x` `cJSON` throughput recovery).
- **Milestone 2B (Forkserver & Sanitizers):** Added persistent Linux forkserver (`--mode forkserver|inproc|auto`), static ASan/UBSan builds (`NEUROFUZZ_SANITIZER`), normalized crash deduplication, `LLVMFuzzerTestOneInput` shim (`NEUROFUZZ_HARNESS_API=libfuzzer`), and `NEUROFUZZ_TARGET=external`.
- **Milestone 2C (Mutator, Repro & Minimize):** Added 13-op Havoc mutator, AFL/libFuzzer `--dict` token dictionaries, `neurofuzz repro`, `neurofuzz minimize` (`ddmin`), and a multi-stage `Dockerfile`.
- **Milestone 2D (Brain 2 & CVE Suite):** Added Brain 2 Strategist QLoRA pipeline (`py_ml/src/strategist_dataset.py`, `train_strategist.py`, `strategist_infer.py`), `neurofuzz update --verify-manifest` / `--list-adapters`, 40-CVE ground-truth manifest, and `CVE-2019-1010239` 3-arm benchmark report (`docs/CVE_BENCHMARKS.md`).

### Fixed
- Propagated POSIX crash signals across FFI into crash triage JSON records and added a 2.5 s sanitizer symbolization grace window in forkserver mode.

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
