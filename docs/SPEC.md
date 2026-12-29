# SPEC.md — NeuroFuzz v1.0 Specification

## 1. Project Goal
Build **NeuroFuzz**, an offline-first, polyglot, neural-guided coverage fuzzer for defensive software quality assurance and bug discovery in open-source C and C++ libraries (`cJSON`, `zlib`, `libpng`). NeuroFuzz combines a high-throughput low-level fuzzing engine (x86_64 Assembly, C++20, Rust) with a lightweight per-target neural surrogate model (Python/PyTorch exported to ONNX) and a Multi-Armed Bandit scheduler to outperform blind mutation loops when coverage plateaus.

## 2. Target Users
- **Security Operations Center (SOC) Analysts:** Analysts validating parser robustness and triaging crash inputs in sandboxed environments.
- **Ethical Hackers and Security Researchers:** Researchers running authorized, reproducible fuzzing campaigns against open-source C and C++ targets.
- **C/C++ Software Engineers:** Developers integrating automated coverage-guided fuzzing into local QA workflows.

## 3. Core Features (v1.0 Scope)
- **F1 — Polyglot Persistent-Mode Fuzzing Engine:**
  - `x86_64` Assembly (`NASM`) module providing AVX2 SIMD 64KB coverage-bitmap diffing and `RDTSCP` cycle-accurate execution timing.
  - C++20 (`Clang`) persistent-mode harness runner with AddressSanitizer (`-fsanitize=address,fuzzer-no-link`) and a custom SanitizerCoverage callback writing to a 64KB edge bitmap.
  - Rust (`Cargo` + `build.rs`) core orchestrator managing the seed corpus queue, Havoc mutator (bit flips, byte swaps, arithmetic), crash deduplication by stack-trace hash, and C-FFI integration.
- **F2 — Warm-Up Dataset Harvest Pipeline:**
  - CLI command (`neurofuzz warmup`) that runs the baseline engine without AI for a user-defined duration, saving only inputs that trigger new coverage edges as `(input_bytes, edge_bitmap)` pairs.
- **F3 — Brain 1 (The Reflex) Training & ONNX Export Pipeline:**
  - Python (`PyTorch`, `scikit-learn`) preprocessing script that normalizes inputs to fixed-length byte vectors, filters the 64KB bitmap to active edges only, and performs an 80/20 train/validation split.
  - Lightweight 1D-CNN + 2-layer MLP surrogate model (2M to 4M parameters) trained from scratch per target with class-weighted Binary Cross-Entropy (BCE) loss.
  - Evaluation report outputting Test Accuracy, Micro-F1, and Macro-F1.
  - Export of a single ONNX graph (`reflex.onnx`) that outputs both edge predictions and input-byte gradients (`dY/dX`), paired with an active-edge index map (`edge_map.json`).
- **F4 — Native C++ Gradient-Guided Byte Saliency:**
  - C++20 ONNX Runtime integration that loads `reflex.onnx` in memory, runs micro-batched inference, extracts the top-32 most sensitive byte offsets and their gradient signs (`+` or `-`), and returns mutation directives to Rust with zero Python runtime dependency.
- **F5 — Adaptive Bandit Scheduler (The Boss):**
  - Rust Multi-Armed Bandit (UCB1) scheduler optimizing `new_edges / CPU_cycles` to dynamically shift execution budget between fast Havoc mutations and precision Neural-Guided mutations.
- **F6 — Offline-First CLI & Update Stub:**
  - Rust CLI (`neurofuzz`) supporting `warmup`, `fuzz`, `triage`, and an offline-safe `update` command stub reserved for v2.0 versioned LoRA adapter downloads.
- **F7 — GitHub Actions CI/CD & Modal Benchmarking Suite:**
  - GitHub Actions workflow (`.github/workflows/ci.yml`, pinned to `ubuntu-24.04`) running formatting, linting, unit tests, and polyglot build verification on every push and pull request.
  - Modal Python scripts for detached GPU training of Brain 1 and parallel CPU benchmarking against stock AFL++ across multiple random seeds, with Parquet telemetry analyzed via DuckDB.

## 4. Out of Scope (Explicitly Excluded from v1.0)
- **Brain 2 (Strategist 1.5B–7B Code LLM):** Deferred to v2.0. No local or remote LLM inference is included in v1.0.
- **Federated Learning or Background Telemetry:** Permanently excluded. No user binaries, inputs, or crash dumps are ever uploaded automatically.
- **Windows Native MSVC Builds:** All builds and fuzzing runs execute in Linux (WSL2 Ubuntu locally, Ubuntu containers in CI and Modal).
- **Custom Triton GPU Kernels & Linux eBPF/Kernel Fuzzing:** Deferred to Phase 2+ optimization only if profiling proves a bottleneck.
- **Closed-Source Binary Disassembly or Exploit Generation:** NeuroFuzz v1.0 targets source-instrumented open-source C/C++ libraries and stops at crash deduplication and triage reporting.

## 5. Measurable "Done" Criteria (v1.0 Release Gate)
1. **Build & CI Integrity:** `.github/workflows/ci.yml` passes 100% green on `ubuntu-24.04` (Rust `fmt`, `clippy`, `test`; NASM + Clang C++20 build; Python `pytest`).
2. **Baseline Throughput:** Phase 1 baseline engine achieves at least **2,000 executions/second** on `cJSON` inside WSL2 Ubuntu while staying under **2GB RAM**.
3. **Surrogate Model Quality:** Brain 1 achieves **Macro-F1 >= 0.55** and **Test Accuracy >= 90%** on the 20% validation split of a 20-minute `cJSON` warm-up dataset, and exports a valid `reflex.onnx` under **20 MB**.
4. **End-to-End Neural Loop:** C++ ONNX Runtime computes top-32 byte saliency in **under 5 milliseconds per batch** on CPU, and the Rust Bandit scheduler demonstrably shifts budget to neural mutations during a simulated coverage stall.
5. **Benchmark Proof:** A reproducible multi-seed Modal benchmark comparing NeuroFuzz against stock AFL++ on at least 3 targets (`cJSON`, `zlib`, `libpng`) completes and outputs DuckDB-generated coverage-over-time tables and plots.
6. **Release Packaging:** Apache-2.0 `LICENSE`, complete `README.md` with setup instructions, and a tagged `v1.0.0` GitHub Release.

## 6. Security & Safety Requirements
- **Offline by Default:** The `neurofuzz` binary must make zero outbound network connections during `warmup`, `fuzz`, and `triage`.
- **Memory Safety at Untrusted Boundaries:** All corpus parsing, file I/O, CLI argument handling, and crash-log serialization must live in safe Rust. Unsafe FFI blocks must be isolated to a single audited module (`rust_core/src/ffi.rs`) with explicit bounds checks.
- **Sandboxed Target Execution:** Target harnesses must execute with strict memory limits and timeout guards so infinite loops or OOM bugs in the target cannot crash the host OS (critical on an 8GB RAM laptop).
- **Authorized QA Targets Only:** Documentation and default harnesses must exclusively use public open-source libraries (`cJSON`, `zlib`, `libpng`).