# DECISIONS.md — NeuroFuzz v1.0 Architectural Decision Record (ADR)

This document records every locked-in technical, architectural, and workflow decision for **NeuroFuzz v1.0**, along with the rationale and trade-offs behind each choice.

---

## ADR-001: Polyglot Four-Language Core Stack (x86_64 Assembly, C++20, Rust, Python)
- **Decision:** Split the v1.0 codebase across four languages with strict, non-overlapping responsibilities: `x86_64` Assembly (`NASM`) for AVX2 bitmap diffing and `RDTSCP` timing; C++20 (`Clang`) for persistent-mode target execution and ONNX Runtime inference; Rust (`Cargo`) for the CLI, corpus manager, mutators, UCB1 Bandit scheduler, crash deduplication, and C-FFI orchestration; Python (`PyTorch`, `scikit-learn`, `Modal`) for warm-up preprocessing, Brain 1 training, ONNX export, and benchmark orchestration.
- **Why:** Each language handles the exact layer where it eliminates a real bottleneck—Assembly for deterministic SIMD hot loops, C++ for native Clang SanitizerCoverage and ONNX Runtime CPU speed, Rust for memory safety when parsing untrusted corpus inputs and crash metadata, and Python for ML training.

## ADR-002: Linux Build Environment via WSL2 Ubuntu on Windows Host
- **Decision:** All compiling (`Clang`, `NASM`, `Cargo`, `CMake`) and local fuzzing run inside **WSL2 Ubuntu Linux** (`ubuntu-24.04` parity), while Windows acts as the host OS for editors and Antigravity.
- **Why:** Clang SanitizerCoverage, ELF64 `NASM` object files, and AFL++ benchmarking are native to Linux and match GitHub Actions (`ubuntu-24.04`) and Modal Linux containers 1-to-1, avoiding Windows MSVC ABI friction.

## ADR-003: GitHub Repository and GitHub Actions CI/CD from Phase 1
- **Decision:** Set up a GitHub repository and `.github/workflows/ci.yml` pinned to `ubuntu-24.04` in Phase 1, running Rust (`cargo fmt --check`, `cargo clippy`, `cargo test`), NASM + Clang C++20 build verification, and Python (`pytest`) on every push and pull request.
- **Why:** Catching FFI, linking, and formatting regressions immediately on every small subtask keeps the polyglot build healthy and prevents integration debt.

## ADR-004: 8GB RAM Local Hardware Budget and Cloud Compute Split
- **Decision:** Keep local WSL2 builds capped (`-j 2`) and local fuzzing runs under 2GB RAM on the Dell Latitude 5511 (Intel i5 10th Gen, 8GB RAM). Offload PyTorch GPU training and multi-seed AFL++ CPU benchmarks to **Modal ($30/month free tier)** with a persistent Modal Volume, and use **Google Colab (free tier)** for quick ML prototyping and plotting.
- **Why:** Running parallel release builds, multi-core fuzzing, or GPU training locally would exhaust 8GB RAM and stall the laptop. Splitting compute preserves Modal credits for short 2–3 minute GPU runs and cheap parallel CPU containers.

## ADR-005: Brain 1 (The Reflex) Architecture — 2M to 4M Parameter 1D-CNN + 2-Layer MLP
- **Decision:** Use a lightweight 1D-CNN front-end feeding into a 2-layer MLP (2M to 4M parameters, under 20 MB exported ONNX) trained from scratch per target binary with class-weighted Binary Cross-Entropy (BCE) loss. Do **not** put a 500M+ parameter model in the fuzzing hot loop.
- **Why:** Fuzzing throughput is critical. A 3M-parameter model runs in under 5 milliseconds per batch on CPU and retrains in 2–3 minutes on a Modal GPU. A 500M+ model would be orders of magnitude slower, severely overfit on 2,000–15,000 warm-up samples, and has no universal transferability across unrelated binary branch maps. A 1D-CNN front-end captures multi-byte structures (headers, 32-bit integers) better than a pure MLP.

## ADR-006: Self-Generated Warm-Up Dataset Instead of External Pre-Made Datasets
- **Decision:** Generate Brain 1's training dataset automatically via `neurofuzz warmup` (15–30 minutes of baseline fuzzing saving unique `(input_bytes, edge_bitmap)` pairs), filtered to active edges only and split 80/20 for training and validation.
- **Why:** Every compiled binary has a unique internal branch layout. The instrumented target binary acts as an automated ground-truth oracle, producing exact edge labels without manual labeling.

## ADR-007: Combined Forward + Input-Gradient (`dY/dX`) ONNX Graph for C++ Saliency
- **Decision:** Export a single PyTorch-traced `reflex.onnx` graph that outputs both `edge_probs` and input-byte gradients (`input_grads`), allowing C++ ONNX Runtime to extract the top-32 byte offsets and mutation directions (`+1` or `-1`) natively.
- **Why:** Eliminates any Python runtime dependency or IPC pipe overhead inside the fuzzing hot loop, keeping mutation throughput high.

## ADR-008: Target Instrumentation via Clang SanitizerCoverage
- **Decision:** Compile open-source QA targets (`cJSON`, `zlib`, `libpng`) with Clang `-fsanitize=address,fuzzer-no-link` and a custom C++ SanitizerCoverage callback (`cpp_engine/src/coverage_callback.cpp`) writing to our 32-byte-aligned 64KB bitmap.
- **Why:** Provides exact control over the 64KB bitmap layout required by our AVX2 Assembly diff kernel and avoids coupling NeuroFuzz's build to `afl-clang-fast` (AFL++ is only installed inside the Phase 5 Modal benchmark container).

## ADR-009: Defer Brain 2 (Strategist 1.5B–7B Code LLM) to v2.0
- **Decision:** Ship v1.0 strictly with **Brain 1 (The Reflex)** and **The Boss (Rust UCB1 Bandit Scheduler)**, plus an offline-safe `neurofuzz update` CLI stub. Defer Brain 2 (1.5B–7B Code LLM for stuck-branch seed generation) to v2.0.
- **Why:** Keeps v1.0 tightly scoped, testable on 8GB RAM, and cleanly benchmarkable against stock AFL++ before adding LLM complexity.

## ADR-010: Offline-First Security Model and Versioned Adapter Updates (No Federated Learning)
- **Decision:** Keep NeuroFuzz 100% offline by default with zero background telemetry or auto-uploads. Brain 1 updates locally per target on disk. Future v2.0 Brain 2 updates will use manual, versioned LoRA adapter downloads (`neurofuzz update`) hosted on GitHub Releases or Hugging Face—never federated learning.
- **Why:** SOC analysts and ethical hackers test sensitive or proprietary targets; any automatic upload is a security risk. Federated learning adds high complexity and model-poisoning risk with no v1.0 benefit.

## ADR-011: License and Package Naming
- **Decision:** Use the **Apache-2.0** license and **`neurofuzz`** as the final repository, Rust crate, and CLI binary name.
- **Why:** Apache-2.0 provides clear patent protection for security and ML tooling, and `neurofuzz` is consistent across all modules and commands.

## ADR-012: Phase 2+ Specialist Tools Deferred Until Needed
- **Decision:** Use **DuckDB** (SQL over Parquet) in Phase 5 for benchmark analytics. Defer **Triton** custom GPU kernels and **eBPF / custom LLVM IR passes** to post-v1.0 unless profiling proves a concrete bottleneck.
- **Why:** Prevents premature optimization and build-system bloat during v1.0 delivery.