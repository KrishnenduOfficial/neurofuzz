# AGENTS.md — NeuroFuzz AI Agent Rules

This repository is built iteratively using Gemini and Google Antigravity on a Windows host (Dell Latitude 5511, Intel i5 10th Gen, 8GB RAM) with WSL2 Ubuntu Linux for native builds, GitHub Actions for CI/CD, and Modal for detached GPU training and parallel CPU benchmarks.

## 1. Mandatory Reading Order (Start of Every Session)
Before writing or editing any code, read these files in order:
1. `docs/PROGRESS.md` — Check the current phase, active task ID, and any blockers.
2. `docs/tasks/PHASE-N-TASKS.md` — Read only the active task and subtask specification.
3. `docs/ARCHITECTURE.md` — Read when touching module boundaries, FFI structs, file formats, or dependencies.
4. `docs/SPEC.md` — Read when verifying acceptance criteria, scope boundaries, or security rules.
5. `docs/DECISIONS.md` — Read before proposing any architectural or tooling change.

## 2. Environment & Hardware Rules
- **Build & Run in WSL2 Ubuntu:** All `cargo`, `clang`, `nasm`, `cmake`, and `pytest` commands must target Linux (WSL2 Ubuntu), not Windows MSVC.
- **8GB RAM Budget:** Keep local builds and fuzzing runs under 2GB RAM. Never launch multi-core parallel release builds (`cargo build --release -j 8`) or local 7B LLM inference on the laptop. Use `-j 2` for local builds.
- **Heavy Compute on Modal:** Run PyTorch GPU training and multi-seed AFL++ benchmarks on Modal, never locally on the laptop.

## 3. Code & Scope Discipline
- **One Subtask Per Session:** Complete only the assigned subtask in `docs/tasks/PHASE-N-TASKS.md`. Do not refactor unrelated modules or start the next subtask.
- **Strict Language Boundaries:**
  - `asm/` (x86_64 NASM): Hot-loop AVX2 bitmap diffing and `RDTSCP` timing only.
  - `cpp_engine/` (C++20, Clang): Persistent-mode target runner, SanitizerCoverage callback, and ONNX Runtime C++ inference only.
  - `rust_core/` (Rust): Corpus queue, Bandit scheduler, crash deduplication, CLI, and C-FFI bridge only.
  - `py_ml/` (Python): Warm-up preprocessing, Brain 1 PyTorch training, validation metrics, and ONNX export only.
- **No Unverified Dependencies:** Do not invent crate names, C++ headers, or package versions. Any unverified version must be marked `VERIFY` and checked before committing.
- **Offline-First Security Rule:** Never add background telemetry, auto-uploads, or outbound network calls to the core fuzzer binary.

## 4. Git, CI/CD, and Verification Rules
- **CI Must Stay Green:** Every commit must pass the GitHub Actions CI workflow (`.github/workflows/ci.yml`, pinned to `ubuntu-24.04`) covering Rust (`cargo fmt --check`, `cargo clippy`, `cargo test`), C++/NASM build checks, and Python (`pytest`).
- **Verify Locally Before Stopping:** Run the exact verification commands listed in the subtask before finishing.
- **Commit Format:** Use the exact Git commit message specified in the subtask.
- **Update Progress Last:** Before ending any session, update `docs/PROGRESS.md` with the completed subtask ID, test results, and the next subtask ID, then stop.