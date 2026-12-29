# PROGRESS.md — NeuroFuzz v1.0 Build Tracker

> **Agent Rule:** Read this file first at the start of every session. Update it as the **final step** of every session before stopping.

---

## 1. Current Status
- **Active Phase:** Phase 1 — Project Setup, Polyglot Build Pipeline, and GitHub Actions CI/CD
- **Current Task:** `P1-T1` (Not Started)
- **Last Completed Task:** None (Planning and architecture docs finalized)
- **CI/CD Status:** Not yet configured (scheduled for `P1-T4`)
- **Blockers:** None

---

## 2. Phase Overview

| Phase | Name | Status | Exit Gate |
| :--- | :--- | :--- | :--- |
| **Phase 1** | Project Setup, Polyglot Build Pipeline, and CI/CD | **Not Started** | Local `cargo test -j 2` + `pytest` pass; GitHub Actions `ubuntu-24.04` CI green |
| **Phase 2** | Baseline Polyglot Fuzzing Engine and Warm-Up Pipeline | Locked | `neurofuzz warmup` runs at >= 2,000 execs/sec on `cJSON` (< 2GB RAM), yields >= 1,000 pairs |
| **Phase 3** | Brain 1 (The Reflex) Training, Evaluation, and ONNX Export | Locked | Macro-F1 >= 0.55, Accuracy >= 90%, `reflex.onnx` < 20 MB, numerical grad check passes |
| **Phase 4** | Native C++ ONNX Saliency and Rust UCB1 Bandit Scheduler | Locked | C++ top-32 saliency < 5ms/batch on CPU; Bandit shifts to neural arm on stall; 10-min `fuzz` clean |
| **Phase 5** | Multi-Seed Modal Benchmarking and DuckDB Analytics | Locked | Multi-seed NeuroFuzz vs. AFL++ on `cJSON`, `zlib`, `libpng` completes; DuckDB plots generated |
| **Phase 6** | Final Testing, Documentation, and v1.0.0 Release | Locked | All `docs/SPEC.md` Section 5 criteria verified; `v1.0.0` tagged with green CI |

---

## 3. Next Immediate Action
- **Task ID:** `P1-T1`
- **Task File:** `docs/tasks/PHASE-1-TASKS.md`
- **Goal:** Create the repository folder skeleton, Apache-2.0 `LICENSE`, `.gitignore`, and `rust-toolchain.toml`, and verify WSL2 Ubuntu toolchain versions (`nasm`, `clang`, `cmake`, `cargo`, `python3`).

---

## 4. Session Log

| Date | Task ID | Summary | Verification Result | Commit Hash |
| :--- | :--- | :--- | :--- | :--- |
| 2026-12-30 | `SETUP` | Created `AGENTS.md`, `SPEC.md`, `ARCHITECTURE.md`, `PLAN.md`, `DECISIONS.md`, `PROGRESS.md`. | Docs reviewed and approved | — |