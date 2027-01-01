# NeuroFuzz v1.0.0 Audit & v2.0.0 Production Roadmap

- **Audited Baseline:** `bf21761` (`main`, post-`v1.0.0` `crash_signal` FFI fix)
- **Host Environment:** WSL2 Ubuntu 24.04 x86_64, Clang 21.1.8, NASM 3.01, Rust 1.101.0, ONNX Runtime 1.32.0
- **Scope:** Live edge-case, sanitizer, and statistical ablation audit across `asm/`, `cpp_engine/`, `rust_core/`, and `py_ml/`.

---

## 1. Verified Baseline Strengths

| Audit Stage | Check | Outcome | Evidence |
| :--- | :--- | :---: | :--- |
| **Live CVE Proof** | Upstream `cJSON v1.7.8` (`CVE-2019-1010239`) | **PASS** | Mutated clean object-only seed into 24-byte `SIGSEGV` (`signal=11`) PoC in `< 5s`. |
| **Stage 1** | CLI error boundaries & seeded determinism | **PASS** | 6/6 hostile CLI checks + 10/10 deterministic seed runs. |
| **Stage 2 `[1/4]`** | All 5 fatal POSIX signals (`4, 6, 7, 8, 11`) | **PASS** | Caught and triaged `SIGILL`, `SIGABRT`, `SIGBUS`, `SIGFPE`, `SIGSEGV` at `133.1k execs/s`. |
| **Stage 2 `[2/4]`** | Infinite-loop timeout (`SIGALRM=14`) | **PASS** | Cleanly broke hangs via `setitimer` (`unique_crashes=0`, `160.4 execs/s`). |
| **Stage 2 `[3/4]`** | 4-byte coverage gate (`M0000` -> `M7xQ!`) | **PARTIAL** | Pure Havoc cracked in `< 5s` (`111.3k execs/s`, `SIGNAL 11`); `fuzz` stalled (ONNX ate `13.32s / 15.0s`). |
| **Stage 2 `[4/4]`** | `siglongjmp` crash-storm peak RSS | **PASS** | Sustained `130.7k execs/s` with `11.75 MB` peak RSS (no runner leak). |
| **Stage 3A** | Silent 1-byte heap-OOB + AddressSanitizer | **FAIL (Arch)** | Invisible without ASan (`0` crashes at `135.2k execs/s`); under ASan caught `WRITE of size 1` then aborted (`nested bug in the same thread`). |
| **Static Audit** | FFI `unsafe` & panic hygiene (`9,780` LOC) | **PASS** | All `10` `unsafe` items isolated in `rust_core/src/ffi.rs`; `0` `.unwrap()` and `3` guarded `.expect()` in non-test Rust; `0` network syscalls (`strace`). |

---

## 2. Stage 4 Ablation (Identical LLVM `trace-pc-guard` Instrumentation)

Paired **5 seeds × 1.0 minute** on vendored `cJSON` (interleaved per seed to control thermal drift):

| Mode | Edges (Seeds 42–46) | Median Edges | Mean Edges | Median Execs/s | ONNX Wall Time / 60s |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Havoc-Only`** | `[176, 174, 176, 176, 176]` | **176.0** | **175.6** | **169,710.8** | `0.0s` (0%) |
| **`Neural+UCB1` (v1.0.0)** | `[176, 154, 176, 152, 151]` | 154.0 (`-22.0`) | 161.8 | 38,911.4 (`-4.36x`) | `46.3s – 53.4s` (77%–89%) |

- **Exact two-sided Mann-Whitney U:** `U = 6.0`, `p = 0.1667`.
- **Root Cause:** `main.rs` recomputes `onnx.top32_saliency(&base_seed)` on every `NeuralSaliency` pull (10,050–15,214 redundant calls/min on immutable corpus seeds), while `bandit.rs` ignores ONNX inference cycles and balances pulls ~1:1 during stalls.

---

## 3. Identified v1.0.0 Gaps (F1–F9) & v2.0.0 Target Fixes

| ID | Severity | Location | Finding | v2.0.0 Amendment |
| :--- | :---: | :--- | :--- | :--- |
| **F1** | Critical | `cpp_engine/src/target_runner.cpp` | In-process `siglongjmp` skips ASan `~ScopedInErrorReport()`, triggering `nested bug in the same thread`. | Linux persistent forkserver + POSIX shared memory (`--mode forkserver`, keeping `--mode inproc`). |
| **F2** | Critical | `rust_core/src/main.rs` | Uncached ONNX saliency calls burn 77%–89% of wall clock on repeated seeds. | Cache top-32 directives per corpus seed in `Corpus` (compute once per seed). |
| **F3** | Critical | `rust_core/src/bandit.rs`, `main.rs` | Cost-blind UCB1 omits ONNX cycles and starves Havoc on coverage stalls. | Cost-aware UCB1 normalizing reward and exploration cost by total elapsed cycles (inference + exec). |
| **F4** | Critical | `cpp_engine/src/onnx_saliency.cpp` | `partial_sort` ranks all `1024` indices, letting zero-padded tail bytes crowd out real seed offsets. | Restrict `partial_sort` to `0..min(input_len, 1024)` so 100% of directives target valid seed bytes. |
| **F5** | High | `asm/bitmap_diff_avx2.asm` | Binary-only `global == 0 && current != 0` drops loop-count transitions. | AFL-style 8-bit hit-count bucket bitmasking inside the 64 KB AVX2 diff kernel. |
| **F6** | High | `rust_core/build.rs` | Hardcoded 3 targets with custom `nf_target_fuzz_one`; no sanitizer flags. | Add `NEUROFUZZ_SANITIZER=none\|asan\|ubsan\|asan+ubsan` and `LLVMFuzzerTestOneInput` shim. |
| **F7** | High | `rust_core/src/mutator.rs` | Only 4 single-byte interesting values; no 16/32-bit boundary ints, block ops, or token dictionary. | Add multi-byte boundary ints, block ops, and `--dict <file>` AFL/libFuzzer dictionary support. |
| **F8** | Medium | `rust_core/src/corpus.rs`, `main.rs` | Uniform random seed scheduling; no crash replay or input minimizer. | Energy-weighted seed scheduling + `neurofuzz repro` and `neurofuzz minimize` (ddmin). |
| **F9** | Medium | `rust_core/src/main.rs` (`1,053` LOC) | Monolithic CLI file; heavy manual toolchain setup for new users. | Modularize Rust CLI modules + add reproducible multi-stage `Dockerfile`. |

---

## 4. Brain 2 (Strategist) Fine-Tune Path — Milestone 2D

| ID | Scope | Planned Files | v2.0.0 Deliverable |
| :--- | :--- | :--- | :--- |
| **F10-A** | Dataset synthesis | `py_ml/src/strategist_dataset.py` | Build QLoRA JSONL pairs from coverage-expanding seeds, harness/format context, and minimized crash patterns. |
| **F10-B** | QLoRA training & GGUF export | `py_ml/src/train_strategist.py`, `modal_jobs/train_strategist.py` | Fine-tune Apache-2.0 `Qwen2.5-Coder-1.5B/3B-Instruct` via 4-bit QLoRA on Modal GPU; export versioned LoRA adapter + `Q4_K_M` GGUF with SHA-256 manifest. |
| **F10-C** | Offline stall-triggered runtime | `rust_core/src/strategist.rs`, `py_ml/src/strategist_infer.py` | Trigger local Strategist only on coverage stalls (`--stall-sec`) to inject structural seeds and dynamic tokens without blocking the native hot loop (0 network syscalls). |
| **F10-D** | Adapter verification CLI | `rust_core/src/update.rs` | Upgrade `neurofuzz update` to verify SHA-256 manifests and manage local Brain 2 LoRA/GGUF bundles offline by default. |
