# NeuroFuzz v1.0 Security Audit (`P6-T1`)

- **Audit Date:** 2026-12-31
- **Environment:** WSL2 Ubuntu (`x86_64`), Rust `1.101.0`, Clang/LLVM, ONNX Runtime `v1.32.0`
- **Scope:** Local `neurofuzz` CLI binary (`rust_core`, `cpp_engine`, `asm`, vendored C/C++ QA targets `cjson`, `zlib`, `libpng`)
- **Result:** **PASS** — Offline-by-default verified via `strace`, `unsafe` FFI strictly isolated to `rust_core/src/ffi.rs`, C++ exceptions trapped before `extern "C"`, and target timeout/memory/input bounds enforced.

## 1. Offline-by-Default Network Syscall Audit

All v1.0 CLI paths were traced with `strace -e trace=network` against the release `cjson` binary. Zero `socket`, `connect`, `sendto`, `recvfrom`, or DNS syscalls were observed.

### 1.1 `neurofuzz update`
```bash
strace -e trace=network ./target/release/neurofuzz update
```
- Output confirmed offline-by-default operation with v2.0 LoRA adapter updates reserved (`+++ exited with 0 +++`, `0` network syscalls).
- `rust_core/Cargo.toml` contains zero networking or HTTP client crates.

### 1.2 `neurofuzz warmup`
```bash
strace -e trace=network ./target/release/neurofuzz warmup \
  --seeds ../targets/cjson/seeds --out /tmp/nf_audit --minutes 0.05 --seed 42
```
- Completed `3.0s` (`984.8 execs/s`, `100` edges, `103` saved pairs, `0` crashes, `+++ exited with 0 +++`, `0` network syscalls).

### 1.3 `neurofuzz fuzz` (with Brain 1 ONNX Saliency)
```bash
strace -e trace=network ./rust_core/target/release/neurofuzz fuzz \
  --seeds targets/cjson/seeds --model models/cjson/reflex.onnx \
  --crashes /tmp/nf_audit_crashes --minutes 0.035 --seed 42
```
- Completed `2.1s` (`5,697` execs, `117` edges, `avg_saliency_ms=2.723`, `0` crashes, `+++ exited with 0 +++`, `0` network syscalls).

## 2. Unsafe Rust & C/C++ FFI Boundary Audit

- **`unsafe` isolation (`grep -rn "unsafe" rust_core/src/`):** All `10` `unsafe` blocks/declarations are confined to `rust_core/src/ffi.rs`. The single match in `rust_core/src/main.rs` is a module doc comment; all other modules (`corpus.rs`, `mutator.rs`, `bandit.rs`, `triage.rs`, `update.rs`) contain `0` `unsafe` blocks.
- **Bounds & pointer validation (`rust_core/src/ffi.rs`):** Fixed-size `[u8; 65536]` coverage bitmaps and `[NfSaliencyDirective; 32]` saliency output arrays are validated with non-null checks; `OnnxSaliencyHandle::load` sanitizes model paths via `CString` (rejecting interior NUL bytes).
- **C++ exception safety (`cpp_engine/src/onnx_saliency.cpp`):** `OnnxSaliencyEngine::load` (line 28) and `compute_top32` (line 52) wrap all ONNX Runtime calls in `try { ... } catch (const Ort::Exception&) { ... } catch (...) { ... }` (lines 45–47, 137–139, 148), preventing any C++ exception from unwinding across `extern "C"`.

## 3. Target Sandbox, Signal Recovery, and Memory Limits

| Layer | File | Verified Control |
| :--- | :--- | :--- |
| Input size clamp | `cpp_engine/src/target_runner.cpp` | `kMaxInputBytes = 65536` (line 23); clamped via `std::min(len, kMaxInputBytes)` (line 122). |
| Per-exec timeout | `cpp_engine/src/target_runner.cpp` | `g_timeout_ms` (default `100 ms`, line 30) armed/disarmed via `setitimer(ITIMER_REAL, ...)` (lines 74–86). |
| Signal recovery | `cpp_engine/src/target_runner.cpp` | Handles `SIGSEGV`, `SIGABRT`, `SIGALRM`, `SIGFPE`, `SIGILL`, `SIGBUS` (line 95) via `sigsetjmp` (line 127); `SIGALRM` classified as timeout, not crash (line 137). |
| Corpus RAM budget | `rust_core/src/corpus.rs` | `MAX_SEED_BYTES = 10_240` (line 9) and `DEFAULT_MAX_RAM_BYTES = 64 MiB` (line 10); `main.rs` caps entries at `DEFAULT_MAX_CORPUS_ENTRIES = 10_000`. |
| Target OOM guards | `targets/{zlib,libpng}/harness.cpp` | Fixed static 64 KB output/row buffers and `png_set_user_limits(256, 256)` prevent zip/image-bomb allocations and heap leaks across `longjmp`. |

## 4. Supply-Chain & Defensive QA Scope

- All target sources (`cJSON`, `zlib v1.4`, `libpng v1.6.59`) are vendored offline under `targets/*/vendor/` with upstream licenses preserved; builds and tests perform zero network fetches.
- Strictly scoped to defensive QA testing on authorized open-source C/C++ parser libraries with zero telemetry or exploit generation.
