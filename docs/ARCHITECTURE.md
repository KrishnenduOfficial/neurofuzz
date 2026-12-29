# ARCHITECTURE.md — NeuroFuzz v1.0 System Architecture

## 1. High-Level Overview
NeuroFuzz is a polyglot, offline-first, coverage-guided fuzzer split across four languages, each isolated to a single responsibility:
- **x86_64 Assembly (`asm/`):** Deterministic AVX2 SIMD bitmap diffing and `RDTSCP` cycle timing.
- **C++20 (`cpp_engine/`):** Persistent-mode target execution harness, SanitizerCoverage bitmap callback, and native ONNX Runtime CPU inference.
- **Rust (`rust_core/`):** Safe CLI, seed corpus manager, Havoc and gradient-guided mutators, Multi-Armed Bandit (UCB1) scheduler, crash deduplicator, and audited C-FFI bridge.
- **Python (`py_ml/` and `modal_jobs/`):** Warm-up dataset preprocessing, Brain 1 (1D-CNN + MLP) PyTorch training, validation reporting, ONNX export, Modal detached compute orchestration, and DuckDB benchmark analytics.

---

## 2. Repository Folder Tree

```text
neurofuzz/
├── AGENTS.md
├── LICENSE                          # Apache-2.0
├── README.md
├── .github/
│   └── workflows/
│       └── ci.yml                   # ubuntu-24.04 CI pipeline
├── docs/
│   ├── SPEC.md
│   ├── ARCHITECTURE.md
│   ├── PLAN.md
│   ├── DECISIONS.md
│   ├── PROGRESS.md
│   └── tasks/
│       ├── PHASE-1-TASKS.md
│       ├── PHASE-2-TASKS.md
│       ├── PHASE-3-TASKS.md
│       ├── PHASE-4-TASKS.md
│       ├── PHASE-5-TASKS.md
│       └── PHASE-6-TASKS.md
├── asm/
│   ├── bitmap_diff_avx2.asm         # AVX2 64KB bitmap diff kernel
│   └── rdtscp_timer.asm             # Cycle-accurate RDTSCP reader
├── cpp_engine/
│   ├── include/
│   │   ├── neurofuzz_ffi.h          # Shared C-ABI struct and function declarations
│   │   └── onnx_saliency.h          # ONNX Runtime C++ wrapper header
│   ├── src/
│   │   ├── coverage_callback.cpp    # SanitizerCoverage 64KB bitmap writer
│   │   ├── target_runner.cpp        # Persistent-mode target execution + timeout guard
│   │   └── onnx_saliency.cpp        # Forward + input-gradient inference (top-32 bytes)
│   └── CMakeLists.txt
├── rust_core/
│   ├── Cargo.toml
│   ├── build.rs                     # Invokes NASM and Clang/CMake, links static libs
│   └── src/
│       ├── main.rs                  # CLI entry point (clap)
│       ├── ffi.rs                   # Isolated unsafe C-FFI bindings
│       ├── corpus.rs                # Seed queue and warm-up dataset writer
│       ├── mutator.rs               # Havoc mutator + gradient-guided byte mutator
│       ├── bandit.rs                # UCB1 Multi-Armed Bandit scheduler
│       ├── triage.rs                # Crash deduplication by stack-trace hash
│       └── update.rs                # Offline-safe v2.0 adapter update stub
├── py_ml/
│   ├── pyproject.toml
│   ├── requirements.txt
│   ├── src/
│   │   ├── preprocess.py            # Loads (input, bitmap) pairs, filters active edges
│   │   ├── model.py                 # 1D-CNN + 2-layer MLP surrogate (Brain 1)
│   │   ├── train.py                 # Class-weighted BCE training + Macro-F1 eval
│   │   └── export_onnx.py           # Exports forward+gradient reflex.onnx + edge_map.json
│   └── tests/
│       ├── test_preprocess.py
│       └── test_model_export.py
├── modal_jobs/
│   ├── train_reflex.py              # Detached Modal GPU training job
│   ├── bench_afl_vs_nf.py           # Parallel Modal CPU benchmark runner
│   └── analyze_results.py           # DuckDB Parquet aggregation and plots
└── targets/
    ├── cjson/
    │   ├── harness.cpp
    │   └── seeds/
    │       └── seed_01.json
    ├── zlib/
    │   ├── harness.cpp
    │   └── seeds/
    │       └── seed_01.bin
    └── libpng/
        ├── harness.cpp
        └── seeds/
            └── seed_01.png
```

---

## 3. Data Flow

### A. Warm-Up Flow (`neurofuzz warmup`)
1. `rust_core` loads initial seed files from `targets/<name>/seeds/` into RAM.
2. `rust_core::mutator` applies Havoc mutations and passes `(ptr, len)` across `ffi.rs` to `cpp_engine::target_runner`.
3. `cpp_engine` executes the target library inside a persistent loop; `coverage_callback.cpp` updates the 64KB `current_bitmap`.
4. `asm/rdtscp_timer.asm` records execution cycles; `asm/bitmap_diff_avx2.asm` compares `current_bitmap` against `global_bitmap`.
5. If a new edge is hit, `rust_core::corpus` writes the pair `(input_NNNN.bin, bitmap_NNNN.bin)` to the warm-up output directory.

### B. Offline Training Flow (`py_ml/` on Colab or Modal GPU)
1. `preprocess.py` reads all `(input_NNNN.bin, bitmap_NNNN.bin)` pairs, normalizes inputs to fixed length `1024` bytes (`[0.0, 1.0]`), strips all-zero columns from the 64KB bitmap, and writes `dataset.npz` (80/20 train/val split) and `edge_map.json`.
2. `train.py` trains the 1D-CNN + 2-layer MLP (`Brain 1`) with class-weighted BCE loss and logs Test Accuracy, Micro-F1, and Macro-F1.
3. `export_onnx.py` traces a combined forward + input-gradient (`dY/dX`) graph and writes `reflex.onnx`.

### C. Neural-Guided Fuzzing Flow (`neurofuzz fuzz`)
1. `rust_core::bandit` (UCB1) selects an arm: `Arm::Havoc` or `Arm::NeuralSaliency`.
2. If `Arm::NeuralSaliency` is chosen, `rust_core` passes a batch of seed bytes to `cpp_engine::onnx_saliency`.
3. `onnx_saliency.cpp` runs `reflex.onnx` via ONNX Runtime C++ API and returns the top-32 byte offsets and their gradient signs (`+1` or `-1`).
4. `rust_core::mutator` mutates only those 32 offsets in the gradient direction and executes the target via `target_runner.cpp`.
5. `rust_core::bandit` updates the chosen arm's reward using `new_edges / cycles`.
6. Any crash is hashed by stack trace in `rust_core::triage` and saved to `crashes/<hash>.bin` with a JSON metadata record.

---

## 4. Data Formats

| Artifact | Format | Schema / Layout |
| :--- | :--- | :--- |
| **Coverage Bitmap** | Raw Binary (`65536` bytes) | Fixed 64KB array of `uint8_t`, 32-byte aligned for AVX2 `vmovdqu` / `vmovdqa`. |
| **Warm-Up Pair** | Raw Binary Files | `input_NNNN.bin` (raw bytes, max 10KB) + `bitmap_NNNN.bin` (exact 65,536 bytes). |
| **Preprocessed Dataset** | NumPy Compressed (`.npz`) | `X_train`, `X_val` (`float32`, shape `[N, 1024]`); `Y_train`, `Y_val` (`uint8`, shape `[N, K_active]`). |
| **Active Edge Map** | JSON (`edge_map.json`) | `{"input_len": 1024, "active_edges": [12, 45, 412], "num_active": 3}` |
| **Reflex Model** | ONNX (`reflex.onnx`) | Input: `input_bytes` (`float32[B, 1024]`). Outputs: `edge_probs` (`float32[B, K]`), `input_grads` (`float32[B, 1024]`). |
| **Benchmark Telemetry** | Parquet (`.parquet`) | Columns: `fuzzer_name`, `target`, `seed_id`, `elapsed_sec`, `total_edges`, `total_execs`, `unique_crashes`. |
| **Crash Record** | JSON (`crashes/<hash>.json`) | `{"hash": "sha256", "signal": 11, "input_len": 128, "timestamp_utc": "ISO-8601"}` |

---

## 5. C-FFI Interface Contract (`cpp_engine/include/neurofuzz_ffi.h`)

```c
#pragma once
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint8_t  new_edge_found;   // 1 if AVX2 diff found an unseen edge, else 0
    uint8_t  crashed;          // 1 if target raised SIGSEGV/SIGABRT/ASan error
    uint16_t reserved;
    uint32_t new_edge_count;   // Number of newly discovered edges in this run
    uint64_t exec_cycles;      // RDTSCP cycle delta
    uint64_t crash_hash;       // 64-bit stack hash (0 if no crash)
} NfExecResult;

typedef struct {
    uint16_t byte_offset;      // Index in [0, 1023]
    int8_t   direction;        // +1 (increment) or -1 (decrement)
    uint8_t  reserved;
} NfSaliencyDirective;

// Assembly kernels (asm/)
uint32_t nf_bitmap_diff_avx2(uint8_t* global_map, const uint8_t* current_map);
uint64_t nf_read_rdtscp(void);

// C++ Target Runner (cpp_engine/)
int32_t nf_engine_init(uint32_t timeout_ms);
NfExecResult nf_engine_run_one(const uint8_t* data, size_t len);
const uint8_t* nf_engine_get_current_bitmap(void);

// C++ ONNX Saliency Engine (cpp_engine/)
int32_t nf_onnx_load(const char* model_path);
int32_t nf_onnx_top32_saliency(
    const uint8_t* input_data,
    size_t input_len,
    NfSaliencyDirective* out_directives // Caller-allocated array of 32 structs
);
void nf_onnx_unload(void);

#ifdef __cplusplus
}
#endif
```

---

## 6. Dependencies and Versions

| Component | Dependency | Version | Verification Status |
| :--- | :--- | :--- | :--- |
| **OS / CI** | Ubuntu Linux (`ubuntu-24.04`) | `24.04 LTS` | Verified |
| **Assembly** | `NASM` | `2.16.x` | `VERIFY` (apt package on Ubuntu 24.04) |
| **C++ Compiler** | `Clang / LLVM` | `18.x` | `VERIFY` (default apt package on Ubuntu 24.04) |
| **C++ Build** | `CMake` | `3.28.x` | `VERIFY` (apt package on Ubuntu 24.04) |
| **C++ Inference** | `ONNX Runtime` (Linux x64 CPU) | `1.20.x` | `VERIFY` (pin exact release tarball in Phase 1) |
| **Rust Toolchain** | `rustc` / `cargo` | `1.83+` (stable) | `VERIFY` (pin in `rust-toolchain.toml`) |
| **Rust Crates** | `clap` (CLI), `serde`, `serde_json`, `rand`, `sha2` | Latest stable | `VERIFY` (pin exact semver in `Cargo.toml`) |
| **Python Runtime** | `Python` | `3.11` or `3.12` | Verified |
| **Python ML** | `torch`, `numpy`, `scikit-learn`, `onnx`, `onnxruntime`, `pytest` | Latest stable | `VERIFY` (pin in `py_ml/requirements.txt`) |
| **Cloud Compute** | `modal` | Latest stable | `VERIFY` (pin in `modal_jobs/requirements.txt`) |
| **Analytics** | `duckdb`, `pyarrow`, `matplotlib` | Latest stable | `VERIFY` (pin in `modal_jobs/requirements.txt`) |