# NeuroFuzz

[![NeuroFuzz CI](https://github.com/KrishnenduOfficial/neurofuzz/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/KrishnenduOfficial/neurofuzz/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/KrishnenduOfficial/neurofuzz?label=release&color=blue)](https://github.com/KrishnenduOfficial/neurofuzz/releases/tag/v1.0.0)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Offline-First](https://img.shields.io/badge/Network-0_Syscalls_(Offline)-2ea44f)](docs/SECURITY_AUDIT.md)
[![Platform](https://img.shields.io/badge/Platform-Linux_x86__64_%7C_WSL2-informational)](#prerequisites--wsl2-ubuntu-setup)

![Rust](https://img.shields.io/badge/Rust-1.101.0-000000?logo=rust&logoColor=white)
![C++20](https://img.shields.io/badge/C%2B%2B-20_(Clang)-00599C?logo=cplusplus&logoColor=white)
![NASM](https://img.shields.io/badge/x86__64_NASM-AVX2_%7C_RDTSCP-4B5563)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.32.0-005CED?logo=onnx&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16-EE4C2C?logo=pytorch&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-Analytics-FFF000?logo=duckdb&logoColor=black)
![Modal](https://img.shields.io/badge/Modal-T4_GPU_%26_Benchmarks-10B981)

Offline-first, polyglot, neural-guided coverage fuzzer for defensive QA on open-source C/C++ libraries.

NeuroFuzz combines a native **x86_64 NASM + C++20 + Rust** persistent-mode fuzzing engine with **Brain 1 (The Reflex)**—a lightweight PyTorch surrogate neural network exported to ONNX Runtime for sub-5 ms CPU gradient-guided byte saliency—scheduled dynamically alongside classic Havoc mutations by a **UCB1 Multi-Armed Bandit**.

---

## Architecture

```text
                    +-------------------------------------------+
                    |   Rust CLI & Orchestrator (rust_core/)    |
                    |  clap CLI | Corpus (64 MiB cap) | Triage  |
                    |  Havoc Mutator | Saliency Mutator | UCB1  |
                    +---------------------+---------------------+
                                          | Safe FFI boundary (rust_core/src/ffi.rs)
              +---------------------------+---------------------------+
              v                                                       v
+---------------------------------------+       +---------------------------------------+
|  C++20 Engine & Targets (cpp_engine/) |       |  C++20 ONNX Runtime Saliency Engine   |
|  target_runner.cpp (setitimer/SIGALRM)|       |  onnx_saliency.cpp (reflex.onnx CPU)  |
|  SanitizerCoverage (trace-pc-guard)   |       |  Forward + Input-Gradient -> Top-32   |
|  Vendored Targets: cJSON, zlib, libpng|       |  (NfSaliencyDirective[32], < 5 ms)    |
+-------------------+-------------------+       +-------------------+-------------------+
                    |                                               ^
                    v                                               | reflex.onnx (< 20 MB)
+---------------------------------------+       +-------------------+-------------------+
|   x86_64 NASM Hot-Path Kernels (asm/) |       |  Python ML & Benchmarking (Offline)   |
|  nf_bitmap_diff_avx2 (64 KB AVX2 diff)|       |  py_ml/: PyTorch 1D-CNN + ONNX export |
|  nf_read_rdtscp (cycle counter)       |       |  modal_jobs/: T4 GPU train, parallel  |
+---------------------------------------+       |  AFL++ benchmark & DuckDB/PNG reports |
                                                +---------------------------------------+
```

- **x86_64 NASM (`asm/`):** AVX2 64 KB coverage bitmap diffing and `RDTSCP` cycle timing.
- **C++20 (`cpp_engine/`, `targets/`):** Persistent-mode target runner with `setitimer`/`SIGALRM` timeout guards, signal recovery (`sigsetjmp`), `-fsanitize-coverage=trace-pc-guard` instrumentation, and native ONNX Runtime C++ saliency inference.
- **Rust (`rust_core/`):** Memory-safe CLI (`warmup`, `fuzz`, `triage`, `update`), 64 MiB bounded corpus, Havoc & gradient-guided mutators, UCB1 Bandit scheduler, crash deduplication, and 5-second CSV telemetry; all `unsafe` FFI calls are isolated in [`rust_core/src/ffi.rs`](rust_core/src/ffi.rs).
- **Python (`py_ml/`, `modal_jobs/`):** Warm-up dataset preprocessing, Brain 1 training and ONNX export (local CPU or Modal T4 GPU), parallel multi-seed AFL++ benchmarking, and DuckDB/Matplotlib analytics.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/SPEC.md`](docs/SPEC.md) for full design details.

---

## Prerequisites & WSL2 Ubuntu Setup

Tested on **Ubuntu 24.04 (WSL2 / Linux x86_64)** within an 8 GB RAM host budget (`-j 2` build parallelism).

### 1. System Packages
```bash
sudo apt-get update
sudo apt-get install -y nasm clang cmake build-essential curl ca-certificates python3-venv
```

### 2. Rust Toolchain (`rust-toolchain.toml` pins `1.101.0`)
```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
```

### 3. ONNX Runtime C++ SDK (`v1.32.0`, Linux x64)
```bash
ORT_VER="1.32.0"
mkdir -p "$HOME/.local/opt"
curl -fsSL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/onnxruntime-linux-x64-${ORT_VER}.tgz" -o /tmp/ort.tgz
tar -xzf /tmp/ort.tgz -C "$HOME/.local/opt"
rm -f /tmp/ort.tgz
export ORT_ROOT="$HOME/.local/opt/onnxruntime-linux-x64-${ORT_VER}"
```

Add `export ORT_ROOT="$HOME/.local/opt/onnxruntime-linux-x64-1.32.0"` to `~/.bashrc` for persistence.

### 4. Python ML & Analytics Environment
```bash
python3 -m venv py_ml/.venv
source py_ml/.venv/bin/activate
pip install --upgrade pip
pip install -r py_ml/requirements.txt -r modal_jobs/requirements.txt
deactivate
```

---

## Quickstart (End-to-End `cJSON` Workflow)

### 1. Build the Native Engine
Select a vendored target with `NEUROFUZZ_TARGET` (`cjson` default, `zlib`, or `libpng`):

```bash
cd rust_core
NEUROFUZZ_TARGET=cjson cargo build --release -j 2
```

### 2. Harvest Warm-Up Coverage Pairs (No AI)
```bash
./target/release/neurofuzz warmup \
  --seeds ../targets/cjson/seeds \
  --out ../warmup_data/cjson \
  --minutes 20 \
  --seed 42
```

### 3. Train Brain 1 (`reflex.onnx`) on Modal T4 GPU
Upload the harvested pairs to the persistent `neurofuzz-vol` Modal Volume, train & export `reflex.onnx`, and download it locally for offline fuzzing:

```bash
cd ..
tar -czf /tmp/cjson.tar.gz -C warmup_data/cjson .
source py_ml/.venv/bin/activate
modal volume put --force neurofuzz-vol /tmp/cjson.tar.gz /warmup_data/cjson.tar.gz
modal run --detach modal_jobs/train_reflex.py --target cjson
mkdir -p models/cjson
modal volume get --force neurofuzz-vol /models/cjson/reflex.onnx models/cjson/reflex.onnx
deactivate
```

*(Offline local CPU training is also supported via `py_ml/src/preprocess.py`, `py_ml/src/train.py`, and `py_ml/src/export_onnx.py`.)*

### 4. Run Neural-Guided Fuzzing
```bash
cd rust_core
./target/release/neurofuzz fuzz \
  --seeds ../targets/cjson/seeds \
  --model ../models/cjson/reflex.onnx \
  --crashes ../crashes/cjson \
  --minutes 10 \
  --seed 42
```

### 5. Triage Deduplicated Crashes
```bash
./target/release/neurofuzz triage --crashes ../crashes/cjson
```

### 6. Offline Update Stub
```bash
./target/release/neurofuzz update
```

---

## CLI Reference

| Subcommand | Required Flags | Optional Flags (Defaults) |
| :--- | :--- | :--- |
| `neurofuzz warmup` | `--seeds <SEEDS>`, `--out <OUT>`, `--minutes <MINUTES>` | `--seed` (`42`), `--crashes` (`<out>/crashes`), `--timeout-ms` (`100`), `--max-pairs` (`15000`) |
| `neurofuzz fuzz` | `--seeds <SEEDS>`, `--model <MODEL>`, `--crashes <CRASHES>`, `--minutes <MINUTES>` | `--seed` (`42`), `--timeout-ms` (`100`), `--max-corpus` (`10000`), `--telemetry-csv <PATH>`, `--target-name` (`cjson`), `--bench-saliency <N>` |
| `neurofuzz triage` | `--crashes <CRASHES>` | — |
| `neurofuzz update` | — | Offline stub reserved for v2.0 versioned Brain 2 LoRA adapters |

---

## Modal Multi-Seed Benchmarking & DuckDB Analytics

Run parallel multi-seed benchmarks comparing NeuroFuzz against stock AFL++ persistent mode (`__AFL_LOOP(10000)`), download Parquet telemetry logs, and generate Markdown/CSV summary tables and Matplotlib coverage plots:

```bash
source py_ml/.venv/bin/activate
modal run --detach modal_jobs/bench_afl_vs_nf.py --targets cjson,zlib,libpng --seeds 3 --minutes 30
mkdir -p benchmarks_out
modal volume get --force neurofuzz-vol /benchmarks benchmarks_out/
python3 modal_jobs/analyze_results.py --parquet-dir benchmarks_out --out-dir benchmarks_report
deactivate
```

### Phase 5 Benchmark Results (3 Seeds × 30 Minutes per Fuzzer/Target)

Generated by [`modal_jobs/analyze_results.py`](modal_jobs/analyze_results.py) from Modal run `ap-uXxcJxB0FKFyvb7SByYKVu` (`18` parallel 2-vCPU trials across vendored `cJSON`, `zlib v1.4`, and `libpng v1.6.59`):

| Target | Fuzzer | Trials | Median Final Edges | Mean Final Edges | 95% CI (Edges) | Median Execs/s | Total Unique Crashes | Min Time to First Crash (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cjson` | `neurofuzz` | 3 | 267.0 | 237.7 | ±57.5 | 26,493.5 | 0 | N/A |
| `cjson` | `aflpp` | 3 | 165.0 | 165.0 | ±0.0 | 13,238.5 | 0 | N/A |
| `libpng` | `neurofuzz` | 3 | 355.0 | 355.3 | ±2.8 | 26,195.0 | 0 | N/A |
| `libpng` | `aflpp` | 3 | 379.0 | 378.7 | ±0.7 | 11,785.8 | 0 | N/A |
| `zlib` | `neurofuzz` | 3 | 304.0 | 303.7 | ±1.7 | 26,693.0 | 0 | N/A |
| `zlib` | `aflpp` | 3 | 323.0 | 324.3 | ±2.6 | 11,779.3 | 0 | N/A |

### Coverage-Over-Time Plots

| `cJSON` | `zlib` | `libpng` |
| :---: | :---: | :---: |
| ![cJSON Coverage](docs/assets/coverage_cjson.png) | ![zlib Coverage](docs/assets/coverage_zlib.png) | ![libpng Coverage](docs/assets/coverage_libpng.png) |

**Methodology notes:**
- NeuroFuzz sustained **2.0x–2.26x higher median throughput** than stock AFL++ persistent mode across all three targets while running live CPU ONNX Runtime saliency inference (`~3.48 ms` average top-32 latency).
- NeuroFuzz measures LLVM `-fsanitize-coverage=trace-pc-guard` guards while AFL++ measures `afl-clang-fast` edges; raw edge counts therefore reflect both exploration behavior and instrumentation granularity.
- Zero crashes were observed on these latest patched upstream target versions; `analyze_results.py` reports `N/A` when no crashes occur.

---

## Testing & Verification

```bash
# Rust, NASM, C++20, and CLI end-to-end integration tests
cd rust_core
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test -j 2

# Python ML, ONNX export, and DuckDB analytics tests
cd ../py_ml
source .venv/bin/activate
pytest -v
deactivate
```

Continuous integration runs both `rust-native-ci` and `python-ml-ci` on `ubuntu-24.04` via [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

---

## Security & Offline Guarantee

- **100% Offline by Default:** The compiled `neurofuzz` binary makes **zero network syscalls** and sends **zero telemetry** (verified with `strace -e trace=network` across `update`, `warmup`, and `fuzz`). Cloud Modal jobs in [`modal_jobs/`](modal_jobs/train_reflex.py) are strictly opt-in developer scripts.
- **Strict Memory & FFI Safety:** All `unsafe` Rust code is confined to [`rust_core/src/ffi.rs`](rust_core/src/ffi.rs); C++ ONNX exceptions are trapped before crossing `extern "C"`; inputs are clamped at `65,536` bytes with `setitimer`/`SIGALRM` timeouts and a `64 MiB` corpus RAM cap.
- **Authorized Defensive QA Only:** NeuroFuzz is intended solely for defensive fuzzing and reliability testing of authorized software targets.

Full verification evidence is documented in [`docs/SECURITY_AUDIT.md`](docs/SECURITY_AUDIT.md), and vulnerability disclosure guidelines are in [`SECURITY.md`](SECURITY.md).

---

## License

Contributions are welcome—see [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).

Licensed under the **Apache License 2.0** — see [`LICENSE`](LICENSE) for details. Release history is tracked in [`CHANGELOG.md`](CHANGELOG.md).
