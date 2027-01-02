# NeuroFuzz

[![NeuroFuzz CI](https://github.com/KrishnenduOfficial/neurofuzz/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/KrishnenduOfficial/neurofuzz/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/KrishnenduOfficial/neurofuzz?label=release&color=blue)](https://github.com/KrishnenduOfficial/neurofuzz/releases/latest)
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
![Modal](https://img.shields.io/badge/Modal-T4%2FL4_GPU_%26_Benchmarks-10B981)

Offline-first, polyglot, dual-brain coverage-guided fuzzer for defensive QA on open-source C/C++ libraries.

NeuroFuzz combines a native **x86_64 NASM + C++20 + Rust** persistent Linux forkserver engine (supporting static ASan/UBSan and `LLVMFuzzerTestOneInput` harnesses) with two complementary neural components:

* **Brain 1 (The Reflex):** A per-target PyTorch 1D-CNN surrogate exported to ONNX Runtime for cached sub-5 ms CPU input-gradient byte saliency, scheduled against a 13-op dictionary-aware Havoc mutator via a **cost-aware UCB1 Bandit**.
* **Brain 2 (The Strategist, `v2.1.0`):** A universal `Q4_K_M` quantized `Qwen2.5-Coder-1.5B-Instruct` model fine-tuned across 8 input-format families, dispatched **asynchronously off the fuzzing hot loop** on coverage-growth plateaus (`--stall-sec`, `--plateau-edges`) via a local `llama-server` or offline heuristic fallback to inject structural seeds and dynamic dictionary tokens.

---

## Architecture

```text
                    +---------------------------------------------------+
                    |      Rust CLI & Orchestrator (rust_core/)         |
                    |  clap CLI (warmup|fuzz|triage|repro|minimize|     |
                    |  update) | Energy Corpus (64 MiB) | ddmin Triage  |
                    |  13-op Havoc + Dict | Saliency | Cost-Aware UCB1  |
                    +------------+---------------------------+----------+
                                 |                           |
         Safe FFI (ffi.rs)       |                           | Async Plateau Worker
    +----------------------------+-------------+             | (strategist.rs)
    v                                          v             v
+-------------------------------------+  +-------------------------------+  +-------------------------------+
| C++20 Engine & Targets (cpp_engine/)|  | C++20 ONNX Saliency (Brain 1) |  | Offline Brain 2 Strategist    |
| forkserver.cpp (POSIX shm, ASan/    |  | onnx_saliency.cpp (CPU ORT)   |  | strategist_infer.py           |
| UBSan) & target_runner.cpp (inproc) |  | Per-seed cached Top-32 in-    |  | Local llama-server (GGUF,     |
| LLVM trace-pc-guard + libFuzzer shim|  | bounds dY/dX (< 5 ms)         |  | CUDA/CPU) or offline fallback |
| Targets: cJSON, zlib, libpng, ext   |  +---------------+---------------+  +-------------------------------+
+------------------+------------------+                  ^
                   |                                     | reflex.onnx (per-target)
                   v                                     |
+-------------------------------------+  +---------------+---------------+
|  x86_64 NASM Hot-Path Kernels (asm/)|  | Python ML & Eval (Offline)    |
|  nf_bitmap_diff_avx2 (8-bit buckets)|  | py_ml/: Brain 1 & Brain 2     |
|  nf_read_rdtscp (cycle accounting)  |  | modal_jobs/: GPU training,    |
+-------------------------------------+  | AFL++ & HexHive Magma v1.3    |
                                         +-------------------------------+
```

* **x86_64 NASM (`asm/`):** AVX2 64 KB bitmap diffing with AFL-style 8-bit hit-count buckets and `RDTSCP` cycle accounting.
* **C++20 (`cpp_engine/`, `targets/`):** Persistent Linux forkserver (`--mode forkserver`) with static ASan/UBSan crash log capture, fast in-process fallback (`--mode inproc`), `setitimer`/`SIGALRM` timeout guards, `-fsanitize-coverage=trace-pc-guard`, `LLVMFuzzerTestOneInput` shim, and native ONNX Runtime C++ saliency inference.
* **Rust (`rust_core/`):** Memory-safe CLI (`warmup`, `fuzz`, `triage`, `repro`, `minimize`, `update`), 64 MiB energy-weighted corpus with per-seed saliency caching, 13-op dictionary-aware Havoc & saliency mutators, cost-aware UCB1 Bandit, windowed `PlateauTracker` async Strategist bridge, crash deduplication, and 5-second CSV telemetry; all `unsafe` FFI code is isolated in [`rust_core/src/ffi.rs`](rust_core/src/ffi.rs).
* **Python (`py_ml/`, `modal_jobs/`):** Brain 1 preprocessing/training/ONNX export, Brain 2 universal 8-family QLoRA dataset/training/GGUF inference, detached Modal T4/L4 GPU runners (AFL++, 40-CVE suite, HexHive Magma v1.3), and DuckDB/Matplotlib analytics.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/SPEC.md`](docs/SPEC.md), and [`docs/V2_AUDIT.md`](docs/V2_AUDIT.md) for design and audit details.

---

## Prerequisites & WSL2 Ubuntu Setup

Tested on **Ubuntu 24.04 (WSL2 / Linux x86_64)** within an 8 GB RAM host budget (`-j 2` local build parallelism).

### 1. System Packages
```bash
sudo apt-get update
sudo apt-get install -y nasm clang cmake build-essential curl ca-certificates python3-venv pkg-config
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

## Quickstart

### 1. Build a Vendored or External (`libFuzzer`) Target

Select a vendored target (`cjson`, `zlib`, `libpng`) and optional sanitizer (`none`, `asan`, `ubsan`, `asan+ubsan`):

```bash
cd rust_core
NEUROFUZZ_TARGET=cjson NEUROFUZZ_SANITIZER=asan cargo build --release -j 2
```

Or link any external `LLVMFuzzerTestOneInput` harness (used for OSS-Fuzz and HexHive Magma targets):

```bash
NEUROFUZZ_TARGET=external \
NEUROFUZZ_HARNESS_API=libfuzzer \
NEUROFUZZ_SANITIZER=none \
NEUROFUZZ_EXTERNAL_SOURCES="/path/to/fuzzer_driver.cc" \
NEUROFUZZ_EXTERNAL_INCLUDES="/path/to/include" \
NEUROFUZZ_EXTERNAL_LIBS="/path/to/libtarget.a -lz" \
  cargo build --release -j 2
```

### 2. Harvest Warm-Up Pairs & Train Per-Target Brain 1 (`reflex.onnx`)

```bash
./target/release/neurofuzz warmup \
  --seeds ../targets/cjson/seeds \
  --out ../warmup_data/cjson \
  --minutes 5 \
  --seed 42 \
  --mode forkserver
```

Train locally on CPU (or detached on Modal T4 via `modal run --detach modal_jobs/train_reflex.py --target cjson`):

```bash
cd ../py_ml
source .venv/bin/activate
PYTHONPATH=.:src python3 src/preprocess.py --input-dir ../warmup_data/cjson --out-dir ../models/cjson/prep
PYTHONPATH=.:src python3 src/train.py --dataset ../models/cjson/prep/dataset.npz --out-dir ../models/cjson/train --epochs 15
PYTHONPATH=.:src python3 src/export_onnx.py --weights ../models/cjson/train/reflex_weights.pt --out ../models/cjson/reflex.onnx --edge-map ../models/cjson/prep/edge_map.json
deactivate
```

### 3. Run Dual-Brain Fuzzing (Brain 1 + Async Brain 2 Strategist)

Start a local `llama-server` hosting `neurofuzz-strategist-universal-v2.1.0-q4_k_m.gguf` (or omit `--server-url` for the zero-dependency offline heuristic fallback):

```bash
llama-server -m /path/to/neurofuzz-strategist-universal-v2.1.0-q4_k_m.gguf \
  --host 127.0.0.1 --port 8092 -ngl 99 -c 2048 -t 4 --parallel 1
```

Launch NeuroFuzz with windowed plateau triggering (`--stall-sec 15 --plateau-edges 10`):

```bash
cd ../rust_core
./target/release/neurofuzz fuzz \
  --seeds ../targets/cjson/seeds \
  --model ../models/cjson/reflex.onnx \
  --dict ../targets/cjson/cjson.dict \
  --crashes ../crashes/cjson \
  --mode forkserver \
  --minutes 10 \
  --seed 42 \
  --target-name cjson \
  --stall-sec 15 \
  --plateau-edges 10 \
  --strategist-cmd "python3 ../py_ml/src/strategist_infer.py --context {context} --out {out} --server-url http://127.0.0.1:8092 --max-tokens 512 --timeout 60"
```

### 4. Triage, Replay, Minimize & Verify Brain 2 Manifests

```bash
./target/release/neurofuzz triage --crashes ../crashes/cjson
./target/release/neurofuzz repro --input ../crashes/cjson/<hash>.bin --expect-crash
./target/release/neurofuzz minimize --input ../crashes/cjson/<hash>.bin --out /tmp/min_poc.bin
./target/release/neurofuzz update --verify-manifest /path/to/strategist/manifest.json
```

---

## CLI Reference

| Subcommand | Required Flags | Optional Flags (Defaults) |
| :--- | :--- | :--- |
| `neurofuzz warmup` | `--seeds <SEEDS>`, `--out <OUT>`, `--minutes <MINUTES>` | `--seed` (`42`), `--crashes` (`<out>/crashes`), `--timeout-ms` (`100`), `--max-pairs` (`15000`), `--mode` (`auto`), `--dict <PATH>` |
| `neurofuzz fuzz` | `--seeds <SEEDS>`, `--model <MODEL>`, `--crashes <CRASHES>`, `--minutes <MINUTES>` | `--seed` (`42`), `--timeout-ms` (`100`), `--max-corpus` (`10000`), `--telemetry-csv <PATH>`, `--target-name` (`cjson`), `--bench-saliency <N>`, `--mode` (`auto`), `--dict <PATH>`, `--strategist-dir <DIR>`, `--strategist-cmd <CMD>`, `--stall-sec` (`60`), `--plateau-edges` (`5`) |
| `neurofuzz triage` | `--crashes <CRASHES>` | — |
| `neurofuzz repro` | `--input <INPUT>` | `--timeout-ms` (`1000`), `--mode` (`auto`), `--expect-crash` (`false`) |
| `neurofuzz minimize` | `--input <INPUT>`, `--out <OUT>` | `--timeout-ms` (`1000`), `--mode` (`auto`) |
| `neurofuzz update` | — | `--verify-manifest <PATH>`, `--list-adapters <DIR>` |

---

## Benchmarks & Empirical Results

### 1. HexHive Magma v1.3 (`75d1ae7b`, `libpng` & `libxml2`, 4 Arms × 3 Seeds × 2.0 Min)

Run on Modal T4 via [`modal_jobs/eval_magma_v1_3.py`](modal_jobs/eval_magma_v1_3.py) with real Magma `MAP_SHARED` canary telemetry (`NEUROFUZZ_TARGET=external`, `NEUROFUZZ_HARNESS_API=libfuzzer`, `NEUROFUZZ_SANITIZER=none`):

| Target | Arm | Mean Edges | Mean Execs/s | CVEs Reached (Union) | CVEs Triggered (Seeds) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `libpng` (7 CVEs) | `havoc_only` | **3,028.7** | **16,475.8** | 6/7 (`PNG001`, `003`–`007`) | 2: `PNG003` (3/3), `PNG006` (3/3) |
| `libpng` (7 CVEs) | `brain1_reflex` | 2,943.3 | 15,634.7 | 6/7 (`PNG001`, `003`–`007`) | 2: `PNG003` (3/3), `PNG006` (3/3) |
| `libpng` (7 CVEs) | `brain1_heuristic` | 2,923.7 | 15,646.8 | 6/7 (`PNG001`, `003`–`007`) | **3**: `PNG003` (3/3), `PNG006` (3/3), **`PNG007` (1/3)** |
| `libpng` (7 CVEs) | `brain1_universal_brain2` | 2,960.3 | 15,796.6 | 6/7 (`PNG001`, `003`–`007`) | 2: `PNG003` (3/3), `PNG006` (3/3) |
| `libxml2` (17 CVEs) | `havoc_only` | **17,768.7** | **9,675.2** | 7/17 (`XML001`, `003`, `006`, `008`, `009`, `012`, `017`) | 2: `XML017` (3/3), `XML009` (3/3) |
| `libxml2` (17 CVEs) | `brain1_reflex` | 17,576.0 | 8,797.3 | 7/17 | 2: `XML017` (3/3), `XML009` (1/3) |
| `libxml2` (17 CVEs) | `brain1_heuristic` | 17,412.3 | 8,646.9 | 7/17 | 2: `XML017` (3/3), `XML009` (3/3) |
| `libxml2` (17 CVEs) | `brain1_universal_brain2` | 17,443.0 | 8,670.4 | 7/17 | 2: `XML017` (3/3), `XML009` (1/3) |

* **Rich-corpus observation:** Across all 24 runs (`rc=0`), NeuroFuzz reached 13 distinct Magma CVEs and triggered **5 distinct forward-ported CVEs** (`PNG003`, `PNG006`, `PNG007`, `XML009`, `XML017`). On `libpng`, Brain 1 sustained a **95.7% saliency cache hit rate**, increased deep reach into `PNG001`/`PNG005`/`PNG007` by **50%–65%**, and triggered `PNG007` (untriggered by `havoc_only`). Because the strict zero-edge timer never tripped on pre-seeded corpora during 2-minute runs, `v2.1.0` introduced windowed plateau triggering (`--plateau-edges`) evaluated in the cold-start wave below.
* **Cold-start plateau wave (`bench_coldstart_summary.json`):** *Pending final T4 run import before `v2.1.0` tag.*

### 2. Live CVE Proof & v2.0 Ablations

* **`CVE-2019-1010239` (`cJSON v1.7.8`):** All arms reproduced `SIGSEGV` in `< 17s`, with `ddmin` minimizing raw PoCs down to **3–4 bytes**.
* **v2.0 M2A Saliency Cache & Cost-Aware UCB1 Ablation (5 seeds × 1 min):** Recovered `Neural+UCB1` throughput **2.69x** (`38,911.4` → `104,713.5` execs/s at `99.5%–99.7%` cache hits) and eliminated Havoc starvation (`p = 0.7302`).

| `CVE-2019-1010239` 3-Arm Spot Run | v1.0 vs. v2-M2A Ablation |
| :---: | :---: |
| ![CVE-2019-1010239 3-Arm](docs/assets/cve_spot_3arm.png) | ![v2 M2A Ablation](docs/assets/v2_m2a_ablation.png) |

Full CVE tables and v2.0.1 synchronous vs. async Brain 2 diagnostics are documented in [`docs/CVE_BENCHMARKS.md`](docs/CVE_BENCHMARKS.md).

### 3. v1.0 Phase 5 AFL++ Persistent-Mode Comparison (3 Seeds × 30 Min)

Generated by [`modal_jobs/analyze_results.py`](modal_jobs/analyze_results.py) from Modal run `ap-uXxcJxB0FKFyvb7SByYKVu` (18 parallel 2-vCPU trials across vendored `cJSON`, `zlib v1.4`, and `libpng v1.6.59`):

| Target | Fuzzer | Trials | Median Final Edges | Mean Final Edges | 95% CI (Edges) | Median Execs/s |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `cjson` | `neurofuzz` | 3 | 267.0 | 237.7 | ±57.5 | 26,493.5 |
| `cjson` | `aflpp` | 3 | 165.0 | 165.0 | ±0.0 | 13,238.5 |
| `libpng` | `neurofuzz` | 3 | 355.0 | 355.3 | ±2.8 | 26,195.0 |
| `libpng` | `aflpp` | 3 | 379.0 | 378.7 | ±0.7 | 11,785.8 |
| `zlib` | `neurofuzz` | 3 | 304.0 | 303.7 | ±1.7 | 26,693.0 |
| `zlib` | `aflpp` | 3 | 323.0 | 324.3 | ±2.6 | 11,779.3 |

| `cJSON` | `zlib` | `libpng` |
| :---: | :---: | :---: |
| ![cJSON Coverage](docs/assets/coverage_cjson.png) | ![zlib Coverage](docs/assets/coverage_zlib.png) | ![libpng Coverage](docs/assets/coverage_libpng.png) |

---

## Known Limitations & Design Tradeoffs

* **Per-target Brain 1 onboarding:** `reflex.onnx` maps bytes directly to a compiled binary's `trace-pc-guard` IDs, so each new target binary requires a short warm-up and training pass.
* **Large-corpus saliency cache pressure:** On targets whose corpus grows to several thousand seeds in minutes (e.g., `libxml2` at ~4,000 seeds / 12.5k active edges), saliency cache hit rate drops from `~96%` to `~47%`, trading ~9%–10% exec/s against pure Havoc in short runs.
* **Brain 2 GPU warm-up & binary formats:** On Tesla T4 (`sm_75`), `llama-server` incurs a one-time ~85–95 s CUDA PTX JIT compile on its first request before settling to `~105–120 tok/s` (`2.3–3.7 s` per 512-token Strategist call). On unseen binary formats outside its 8 training families, Brain 2 can emit mixed syntax tokens; schema validation and strict hex decoding filter malformed outputs safely.

---

## Testing & Verification

```bash
# Rust, NASM, C++20, and CLI end-to-end integration tests
cd rust_core
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test -j 2

# Python ML, ONNX export, Strategist, and DuckDB analytics tests
cd ../py_ml
source .venv/bin/activate
pytest -v
deactivate
```

Continuous integration runs both `rust-native-ci` and `python-ml-ci` on `ubuntu-24.04` via [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

---

## Security & Offline Guarantee

* **100% Offline by Default:** The compiled `neurofuzz` binary makes **zero network syscalls** and sends **zero telemetry** (verified with `strace -e trace=network`). Local `llama-server` integration binds exclusively to `127.0.0.1`; Modal scripts in [`modal_jobs/`](modal_jobs/train_reflex.py) are strictly opt-in.
* **Strict Memory & FFI Safety:** All `unsafe` Rust code is confined to [`rust_core/src/ffi.rs`](rust_core/src/ffi.rs); C++ ONNX exceptions are trapped before crossing `extern "C"`; inputs are clamped at `65,536` bytes with `setitimer`/`SIGALRM` timeouts and a `64 MiB` corpus RAM cap.
* **Authorized Defensive QA Only:** NeuroFuzz is intended solely for defensive fuzzing and reliability testing of authorized software targets.

Full verification evidence is documented in [`docs/SECURITY_AUDIT.md`](docs/SECURITY_AUDIT.md), and vulnerability disclosure guidelines are in [`SECURITY.md`](SECURITY.md).

---

## License

Contributions are welcome—see [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).

Licensed under the **Apache License 2.0** — see [`LICENSE`](LICENSE) for details. Release history is tracked in [`CHANGELOG.md`](CHANGELOG.md).
