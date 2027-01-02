# NeuroFuzz

[![NeuroFuzz CI](https://github.com/KrishnenduOfficial/neurofuzz/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/KrishnenduOfficial/neurofuzz/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/KrishnenduOfficial/neurofuzz?label=release&color=blue)](https://github.com/KrishnenduOfficial/neurofuzz/releases/latest)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Offline-First](https://img.shields.io/badge/Network-0_Syscalls_(Offline)-2ea44f)](docs/SECURITY_AUDIT.md)
[![Platform](https://img.shields.io/badge/Platform-Linux_x86__64_%7C_WSL2-informational)](#step-2-install-prerequisites-linux--wsl2-or-docker)
[![Docker](https://img.shields.io/badge/Docker-Multi--Stage_Ready-2496ED?logo=docker&logoColor=white)](Dockerfile)

![Rust](https://img.shields.io/badge/Rust-1.101.0-000000?logo=rust&logoColor=white)
![C++20](https://img.shields.io/badge/C%2B%2B-20_(Clang)-00599C?logo=cplusplus&logoColor=white)
![NASM](https://img.shields.io/badge/x86__64_NASM-AVX2_%7C_RDTSCP-4B5563)
![ONNX Runtime](https://img.shields.io/badge/Brain_1-reflex.onnx_(ORT_1.32.0)-005CED?logo=onnx&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16-EE4C2C?logo=pytorch&logoColor=white)
![Qwen2.5-Coder](https://img.shields.io/badge/Brain_2-Qwen2.5--Coder--1.5B_Q4__K__M-6F42C1)
![llama.cpp](https://img.shields.io/badge/llama.cpp-Async_GGUF_Server-374151)
![Sanitizers](https://img.shields.io/badge/Sanitizers-ASan_%7C_UBSan_%7C_libFuzzer-D97706)
![Magma](https://img.shields.io/badge/Benchmarks-HexHive_Magma_v1.3-DC2626)
![DuckDB](https://img.shields.io/badge/DuckDB-Analytics-FFF000?logo=duckdb&logoColor=black)
![Modal](https://img.shields.io/badge/Modal-T4_%2F_L4_GPU-10B981)

Offline-first, polyglot, dual-brain coverage-guided fuzzer for defensive QA on open-source C/C++ libraries.

NeuroFuzz combines a native **x86_64 NASM + C++20 + Rust** persistent Linux forkserver engine (with static ASan/UBSan and `LLVMFuzzerTestOneInput` support) with two distinct neural guidance layers:

* **Brain 1 — `reflex.onnx` (The Reflex):** A per-target PyTorch 1D-CNN surrogate compiled into a self-contained ONNX opset-17 graph that outputs **both edge predictions and analytical input gradients (`dY/dX`)** directly inside C++ ONNX Runtime (`< 5 ms` on CPU, zero Python/PyTorch at fuzz time), scheduled against a 13-op dictionary-aware Havoc mutator via a **cost-aware UCB1 Bandit**.
* **Brain 2 — Universal Strategist (`v2.1.0` GGUF):** A quantized `Q4_K_M` fine-tune of Apache-2.0 `Qwen/Qwen2.5-Coder-1.5B-Instruct` trained across 8 input-format families, dispatched **asynchronously off the fuzzing hot loop** on windowed coverage plateaus (`--stall-sec`, `--plateau-edges`) via a local `llama-server` or zero-dependency offline heuristic fallback to inject structural seeds and dynamic dictionary tokens.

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
| C++20 Engine & Targets (cpp_engine/)|  | Brain 1: reflex.onnx Engine   |  | Brain 2: Offline Strategist   |
| forkserver.cpp (POSIX shm, ASan/    |  | onnx_saliency.cpp (CPU ORT)   |  | strategist_infer.py           |
| UBSan) & target_runner.cpp (inproc) |  | Analytical dY/dX in ONNX ->   |  | Local llama-server (GGUF,     |
| LLVM trace-pc-guard + libFuzzer shim|  | Per-seed cached Top-32 bytes  |  | CUDA/CPU) or offline fallback |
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
* **C++20 (`cpp_engine/`, `targets/`):** Persistent Linux forkserver (`--mode forkserver`) with static ASan/UBSan crash log capture, fast in-process mode (`--mode inproc`), `setitimer`/`SIGALRM` timeouts, `-fsanitize-coverage=trace-pc-guard`, `LLVMFuzzerTestOneInput` shim, and native ONNX Runtime C++ saliency inference.
* **Rust (`rust_core/`):** Memory-safe CLI (`warmup`, `fuzz`, `triage`, `repro`, `minimize`, `update`), 64 MiB energy-weighted corpus with per-seed saliency caching, 13-op dictionary-aware Havoc & saliency mutators, cost-aware UCB1 Bandit, windowed `PlateauTracker` async Strategist bridge (with Unix process-group cancellation), crash deduplication, and 5-second CSV telemetry; all `unsafe` Rust code is strictly isolated in [`rust_core/src/ffi.rs`](rust_core/src/ffi.rs).
* **Python (`py_ml/`, `modal_jobs/`):** Brain 1 preprocessing/training/ONNX export, Brain 2 universal 8-family QLoRA dataset/training/GGUF inference, detached Modal T4/L4 GPU runners, and DuckDB/Matplotlib analytics.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/SPEC.md`](docs/SPEC.md), and [`docs/V2_AUDIT.md`](docs/V2_AUDIT.md) for deep architectural notes.

---

## How `reflex.onnx` (Brain 1) Works

`reflex.onnx` is the fast-path neural engine that runs directly inside the native binary without ever spawning Python:

1. **Per-Target Coverage Surrogate (`py_ml/src/model.py`):** During `neurofuzz warmup`, NeuroFuzz records `(input_NNNNNN.bin, bitmap_NNNNNN.bin)` pairs where each input expanded coverage in the target's 65,536-byte `trace-pc-guard` bitmap. `ReflexSurrogate`—a 3-layer dilated residual 1D-CNN with coarse/mean/max pooling—learns which byte positions control which active coverage edges.
2. **Analytical Gradient Export (`py_ml/src/export_onnx.py`):** Instead of only exporting forward logits, the exporter compiles the **exact analytical backward pass (`dY/dX`)** directly into a standard opset-17 ONNX graph (verified to `atol=1e-4` against PyTorch autograd). At fuzz time, C++ ONNX Runtime computes byte-level gradient magnitudes and mutation directions (`+1` / `-1`) in a single CPU inference call (`~3.48 ms` mean latency).
3. **In-Bounds Saliency & Per-Seed Caching (`cpp_engine/src/onnx_saliency.cpp`, `rust_core/src/corpus.rs`):** Saliency ranking is strictly clamped to `0..min(input_len, 1024)` so padding bytes never crowd out real seed offsets. Because corpus seeds are immutable, top-32 `NfSaliencyDirective` entries are computed **once per seed and cached**, achieving **95.7%–99.7% cache hit rates** and recovering **2.69x** throughput over uncached inference.
4. **Cost-Aware UCB1 Scheduling (`rust_core/src/bandit.rs`):** Every batch accounts for both execution cycles and ONNX inference cycles via `RDTSCP`. When Havoc finds cheap edges quickly, UCB1 favors Havoc; when Havoc slows down on tight checksum/header checks, UCB1 shifts pulls to `reflex.onnx` saliency mutations.
5. **Why `reflex.onnx` is Per-Target:** Coverage guard IDs are assigned when a C/C++ target is compiled, so each target binary gets its own compact `reflex.onnx` (`~8 MB` for `cJSON`, up to `64 MB` for 12.5k-edge `libxml2`). By contrast, Brain 2 (`GGUF`) operates purely on input syntax/hex and works universally across targets.

---

## End-to-End Usage Guide (Download to Execution)

### Step 1: Download NeuroFuzz (and Optional Pre-Trained Brain 2 GGUF)

Clone the repository:
```bash
git clone https://github.com/KrishnenduOfficial/neurofuzz.git
cd neurofuzz
```

*(Optional — only needed if you want LLM-backed Brain 2 instead of the built-in zero-dependency offline heuristic strategist)*: Download the universal `Q4_K_M` GGUF and integrity files from the [GitHub Release page](https://github.com/KrishnenduOfficial/neurofuzz/releases/latest) into `models/universal/`, then verify the SHA-256 digest before use:

```bash
mkdir -p models/universal
cd models/universal
# After downloading the release assets into models/universal/:
sha256sum -c neurofuzz-strategist-universal-v2.1.0-q4_k_m.gguf.sha256
cd ../..
```

### Step 2: Install Prerequisites (Linux / WSL2 or Docker)

#### Option A: Native Ubuntu 24.04 / WSL2 x86_64 Setup
Tested within an 8 GB RAM host budget (`-j 2` build parallelism):

```bash
# 1. System build tools
sudo apt-get update
sudo apt-get install -y nasm clang cmake build-essential curl ca-certificates python3-venv pkg-config

# 2. Rust toolchain (rust-toolchain.toml pins 1.101.0)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"

# 3. ONNX Runtime C++ SDK v1.32.0 (Linux x64) for native reflex.onnx execution
ORT_VER="1.32.0"
mkdir -p "$HOME/.local/opt"
curl -fsSL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/onnxruntime-linux-x64-${ORT_VER}.tgz" -o /tmp/ort.tgz
tar -xzf /tmp/ort.tgz -C "$HOME/.local/opt"
rm -f /tmp/ort.tgz
export ORT_ROOT="$HOME/.local/opt/onnxruntime-linux-x64-${ORT_VER}"
echo 'export ORT_ROOT="$HOME/.local/opt/onnxruntime-linux-x64-1.32.0"' >> ~/.bashrc

# 4. Python ML & analytics virtual environment
python3 -m venv py_ml/.venv
source py_ml/.venv/bin/activate
pip install --upgrade pip
pip install -r py_ml/requirements.txt -r modal_jobs/requirements.txt
deactivate
```

#### Option B: Reproducible Docker Container
```bash
docker build -t neurofuzz:v2.1.0 .
docker run --rm -it neurofuzz:v2.1.0 --help
```

### Step 3: Build a Fuzzing Target Binary

#### Built-in Vendored Targets (`cjson`, `zlib`, `libpng`)
Select `NEUROFUZZ_TARGET` and `NEUROFUZZ_SANITIZER` (`none`, `asan`, `ubsan`, `asan+ubsan`):

```bash
cd rust_core
NEUROFUZZ_TARGET=cjson NEUROFUZZ_SANITIZER=asan cargo build --release -j 2
cd ..
```

#### Any External `LLVMFuzzerTestOneInput` C/C++ Target (OSS-Fuzz / Magma)
```bash
cd rust_core
NEUROFUZZ_TARGET=external \
NEUROFUZZ_HARNESS_API=libfuzzer \
NEUROFUZZ_SANITIZER=asan \
NEUROFUZZ_EXTERNAL_SOURCES="/path/to/fuzz_driver.cc" \
NEUROFUZZ_EXTERNAL_INCLUDES="/path/to/include" \
NEUROFUZZ_EXTERNAL_LIBS="/path/to/libtarget.a -lz" \
  cargo build --release -j 2
cd ..
```

### Step 4: Harvest Warm-Up Coverage Pairs (No AI Required)

Collect coverage-expanding `(input, bitmap)` pairs for your compiled target:

```bash
./rust_core/target/release/neurofuzz warmup \
  --seeds targets/cjson/seeds \
  --dict targets/cjson/cjson.dict \
  --out warmup_data/cjson \
  --minutes 5 \
  --seed 42 \
  --mode forkserver
```

### Step 5: Build `reflex.onnx` & Benchmark CPU Saliency Latency

Generate your target-specific `reflex.onnx` locally on CPU (see [Training & Fine-Tuning Further](#training--fine-tuning-neurofuzz-further) for Modal T4 GPU offloading):

```bash
source py_ml/.venv/bin/activate
PYTHONPATH=py_ml:py_ml/src python3 py_ml/src/preprocess.py \
  --input-dir warmup_data/cjson \
  --out-dir models/cjson/prep \
  --seed 42

PYTHONPATH=py_ml:py_ml/src python3 py_ml/src/train.py \
  --dataset models/cjson/prep/dataset.npz \
  --out-dir models/cjson/train \
  --epochs 15 \
  --seed 42

PYTHONPATH=py_ml:py_ml/src python3 py_ml/src/export_onnx.py \
  --weights models/cjson/train/reflex_weights.pt \
  --out models/cjson/reflex.onnx \
  --edge-map models/cjson/prep/edge_map.json \
  --max-size-mb 64
deactivate

# Verify native C++ ONNX Runtime latency (typically < 5 ms per uncached seed)
./rust_core/target/release/neurofuzz fuzz \
  --seeds targets/cjson/seeds \
  --model models/cjson/reflex.onnx \
  --crashes crashes/cjson \
  --minutes 1 \
  --bench-saliency 100
```

### Step 6: Execute Fuzzing (Choose Your Mode)

#### Mode A — Full Dual-Brain (`reflex.onnx` + Async Universal Brain 2 GGUF)
First, start a local `llama-server` (binds strictly to `127.0.0.1`; use `-ngl 99` on GPU or `-ngl 0` on CPU):
```bash
llama-server -m models/universal/neurofuzz-strategist-universal-v2.1.0-q4_k_m.gguf \
  --host 127.0.0.1 --port 8092 -ngl 99 -c 2048 -t 4 --parallel 1
```

Then launch NeuroFuzz with windowed plateau triggering (`--stall-sec 15 --plateau-edges 10`):
```bash
./rust_core/target/release/neurofuzz fuzz \
  --seeds targets/cjson/seeds \
  --model models/cjson/reflex.onnx \
  --dict targets/cjson/cjson.dict \
  --crashes crashes/cjson \
  --mode forkserver \
  --minutes 10 \
  --seed 42 \
  --target-name cjson \
  --stall-sec 15 \
  --plateau-edges 10 \
  --telemetry-csv telemetry_cjson.csv \
  --strategist-cmd "py_ml/.venv/bin/python3 py_ml/src/strategist_infer.py --context {context} --out {out} --server-url http://127.0.0.1:8092 --max-tokens 512 --timeout 60"
```

#### Mode B — Zero-GPU 100% Offline (`reflex.onnx` + Offline Heuristic Strategist)
Omit `--server-url` to use the fast deterministic offline strategist (zero LLM download or GPU required):
```bash
./rust_core/target/release/neurofuzz fuzz \
  --seeds targets/cjson/seeds \
  --model models/cjson/reflex.onnx \
  --dict targets/cjson/cjson.dict \
  --crashes crashes/cjson \
  --mode forkserver \
  --minutes 10 \
  --seed 42 \
  --target-name cjson \
  --stall-sec 15 \
  --plateau-edges 10 \
  --strategist-cmd "py_ml/.venv/bin/python3 py_ml/src/strategist_infer.py --context {context} --out {out}"
```

#### Mode C — Pure Havoc Baseline (For Ablation Benchmarks)
```bash
NEUROFUZZ_HAVOC_ONLY=1 ./rust_core/target/release/neurofuzz fuzz \
  --seeds targets/cjson/seeds \
  --model models/cjson/reflex.onnx \
  --crashes crashes/cjson \
  --mode forkserver \
  --minutes 10 \
  --seed 42
```

### Step 7: Triage, Replay & Minimize Crashes

```bash
# Print deduplicated crash summary table (signal, hash, sanitizer log)
./rust_core/target/release/neurofuzz triage --crashes crashes/cjson

# Deterministically reproduce a crash (exits non-zero if --expect-crash fails)
./rust_core/target/release/neurofuzz repro --input crashes/cjson/<hash>.bin --expect-crash

# Delta-debug (ddmin) a crashing PoC down to minimal bytes
./rust_core/target/release/neurofuzz minimize --input crashes/cjson/<hash>.bin --out /tmp/min_poc.bin

# Verify SHA-256 integrity of a local Brain 2 manifest offline
./rust_core/target/release/neurofuzz update --verify-manifest models/universal/manifest.json
```

---

## Training & Fine-Tuning NeuroFuzz Further

### 1. Training Brain 1 (`reflex.onnx`) Further or on Custom Targets

To get stronger byte-saliency guidance on complex targets, increase warm-up diversity and train longer:

* **Harvest more diverse coverage pairs:** Run `neurofuzz warmup --minutes 20 --max-pairs 15000` (with a target `--dict` if available) so `preprocess.py` observes rare deep branches, not just shallow parser rejections.
* **Train locally or offload to Modal T4 GPU:**
  ```bash
  # Local CPU training (increase --epochs to 25-40 for larger datasets)
  PYTHONPATH=py_ml:py_ml/src py_ml/.venv/bin/python3 py_ml/src/train.py \
    --dataset models/<target>/prep/dataset.npz \
    --out-dir models/<target>/train \
    --epochs 30 \
    --seed 42

  # Or offload to Modal T4 GPU via neurofuzz-vol
  tar -czf /tmp/<target>.tar.gz -C warmup_data/<target> .
  py_ml/.venv/bin/modal volume put --force neurofuzz-vol /tmp/<target>.tar.gz /warmup_data/<target>.tar.gz
  py_ml/.venv/bin/modal run --detach modal_jobs/train_reflex.py --target <target>
  py_ml/.venv/bin/modal volume get --force neurofuzz-vol /models/<target>/reflex.onnx models/<target>/reflex.onnx
  ```
* **Large-target ONNX sizing:** Targets with >10k active edges (like `libxml2` at ~12.5k active edges) produce larger output heads in `reflex.onnx`. Raise `--max-size-mb 64` during `export_onnx.py` and confirm latency with `--bench-saliency 100`.
* **Verify gradient parity after architecture changes:** Run `(cd py_ml && .venv/bin/pytest -v tests/test_model_export.py)` to confirm the exported analytical `dY/dX` ONNX graph matches PyTorch autograd within `atol=1e-4`.

### 2. Fine-Tuning Brain 2 (The Strategist) on New Formats or Targets

Brain 2 is trained with 4-bit NF4 QLoRA on top of Apache-2.0 `Qwen/Qwen2.5-Coder-1.5B-Instruct` to emit strict JSON (`{"tokens": [...], "seeds_hex": [...]}`) from fuzzing stall contexts.

#### Path A: Single-Target Specialist Fine-Tune (From Your Own Warm-Up Corpus)
1. **Synthesize training pairs** from your target's coverage-expanding warm-up seeds and harness source:
   ```bash
   source py_ml/.venv/bin/activate
   mkdir -p datasets/strategist_mytarget
   PYTHONPATH=py_ml:py_ml/src python3 py_ml/src/strategist_dataset.py \
     --target mytarget \
     --inputs warmup_data/mytarget \
     --harness targets/mytarget/harness.cpp \
     --out datasets/strategist_mytarget/train.jsonl
   ```
2. **Run QLoRA adapter fine-tuning** (local CUDA GPU via `py_ml/src/train_strategist.py`, or on Modal via `modal_jobs/train_strategist.py`, which outputs a LoRA adapter bundle and `manifest.json`):
   ```bash
   # Dry-run schema + manifest check on CPU (no GPU needed)
   PYTHONPATH=py_ml:py_ml/src python3 py_ml/src/train_strategist.py \
     --target mytarget \
     --dataset datasets/strategist_mytarget/train.jsonl \
     --out-dir models/strategist_mytarget \
     --dry-run

   # Upload warm-up archive to neurofuzz-vol, then train the LoRA adapter on Modal GPU
   tar -czf /tmp/mytarget.tar.gz -C warmup_data/mytarget .
   py_ml/.venv/bin/modal volume put --force neurofuzz-vol /tmp/mytarget.tar.gz /warmup_data/mytarget.tar.gz
   py_ml/.venv/bin/modal run --detach modal_jobs/train_strategist.py --target mytarget
   ```

#### Path B: Extending the Universal Multi-Format Brain 2 Model
1. Add your new format family's staged stalled seeds, valid syntax tokens, and harness snippets to `_FAMILY_SPECS` and `TRAIN_FAMILIES` in [`py_ml/src/strategist_dataset.py`](py_ml/src/strategist_dataset.py). `build_universal_dataset()` automatically enforces **prompt-group-disjoint** train/validation splits and preserves unseen `HOLDOUT_FAMILIES`.
2. Run the unit guard to confirm family balance, clean non-noisy seeds, and zero train/val prompt leakage:
   ```bash
   (cd py_ml && .venv/bin/pytest -v tests/test_strategist.py)
   ```
3. Train, write the adapter `manifest.json`, merge LoRA weights, and quantize to `Q4_K_M` GGUF (+ `.sha256`) on Modal L4 GPU:
   ```bash
   # Blocking run by default; add `--detach` + `--spawn` to disconnect safely
   py_ml/.venv/bin/modal run --detach modal_jobs/train_universal_brain2.py \
     --version v2.2.0 \
     --examples-per-family 128 \
     --val-per-family 16 \
     --epochs 3 \
     --lr 1.5e-4 \
     --spawn
   ```
4. **Download, verify, serve, and validate the new GGUF offline** with strict inference (fails immediately instead of falling back to heuristic if JSON schema fails):
   ```bash
   # After the Modal job completes, pull the new GGUF + .sha256 from neurofuzz-vol
   mkdir -p models/universal/v2.2.0
   py_ml/.venv/bin/modal volume get --force neurofuzz-vol \
     /models/universal/strategist/v2.2.0/neurofuzz-strategist-universal-v2.2.0-q4_k_m.gguf \
     models/universal/v2.2.0/neurofuzz-strategist-universal-v2.2.0-q4_k_m.gguf
   py_ml/.venv/bin/modal volume get --force neurofuzz-vol \
     /models/universal/strategist/v2.2.0/neurofuzz-strategist-universal-v2.2.0-q4_k_m.gguf.sha256 \
     models/universal/v2.2.0/neurofuzz-strategist-universal-v2.2.0-q4_k_m.gguf.sha256
   (cd models/universal/v2.2.0 && sha256sum -c neurofuzz-strategist-universal-v2.2.0-q4_k_m.gguf.sha256)

   # Restart llama-server pointing at the new GGUF (use a separate terminal)
   llama-server -m models/universal/v2.2.0/neurofuzz-strategist-universal-v2.2.0-q4_k_m.gguf \
     --host 127.0.0.1 --port 8092 -ngl 99 -c 2048 -t 4 --parallel 1

   # Create a sample stall context and run strict GGUF validation
   printf '{"target":"cjson","stalled_corpus_samples_hex":["7b7d"],"harness_excerpt":"cJSON_Parse"}\n' > /tmp/sample_stall_ctx.json
   py_ml/.venv/bin/python3 py_ml/src/strategist_infer.py \
     --context /tmp/sample_stall_ctx.json \
     --out /tmp/sample_out.json \
     --server-url http://127.0.0.1:8092 \
     --strict-gguf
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

### 1. HexHive Magma v1.3 (`75d1ae7b`, `libpng` & `libxml2`)

Run on Modal T4 via [`modal_jobs/eval_magma_v1_3.py`](modal_jobs/eval_magma_v1_3.py) with real Magma `MAP_SHARED` canary telemetry (`NEUROFUZZ_TARGET=external`, `NEUROFUZZ_HARNESS_API=libfuzzer`, `NEUROFUZZ_SANITIZER=none`):

#### A. Cold-Start Minimal-Seed Plateau Wave (4 Arms × 3 Seeds × 2.5 Min, `--stall-sec 15 --plateau-edges 10`, No `--dict`)

| Target (Stub) | Arm | Mean Edges | Mean Execs/s | Strategist Calls (GGUF / FB) | Injected (Seeds / Toks) | CVEs Reached | CVEs Triggered |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `libpng` (`\x89PNG\r\n\x1a\n`) | `havoc_only` | 280.7 | **34,861.5** | 0 | 0 / 0 | 1/7 (`PNG006`) | 0 |
| `libpng` (`\x89PNG\r\n\x1a\n`) | `brain1_reflex` | 212.3 | 34,926.0 | 0 | 0 / 0 | 1/7 (`PNG006`) | 0 |
| `libpng` (`\x89PNG\r\n\x1a\n`) | `brain1_heuristic` | 837.0 (2.98x) | 32,049.3 | 10 (0 / 0) | 10 / 18 | 5/7 (`PNG001`, `003`, `005`–`007`) | **2**: `PNG003` (3/3), `PNG007` (1/3) |
| `libpng` (`\x89PNG\r\n\x1a\n`) | `brain1_universal_brain2` | **1,291.7 (4.60x)** | 32,509.6 | 6 (**5 / 1**) | **18 / 23** | **5/7** (`PNG001`, `003`–`006`) | 1: `PNG003` (1/3) |
| `libxml2` (`<a/>`) | `havoc_only` | **10,888.0** | **18,065.8** | 0 | 0 / 0 | 2/17 (`XML008`, `XML012`) | 0 |
| `libxml2` (`<a/>`) | `brain1_reflex` | 10,644.3 | 16,995.1 | 0 | 0 / 0 | 2/17 (`XML008`, `XML012`) | 0 |
| `libxml2` (`<a/>`) | `brain1_heuristic` | 9,970.3 | 17,337.1 | 0 | 0 / 0 | 2/17 (`XML008`, `XML012`) | 0 |
| `libxml2` (`<a/>`) | `brain1_universal_brain2` | 10,086.3 | 17,147.4 | 0 | 0 / 0 | 2/17 (`XML008`, `XML012`) | 0 |

* **Strict binary format breakthrough (`libpng`):** Async Universal Brain 2 delivered **4.60x mean edge coverage** (**7.93x** peak on seed `42` from a single direct GGUF call: `2,116` vs. `267` edges) and **5x CVE reach** (sole cold-start arm reaching `PNG004`), running at `105–116 tok/s` off the hot loop with only `-6.7%` exec/s delta (eliminating `v2.0.1`'s `-59%` synchronous stall).
* **Permissive text parser (`libxml2`):** Mutating `<a/>` sustained >10 new edges per `15 s` window throughout the 2.5-minute run (~10k–11k edges), so `PlateauTracker` did not trigger Brain 2 during this window.

#### B. Rich-Corpus Wave (4 Arms × 3 Seeds × 2.0 Min, Pre-Seeded Magma Corpora)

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

Across all 24 rich-corpus runs (`rc=0`), NeuroFuzz reached 13 distinct CVEs and triggered **5 distinct forward-ported CVEs** (`PNG003`, `PNG006`, `PNG007`, `XML009`, `XML017`). On `libpng`, Brain 1 (`reflex.onnx`) sustained a **95.7% saliency cache hit rate**, increased deep reach on `PNG001`/`PNG005`/`PNG007` by **50%–65%**, and triggered `PNG007` (untriggered by `havoc_only`).

### 2. Live CVE Proof & v2.0 Ablations

* **`CVE-2019-1010239` (`cJSON v1.7.8`):** All arms reproduced `SIGSEGV` in `< 17s`, with `ddmin` minimizing raw PoCs down to **3–4 bytes**.
* **v2.0 M2A `reflex.onnx` Cache & Cost-Aware UCB1 Ablation (5 seeds × 1 min):** Recovered `Neural+UCB1` throughput **2.69x** (`38,911.4` → `104,713.5` execs/s at `99.5%–99.7%` cache hits) and eliminated Havoc starvation (`p = 0.7302`).

| `CVE-2019-1010239` 3-Arm Spot Run | v1.0 vs. v2-M2A Ablation |
| :---: | :---: |
| ![CVE-2019-1010239 3-Arm](docs/assets/cve_spot_3arm.png) | ![v2 M2A Ablation](docs/assets/v2_m2a_ablation.png) |

Full CVE tables and v2.0.1 diagnostics are documented in [`docs/CVE_BENCHMARKS.md`](docs/CVE_BENCHMARKS.md).

### 3. v1.0 Phase 5 AFL++ Persistent-Mode Comparison (3 Seeds × 30 Min)

Generated by [`modal_jobs/analyze_results.py`](modal_jobs/analyze_results.py) from Modal run `ap-uXxcJxB0FKFyvb7SByYKVu`:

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

* **Per-target `reflex.onnx` onboarding:** Because `reflex.onnx` maps bytes to a specific compiled binary's `trace-pc-guard` IDs, each new binary requires a brief `warmup` + training pass.
* **Large-corpus saliency cache pressure:** On targets whose corpus expands to ~4,000 seeds within minutes (`libxml2`, ~12.5k active edges), per-seed saliency cache hit rate drops from `~96%` to `~47%`, trading ~9%–10% exec/s vs. pure Havoc over short runs.
* **Brain 2 GPU warm-up & unseen binary formats:** On Tesla T4 (`sm_75`), `llama-server` incurs a one-time ~85–95 s CUDA PTX JIT compile on its first request before running at `105–116 tok/s` (`2.1–3.8 s` per call). Strict schema validation and hex decoding safely reject malformed outputs on unseen binary formats.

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

* **100% Offline by Default:** The compiled `neurofuzz` binary makes **zero network syscalls** and sends **zero telemetry** (verified with `strace -e trace=network`). Local `llama-server` binds exclusively to `127.0.0.1`; Modal scripts in [`modal_jobs/`](modal_jobs/train_reflex.py) are strictly opt-in.
* **Strict Memory & FFI Safety:** All `unsafe` Rust code is isolated in [`rust_core/src/ffi.rs`](rust_core/src/ffi.rs); C++ ONNX exceptions are trapped before crossing `extern "C"`; inputs are clamped at `65,536` bytes with `setitimer`/`SIGALRM` timeouts and a `64 MiB` corpus RAM cap.
* **Authorized Defensive QA Only:** NeuroFuzz is intended solely for defensive fuzzing and reliability testing of authorized software targets.

Full verification evidence is in [`docs/SECURITY_AUDIT.md`](docs/SECURITY_AUDIT.md), and disclosure guidelines are in [`SECURITY.md`](SECURITY.md).

---

## License & Attribution

Contributions are welcome—see [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).

Licensed under the **Apache License 2.0** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) (including upstream `Qwen/Qwen2.5-Coder-1.5B-Instruct` Apache-2.0 attribution for Brain 2 derivative weights). Release history is tracked in [`CHANGELOG.md`](CHANGELOG.md).
