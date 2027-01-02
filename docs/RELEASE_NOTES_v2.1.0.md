# NeuroFuzz v2.1.0 — Async Universal Brain 2 & HexHive Magma v1.3 Validation

`v2.1.0` removes the synchronous Brain 2 hot-loop bottleneck identified in `v2.0.1`, introduces a universal 8-family quantized Brain 2 Strategist (`Q4_K_M` GGUF), adds windowed coverage-plateau triggering, and validates NeuroFuzz end-to-end on **HexHive Magma v1.3** (`libpng` and `libxml2`).

## Highlights

* **Asynchronous Brain 2 Strategist (`rust_core/src/strategist.rs`):** Dispatches local Strategist inference on a background thread and polls results non-blockingly so native forkserver throughput stays unaffected during LLM generation.
* **Windowed Coverage-Plateau Triggering (`--plateau-edges`):** Replaces strict zero-edge stall resets with `PlateauTracker`, firing Brain 2 whenever edge growth over `--stall-sec` drops below `--plateau-edges` (default `5`).
* **Universal Brain 2 Strategist (`v2.1.0`, `Q4_K_M` GGUF):** Fine-tuned from `Qwen/Qwen2.5-Coder-1.5B-Instruct` across 8 format families with persistent local `llama-server` HTTP inference (`--server-url`, `max_tokens=512`, `~2.3–3.7 s` per call on Tesla T4 after one-time CUDA PTX JIT warm-up).
* **HexHive Magma v1.3 Integration (`modal_jobs/eval_magma_v1_3.py`):** Links canary-patched `libpng` (7 CVEs) and `libxml2` (17 CVEs) via `NEUROFUZZ_TARGET=external` + `NEUROFUZZ_HARNESS_API=libfuzzer` with `MAP_SHARED` per-CVE reach/trigger counters.

## Benchmark Summary

### Rich-Corpus Magma v1.3 Wave (24 Runs: 4 Arms × 3 Seeds × 2.0 Min)
* **All `24/24` runs exited cleanly (`rc=0`)**, reaching **13 distinct CVEs** and triggering **5 distinct forward-ported CVEs** (`PNG003`, `PNG006`, `PNG007`, `XML009`, `XML017`).
* **`libpng`:** `15.6k–16.5k execs/s`, `6/7` CVEs reached; Brain 1 sustained a **95.7% saliency cache hit rate**, increased deep reach on `PNG001`/`PNG005`/`PNG007` by **50%–65%**, and triggered **`PNG007`** (untriggered by `havoc_only`).
* **`libxml2`:** `8.6k–9.7k execs/s`, `7/17` CVEs reached, `XML009` and `XML017` triggered.

### Cold-Start Minimal-Seed Plateau Wave
* _TODO before publishing: paste verified edge/CVE/Brain-2 injection summary from `/eval/magma_v1_3/bench_coldstart_summary.json`._

## Release Artifacts & Integrity

| Artifact | Purpose | SHA-256 |
| :--- | :--- | :--- |
| `neurofuzz-strategist-universal-v2.1.0-q4_k_m.gguf` | Universal Brain 2 Strategist (`Q4_K_M`, 940.4 MiB) | `d8237c94763161cc71f5f86a53f57638e9fdca955a3d1f3fb50eb289e1ed2f10` |
| `neurofuzz-strategist-universal-v2.1.0-q4_k_m.gguf.sha256` | Release checksum file | — |
| `manifest.json` | Offline manifest verified via `neurofuzz update --verify-manifest` | — |

Verify locally before use:
```bash
sha256sum -c neurofuzz-strategist-universal-v2.1.0-q4_k_m.gguf.sha256
./rust_core/target/release/neurofuzz update --verify-manifest manifest.json
```

## Model License & Attribution

`neurofuzz-strategist-universal-v2.1.0-q4_k_m.gguf` is a derivative work of [`Qwen/Qwen2.5-Coder-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) (Copyright 2024 Alibaba Cloud, licensed under the **Apache License 2.0**), modified via 4-bit QLoRA fine-tuning on NeuroFuzz's 8-family synthetic fuzzing dataset, merged, and quantized to `Q4_K_M` GGUF. See [`LICENSE`](../LICENSE) and [`NOTICE`](../NOTICE) for full terms and attribution.

**Full Changelog:** https://github.com/KrishnenduOfficial/neurofuzz/compare/v2.0.1...v2.1.0
