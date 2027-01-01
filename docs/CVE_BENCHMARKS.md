# NeuroFuzz v2.0 — CVE Benchmarks & Verification Report

This report separates **verified live measurements** from **pending 40-CVE campaign pins** so reviewers can audit every number directly.

## 1. Verified Live Proof: `CVE-2019-1010239` (`cJSON v1.7.8`, 3-Arm Spot Run)

![CVE-2019-1010239 3-Arm Spot Run](assets/cve_spot_3arm.png)

| Arm | Elapsed (s) | Execs | Corpus Seeds | ONNX Calls / Cache Hits | Crashes (`SIGSEGV`) | Raw PoC | `ddmin` PoC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `havoc_only` | 16.18 | 747,585 | 436 | 0 / 0 | 1 | 29 B | **3 B** (-89.7%) |
| `brain1_reflex` | 15.83 | 633,057 | 417 | 214 / 138 (64.5%) | 1 | 5 B | **3 B** (-40.0%) |
| `brain1_brain2_strategist` | 15.39 | **758,657** | 435 | 270 / 176 (65.2%) | 1 | 13 B | **4 B** (-69.2%) |

## 2. v1.0.0 vs. v2.0 Milestone 2A Ablation (`cJSON`, 5 Seeds × 1 Min)

![v1.0 vs v2-M2A Ablation](assets/v2_m2a_ablation.png)

- **Throughput recovery:** `Neural+UCB1` rose from `38,911.4` to `104,713.5` median execs/s (`2.69x`), with `99.5%–99.7%` saliency cache hits.
- **Starvation fix:** Exact two-sided Mann-Whitney U moved from `U = 6.0, p = 0.1667` (`-22.0` median delta) to `U = 10.5, p = 0.7302` (`+0.0` median delta) across 8-bit hit-count buckets.

## 3. Brain 2 (Strategist) QLoRA Fine-Tuning Path

- **Dataset synthesis:** `py_ml/src/strategist_dataset.py` builds chat-format JSONL (`tokens` + `seeds_hex`) from coverage-expanding seeds and harness excerpts.
- **QLoRA training:** `py_ml/src/train_strategist.py` and `modal_jobs/train_strategist.py` fine-tune `Qwen/Qwen2.5-Coder-1.5B-Instruct` with 4-bit NF4 QLoRA and emit a SHA-256 `manifest.json` verified via `neurofuzz update --verify-manifest`.
- **Offline stall inference:** `py_ml/src/strategist_infer.py` supports local `llama-cli` GGUF inference or deterministic offline fallback.

## 4. 40-CVE Suite Manifest (`benchmarks/cve_suite/manifest.json`)

![40-CVE Suite Composition](assets/cve_suite_buckets.png)

- **Status:** 40 entries scaffolded across 4 buckets (`parsers`: 12, `compression_images`: 10, `regex_crypto_query`: 10, `systems_media`: 8). Full multi-CVE trigger rates, ASan/UBSan `.log` traces, and minimized PoC SHA-256 digests will be appended once the remaining pinned harnesses complete their Modal/local runs.

## 5. Verified Brain 2 (`cjson`) Strategist Bundle (`v2.0.0`)

- **Base model:** `Qwen/Qwen2.5-Coder-1.5B-Instruct`
- **Artifacts verified (`neurofuzz update --verify-manifest`):** 6 files (`adapter_model.safetensors` 36 MB, `adapter_config.json`, `tokenizer.json` 11 MB, `tokenizer_config.json`, `chat_template.jinja`, `README.md`; total `47 MB`).
- **Offline schema & novelty check (`strategist_infer.py`):** `Schema valid: True`, `tokens=7`, `novel_vs_dict=2` relative to the 20 tokens in `targets/cjson/cjson.dict`.
- **Release hygiene:** Model weights remain outside Git and are distributed as a checksummed release tarball (`neurofuzz-strategist-cjson-v2.0.0.tar.gz` + `.sha256`).
