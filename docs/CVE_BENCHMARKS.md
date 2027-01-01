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

## 6. Combined 4-Arm Evaluation (`cJSON` + `CVE-2019-1010239`, Modal 8 vCPU)

Evaluated across 3 seeds (`42, 43, 44`) using the quantized `Q4_K_M` Brain 2 GGUF (`934.69 MiB`, SHA-256 `666adaded0d6b27289b8a5053345c5bb9b3280e5d865b362e5ea04ba081b70bc`):

- **Standalone Brain 2 (5 stall contexts):**
  - `heuristic`: `100%` valid JSON, `7.0` mean tokens (`2.0` novel vs. `cjson.dict`), `69.5 ms` median latency.
  - `trained_qlora_gguf`: `60%` (`3/5`) direct GGUF JSON (`2/5` truncated at `-n 140` -> fallback), `6.8` mean tokens, **`3.8` novel vs. `cjson.dict` (`+90%`)**, `40.0 s` median CPU latency.
- **Patched `cJSON` (3 seeds x `1.5 min`, `stall_sec=10`):**
  - `havoc_only`: `1,128` median edges, `63,869.6` execs/s, `560` corpus seeds.
  - `brain1_reflex`: `1,114` median edges, `62,701.1` execs/s, `543` corpus seeds, `99.38%` saliency cache hit rate.
  - `brain1_heuristic`: **`1,129`** median edges, `62,042.0` execs/s, **`581`** corpus seeds, `99.33%` cache hit rate, `3` strategist calls.
  - `brain1_trained_brain2`: `1,110` median edges, `26,158.5` execs/s (`-59%` from synchronous CPU LLM calls), `553` corpus seeds, `99.13%` cache hit rate, `2` strategist calls (`0` direct / `2` fallbacks).
- **`CVE-2019-1010239` (`cJSON v1.7.8`, 3 seeds x `21s`):** All 4 arms triggered **`3 / 3` unique `SIGSEGV` crashes**.
- **Engineering takeaway for `v2.1.0`:** Synchronous CPU GGUF inference trades too much hot-loop throughput (`-59%` execs/s); Brain 2 will move to an asynchronous background worker for the multi-CVE Magma benchmark wave.
