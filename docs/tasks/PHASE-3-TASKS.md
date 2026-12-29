# PHASE-3-TASKS.md — Brain 1 (The Reflex) Training, Evaluation, and ONNX Export

**Phase Goal:** Build the Python ML pipeline to preprocess Phase 2 warm-up `(input_bytes, edge_bitmap)` pairs, train the 2M–4M parameter 1D-CNN + 2-layer MLP surrogate model with class-weighted BCE loss, verify Macro-F1 and Accuracy gates, export a combined forward + input-gradient (`dY/dX`) ONNX model (`reflex.onnx`), and wire detached GPU training on Modal.

**Phase Exit Gate:**
- Training on the Phase 2 `cJSON` warm-up dataset completes in **under 5 minutes** on a Modal T4/L4 GPU.
- Validation metrics meet the SPEC gate: **Macro-F1 >= 0.55** and **Test Accuracy >= 90%**.
- Exported `reflex.onnx` is **under 20 MB** and passes `onnx.checker.check_model` plus numerical gradient verification against PyTorch autograd.

---

## P3-T1: Warm-Up Dataset Preprocessor and Unit Tests

- **ID:** `P3-T1`
- **Goal:** Implement `py_ml/src/preprocess.py` to load `(input_NNNNNN.bin, bitmap_NNNNNN.bin)` pairs, normalize raw bytes to fixed-length `float32` vectors (`1024` bytes in `[0.0, 1.0]`), filter the 65,536-slot bitmap down to active edges only, and save an 80/20 train/validation split (`dataset.npz`) plus `edge_map.json`.
- **Dependencies:** `P2-T4` (Phase 2 complete and CI green)
- **Files to Create or Edit:**
  - Create: `py_ml/src/preprocess.py`
  - Create: `py_ml/tests/test_preprocess.py`
  - Edit: `docs/PROGRESS.md`

### Exact Steps and Commands
1. Create `py_ml/src/preprocess.py` with a CLI (`argparse`) accepting `--input-dir`, `--out-dir`, `--input-len` (default `1024`), `--val-ratio` (default `0.2`), and `--seed` (default `42`):
   - Discover all matching `input_*.bin` and `bitmap_*.bin` pairs sorted by numeric suffix.
   - For each input file: truncate to `input_len` bytes or right-pad with `0`, convert to `float32`, and divide by `255.0`.
   - For each bitmap file: assert exact length `65536` bytes, convert non-zero bytes to `1` (`uint8`).
   - Identify `active_edges` = sorted column indices where at least one sample has value `1`.
   - Slice the label matrix `Y` to shape `[N, len(active_edges)]`.
   - Deterministically shuffle indices using `np.random.default_rng(seed)` and split into 80% train / 20% validation.
   - Save `dataset.npz` containing `X_train`, `X_val` (`float32`), `Y_train`, `Y_val` (`uint8`).
   - Save `edge_map.json` with schema: `{"input_len": 1024, "active_edges": [...], "num_active": K}`.
2. Create `py_ml/tests/test_preprocess.py` using `tmp_path` to generate 20 synthetic `(input, bitmap)` pairs and verify:
   - Output shapes match `X_train: (16, 1024)`, `X_val: (4, 1024)`, `Y_train: (16, K)`, `Y_val: (4, K)`.
   - All `X` values lie within `[0.0, 1.0]`.
   - All-zero bitmap columns are stripped and `edge_map.json` matches `K`.
   - Running twice with the same `--seed` produces bit-identical splits.
3. Run verification inside WSL2 Ubuntu:
   ```bash
   cd py_ml
   source .venv/bin/activate
   pytest -v tests/test_preprocess.py
   deactivate
   ```

### Inputs, Outputs, Edge Cases, and Error Handling
- **Inputs:** Directory containing `input_NNNNNN.bin` and `bitmap_NNNNNN.bin` pairs.
- **Outputs:** `dataset.npz` and `edge_map.json` in `--out-dir`.
- **Edge Cases & Error Handling:**
  - Raise `ValueError` if fewer than 10 valid pairs exist or if `len(active_edges) == 0`.
  - Raise `ValueError` if any `bitmap_*.bin` file is not exactly `65536` bytes.
  - Skip and log a warning if an `input_*.bin` file has no matching `bitmap_*.bin` counterpart.

### Tests and Pass Criteria
- `pytest -v tests/test_preprocess.py` passes all 4 assertions with exit code `0`.

### Git Commit Message
```text
feat(py_ml): add warm-up dataset preprocessor and unit tests
```

### Ready-to-Copy Prompt
```text
Read docs/PROGRESS.md, AGENTS.md, docs/ARCHITECTURE.md (Section 4), and docs/tasks/PHASE-3-TASKS.md (only subtask P3-T1).
Execute subtask P3-T1 inside WSL2 Ubuntu:
1. Create py_ml/src/preprocess.py to load (input, bitmap) pairs, normalize inputs to 1024 float32 values in [0.0, 1.0], filter active edges, and write dataset.npz (80/20 split) and edge_map.json.
2. Create py_ml/tests/test_preprocess.py covering shapes, normalization bounds, active-edge filtering, and deterministic seed splitting.
Do NOT implement PyTorch models or ONNX export yet.
Verify with: cd py_ml && source .venv/bin/activate && pytest -v tests/test_preprocess.py.
Update docs/PROGRESS.md to mark P3-T1 complete and set P3-T2 as the next task, then stop.
```

---

## P3-T2: Brain 1 Model (1D-CNN + 2-Layer MLP) and Class-Weighted BCE Training

- **ID:** `P3-T2`
- **Goal:** Implement the 2M–4M parameter 1D-CNN + 2-layer MLP surrogate model in `py_ml/src/model.py` and the training/evaluation loop in `py_ml/src/train.py` with class-weighted BCE loss and Accuracy, Micro-F1, and Macro-F1 reporting.
- **Dependencies:** `P3-T1`
- **Files to Create or Edit:**
  - Edit: `py_ml/requirements.txt` (add CPU-safe `torch` and `onnx`, `onnxruntime` — pin exact versions, `VERIFY`)
  - Create: `py_ml/src/model.py`
  - Create: `py_ml/src/train.py`
  - Create: `py_ml/tests/test_model_train.py`
  - Edit: `docs/PROGRESS.md`

### Exact Steps and Commands
1. Update `py_ml/requirements.txt` to include `torch`, `onnx`, and `onnxruntime` (`VERIFY` exact stable versions; note CPU wheel index URL for local WSL2 and CI to avoid 2GB CUDA downloads).
2. Create `py_ml/src/model.py` defining `ReflexSurrogate(nn.Module)`:
   - Input shape: `[B, 1024]` (`float32`), reshaped internally to `[B, 1, 1024]`.
   - 1D-CNN front-end: `Conv1d(1, 32, kernel_size=8, stride=4, padding=2)` -> `ReLU` -> `Conv1d(32, 64, kernel_size=4, stride=4, padding=0)` -> `ReLU` -> `Flatten` (produces `64 * 64 = 4096` features).
   - 2-layer MLP head: `Linear(4096, 512)` -> `ReLU` -> `Linear(512, num_active_edges)` (raw logits for `BCEWithLogitsLoss`).
   - Helper method `count_parameters() -> int` confirming total parameters stay in the ~2M–4M range for `num_active_edges` between `500` and `4000`.
3. Create `py_ml/src/train.py` with CLI flags (`--dataset`, `--out-dir`, `--epochs` default `50`, `--batch-size` default `64`, `--lr` default `1e-3`, `--seed` default `42`):
   - Compute per-edge `pos_weight = (num_neg / max(num_pos, 1))` clamped to `[1.0, 20.0]` so rare edges are not ignored.
   - Train with `nn.BCEWithLogitsLoss(pos_weight=pos_weight)` and `AdamW`.
   - After training, evaluate on `X_val, Y_val` using `sigmoid(logits) >= 0.5` and compute:
     - `test_accuracy`
     - `micro_f1` (`sklearn.metrics.f1_score(..., average="micro", zero_division=0)`)
     - `macro_f1` (`sklearn.metrics.f1_score(..., average="macro", zero_division=0)`)
   - Save best checkpoint (`reflex_weights.pt`) and `metrics.json` to `--out-dir`.
4. Create `py_ml/tests/test_model_train.py` running a 2-epoch CPU training pass on a tiny synthetic `dataset.npz` (32 samples, 16 active edges) and asserting:
   - `count_parameters()` is positive and within expected bounds.
   - `reflex_weights.pt` and `metrics.json` are written and contain `test_accuracy`, `micro_f1`, and `macro_f1`.
5. Run verification inside WSL2 Ubuntu:
   ```bash
   cd py_ml
   source .venv/bin/activate
   pytest -v tests/test_model_train.py
   deactivate
   ```

### Inputs, Outputs, Edge Cases, and Error Handling
- **Inputs:** `dataset.npz` from `P3-T1`.
- **Outputs:** `reflex_weights.pt` and `metrics.json`.
- **Edge Cases & Error Handling:**
  - Clamp `pos_weight` to `[1.0, 20.0]` to prevent `inf` or exploding gradients when an edge appears only once in `Y_train`.
  - Automatically select `cuda` if available (on Modal GPU) and fall back to `cpu` locally in WSL2.

### Tests and Pass Criteria
- `pytest -v tests/test_model_train.py` exits `0` in under 30 seconds on CPU.
- `metrics.json` contains valid float scores in `[0.0, 1.0]`.

### Git Commit Message
```text
feat(py_ml): implement 1D-CNN + MLP Reflex model and class-weighted BCE trainer
```

### Ready-to-Copy Prompt
```text
Read docs/PROGRESS.md, AGENTS.md, docs/DECISIONS.md (ADR-005), and docs/tasks/PHASE-3-TASKS.md (only subtask P3-T2).
Execute subtask P3-T2 inside WSL2 Ubuntu:
1. Update py_ml/requirements.txt with CPU-safe torch, onnx, and onnxruntime (marking unverified versions).
2. Create py_ml/src/model.py implementing ReflexSurrogate (1D-CNN + 2-layer MLP).
3. Create py_ml/src/train.py with clamped pos_weight BCEWithLogitsLoss, AdamW, and Accuracy/Micro-F1/Macro-F1 reporting to metrics.json.
4. Create py_ml/tests/test_model_train.py running a fast 2-epoch synthetic CPU test.
Do NOT implement ONNX export or Modal scripts yet.
Verify with: cd py_ml && source .venv/bin/activate && pytest -v tests/test_model_train.py.
Update docs/PROGRESS.md to mark P3-T2 complete and set P3-T3 as the next task, then stop.
```

---

## P3-T3: Combined Forward + Input-Gradient (`dY/dX`) ONNX Export and Verification

- **ID:** `P3-T3`
- **Goal:** Implement `py_ml/src/export_onnx.py` to export a single `reflex.onnx` graph that outputs both `edge_probs` and input-byte gradients (`input_grads`) so C++ ONNX Runtime can compute top-32 byte saliency natively without Python.
- **Dependencies:** `P3-T2`
- **Files to Create or Edit:**
  - Create: `py_ml/src/export_onnx.py`
  - Create: `py_ml/tests/test_model_export.py`
  - Edit: `docs/PROGRESS.md`

### Exact Steps and Commands
1. Create `py_ml/src/export_onnx.py` with a wrapper module `ReflexSaliencyExport(nn.Module)`:
   - Takes `input_bytes` (`float32[B, 1024]`).
   - Runs the forward pass to compute `edge_probs = torch.sigmoid(logits)`.
   - Computes the exact analytical input gradient `input_grads` of the summed edge probabilities with respect to `input_bytes` using differentiable ops (or `torch.autograd.grad(..., create_graph=False)` traced into ONNX ops — verify ONNX opset `17` compatibility with `onnxruntime` CPU).
   - Exports `reflex.onnx` with named inputs `["input_bytes"]`, named outputs `["edge_probs", "input_grads"]`, and dynamic batch axis `0`.
   - Runs `onnx.checker.check_model` immediately after export and asserts file size is under 20 MB.
2. Create `py_ml/tests/test_model_export.py` verifying:
   - Exported `reflex.onnx` passes `onnx.checker.check_model`.
   - Running `onnxruntime.InferenceSession` on a random `(2, 1024)` `float32` batch returns `edge_probs` of shape `(2, K)` and `input_grads` of shape `(2, 1024)`.
   - `input_grads` from ONNX Runtime matches PyTorch `autograd.grad` within `atol=1e-4`.
3. Run verification inside WSL2 Ubuntu:
   ```bash
   cd py_ml
   source .venv/bin/activate
   pytest -v tests/test_model_export.py
   deactivate
   ```

### Inputs, Outputs, Edge Cases, and Error Handling
- **Inputs:** Trained `reflex_weights.pt` and `edge_map.json`.
- **Outputs:** Verified `reflex.onnx` (< 20 MB).
- **Edge Cases & Error Handling:**
  - If `torch.onnx.export` fails to trace `torch.autograd.grad` directly under opset `17`, implement the explicit backward pass for the 2 Conv1d + 2 Linear + ReLU + Sigmoid layers using standard ONNX-compatible PyTorch tensor ops (`conv_transpose1d`, `matmul`, ReLU mask) so the exported graph is 100% deterministic and supported by ONNX Runtime C++.

### Tests and Pass Criteria
- `pytest -v tests/test_model_export.py` passes `onnx.checker.check_model`, shape checks, and numerical gradient parity (`atol=1e-4`) against PyTorch autograd.

### Git Commit Message
```text
feat(py_ml): export forward+gradient reflex.onnx and verify numerical parity
```

### Ready-to-Copy Prompt
```text
Read docs/PROGRESS.md, AGENTS.md, docs/ARCHITECTURE.md (Section 4), docs/DECISIONS.md (ADR-007), and docs/tasks/PHASE-3-TASKS.md (only subtask P3-T3).
Execute subtask P3-T3 inside WSL2 Ubuntu:
1. Create py_ml/src/export_onnx.py exporting reflex.onnx with inputs ["input_bytes"] and outputs ["edge_probs", "input_grads"].
2. Create py_ml/tests/test_model_export.py verifying onnx.checker.check_model, ONNX Runtime CPU execution, and numerical gradient parity (atol=1e-4) against PyTorch autograd.
Do NOT write Modal scripts or C++ ONNX code yet.
Verify with: cd py_ml && source .venv/bin/activate && pytest -v tests/test_model_export.py.
Update docs/PROGRESS.md to mark P3-T3 complete and set P3-T4 as the next task, then stop.
```

---

## P3-T4: Detached Modal GPU Training Job and Phase 3 Exit Gate Verification

- **ID:** `P3-T4`
- **Goal:** Create `modal_jobs/train_reflex.py` to run preprocessing, GPU training, and ONNX export on Modal backed by a persistent Modal Volume, execute it on the Phase 2 `cJSON` warm-up dataset, and verify all Phase 3 exit criteria.
- **Dependencies:** `P3-T3`
- **Files to Create or Edit:**
  - Create: `modal_jobs/requirements.txt`
  - Create: `modal_jobs/train_reflex.py`
  - Edit: `docs/PROGRESS.md`

### Exact Steps and Commands
1. Create `modal_jobs/requirements.txt` pinning `modal` (`VERIFY` latest stable version).
2. Create `modal_jobs/train_reflex.py`:
   - Define a Modal `Image` (`debian_slim`, Python `3.12`) installing `torch`, `numpy`, `scikit-learn`, `onnx`, `onnxruntime`.
   - Attach a persistent `modal.Volume.from_name("neurofuzz-vol", create_if_missing=True)` mounted at `/vol`.
   - Define `@app.function(gpu="T4", timeout=600, volumes={"/vol": vol})` running:
     1. `preprocess.py` on `/vol/warmup_data/<target>`
     2. `train.py` for 50 epochs on GPU
     3. `export_onnx.py` writing `/vol/models/<target>/reflex.onnx` and `/vol/models/<target>/edge_map.json`
     4. `vol.commit()`
   - Print final `test_accuracy`, `micro_f1`, `macro_f1`, training duration, and `reflex.onnx` file size in MB.
3. Upload the Phase 2 `cJSON` warm-up dataset to the Modal Volume and run the detached GPU job:
   ```bash
   modal volume put neurofuzz-vol warmup_data/cjson /warmup_data/cjson
   modal run --detach modal_jobs/train_reflex.py --target cjson
   ```
4. Download the trained artifacts back to your local WSL2 machine (ignored by `.gitignore`):
   ```bash
   mkdir -p models/cjson
   modal volume get neurofuzz-vol /models/cjson/reflex.onnx models/cjson/reflex.onnx
   modal volume get neurofuzz-vol /models/cjson/edge_map.json models/cjson/edge_map.json
   modal volume get neurofuzz-vol /models/cjson/metrics.json models/cjson/metrics.json
   cat models/cjson/metrics.json
   ls -lh models/cjson/reflex.onnx
   ```

### Inputs, Outputs, Edge Cases, and Error Handling
- **Inputs:** `/warmup_data/cjson` on Modal Volume.
- **Outputs:** `reflex.onnx`, `edge_map.json`, and `metrics.json` saved to Modal Volume and downloaded locally.
- **Edge Cases & Error Handling:**
  - Always use `modal run --detach` so closing the laptop lid or losing Wi-Fi does not abort the GPU job.
  - Always call `vol.commit()` before exiting the Modal function so artifacts persist on the Volume.
  - If `macro_f1 < 0.55`, inspect `metrics.json` and tune `pos_weight` clamp or collect more warm-up pairs before proceeding to Phase 4.

### Tests and Pass Criteria
- Modal T4 GPU training completes in **under 5 minutes**.
- `metrics.json` satisfies **Macro-F1 >= 0.55** and **Test Accuracy >= 90%**.
- `models/cjson/reflex.onnx` is **under 20 MB**.
- GitHub Actions CI remains 100% green after pushing.

### Git Commit Message
```text
feat(modal): add detached GPU training job for Brain 1 reflex model
```

### Ready-to-Copy Prompt
```text
Read docs/PROGRESS.md, AGENTS.md, docs/SPEC.md (Section 5), and docs/tasks/PHASE-3-TASKS.md (only subtask P3-T4).
Execute subtask P3-T4:
1. Create modal_jobs/requirements.txt and modal_jobs/train_reflex.py using a persistent Modal Volume ("neurofuzz-vol") and a T4 GPU function.
2. Verify Python syntax and existing py_ml tests (cd py_ml && source .venv/bin/activate && pytest -v).
3. Provide the exact modal volume put / modal run --detach / modal volume get commands for the user to run on their cJSON warm-up dataset.
Do NOT start Phase 4 C++ ONNX Runtime code yet.
Update docs/PROGRESS.md to mark P3-T4 and Phase 3 complete (or pending Modal run confirmation) and set Phase 4 (P4-T1) as the next task, then stop.
```