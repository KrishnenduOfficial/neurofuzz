# PHASE-4-TASKS.md — Native C++ ONNX Saliency and Rust UCB1 Bandit Scheduler

**Phase Goal:** Close the neural-guided fuzzing loop completely in native code (zero Python runtime dependency during fuzzing) by loading `reflex.onnx` in C++ via ONNX Runtime, extracting top-32 input-byte saliency directives, and scheduling Havoc vs. Neural-Guided mutations in Rust with a UCB1 Multi-Armed Bandit.

**Phase Exit Gate:**

* C++ ONNX Runtime computes top-32 byte saliency in **under 5 milliseconds per batch** on CPU inside WSL2 Ubuntu.
* Unit test confirms `rust_core::bandit` shifts mutation budget toward `Arm::NeuralSaliency` when `Arm::Havoc` experiences a simulated coverage stall.
* `neurofuzz fuzz` runs end-to-end on `cJSON` for 10 minutes with zero memory leaks and zero outbound network calls.

---

## P4-T1: ONNX Runtime C++ Integration and Native Top-32 Saliency Engine

* **ID:** `P4-T1`
* **Goal:** Pin the Linux x64 CPU ONNX Runtime C++ library in WSL2 and GitHub Actions CI, implement `cpp_engine/include/onnx_saliency.h` and `cpp_engine/src/onnx_saliency.cpp`, and link it into `rust_core/build.rs`.
* **Dependencies:** `P3-T4` (Phase 3 complete and `reflex.onnx` verified)
* **Files to Create or Edit:**
  * Create: `cpp_engine/include/onnx_saliency.h`
  * Create: `cpp_engine/src/onnx_saliency.cpp`
  * Edit: `rust_core/build.rs` (link `libonnxruntime.so` / include path via `ORT_ROOT` env var)
  * Edit: `.github/workflows/ci.yml` (download and cache pinned ONNX Runtime Linux x64 tarball in `rust-native-ci`)
  * Edit: `docs/PROGRESS.md`

### Exact Steps and Commands

1. Download and extract the pinned Linux x64 CPU ONNX Runtime release tarball inside WSL2 Ubuntu (pin exact `1.20.x` release tag, `VERIFY` latest stable tag on GitHub releases):

   ```bash
   mkdir -p ~/.local/opt
   # VERIFY exact ONNX Runtime version tag before running
   ORT_VER="1.20.1"
   curl -L "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/onnxruntime-linux-x64-${ORT_VER}.tgz" -o /tmp/ort.tgz
   tar -xzf /tmp/ort.tgz -C ~/.local/opt
   export ORT_ROOT="$HOME/.local/opt/onnxruntime-linux-x64-${ORT_VER}"
   ```

2. Create `cpp_engine/include/onnx_saliency.h` declaring the C++ `OnnxSaliencyEngine` class wrapping `Ort::Env`, `Ort::Session`, and `Ort::MemoryInfo`.
3. Create `cpp_engine/src/onnx_saliency.cpp` implementing the C-FFI functions declared in `cpp_engine/include/neurofuzz_ffi.h`:
   * `nf_onnx_load(const char* model_path)`: initializes a single-threaded CPU `Ort::Session` (`SetIntraOpNumThreads(1)` to avoid competing with the fuzzer loop) and loads `model_path`. Returns `0` on success, `-1` on failure.
   * `nf_onnx_top32_saliency(const uint8_t* input_data, size_t input_len, NfSaliencyDirective* out_directives)`:
     * Normalizes up to `1024` bytes of `input_data` into a `float32[1, 1024]` tensor (dividing by `255.0f`, right-padding with `0.0f`).
     * Runs `session->Run(...)` requesting output tensor `"input_grads"` (`float32[1, 1024]`).
     * Uses `std::partial_sort` over indices `0..1023` by `std::fabs(grad[i])` descending to pick the top `32` offsets.
     * Writes each offset and its sign (`grad[i] >= 0.0f ? +1 : -1`) into `out_directives[0..31]`.
     * Returns `32` on success, `-1` if no model is loaded or pointers are null.
   * `nf_onnx_unload()`: releases the `Ort::Session` cleanly.
4. Update `rust_core/build.rs`:
   * Read `ORT_ROOT` from environment (defaulting to `$HOME/.local/opt/onnxruntime-linux-x64-1.20.1`).
   * Compile `cpp_engine/src/onnx_saliency.cpp` with `-I$ORT_ROOT/include`.
   * Emit `cargo:rustc-link-search=native=$ORT_ROOT/lib`, `cargo:rustc-link-lib=dylib=onnxruntime`, and `cargo:rustc-link-arg=-Wl,-rpath,$ORT_ROOT/lib`.
5. Update `.github/workflows/ci.yml` (`rust-native-ci` job) to download and cache the same pinned ONNX Runtime tarball and export `ORT_ROOT` before running `cargo test`.
6. Verify inside WSL2 Ubuntu:

   ```bash
   cd rust_core
   cargo fmt --check
   cargo clippy --all-targets -- -D warnings
   cargo test -j 2
   ```

### Inputs, Outputs, Edge Cases, and Error Handling

* **Inputs:** File path to `reflex.onnx`, raw byte slice (`input_data`, `input_len`), and caller-allocated `NfSaliencyDirective[32]`.
* **Outputs:** Top-32 `NfSaliencyDirective` structs sorted by descending `|grad|`.
* **Edge Cases & Error Handling:**
  * Calling `nf_onnx_top32_saliency` before `nf_onnx_load` or with a null `out_directives` pointer must return `-1` without crashing.
  * Invalid or missing `model_path` must catch `Ort::Exception` inside C++ (never letting a C++ exception unwind across the `extern "C"` FFI boundary) and return `-1`.
  * `input_len == 0` must safely zero-fill the `1024`-float input buffer.

### Tests and Pass Criteria

* `cargo test -j 2` compiles, links `libonnxruntime`, and passes all existing tests.
* A C++ or Rust FFI test confirms `nf_onnx_load("/nonexistent.onnx")` returns `-1` cleanly without aborting.

### Git Commit Message

```
feat(cpp): integrate ONNX Runtime C++ API for native top-32 byte saliency
```

### Ready-to-Copy Prompt

```
Read docs/PROGRESS.md, AGENTS.md, docs/ARCHITECTURE.md (Section 5), and docs/tasks/PHASE-4-TASKS.md (only subtask P4-T1).
Execute subtask P4-T1 inside WSL2 Ubuntu:
1. Verify and pin the Linux x64 CPU ONNX Runtime C++ tarball in ~/.local/opt and export ORT_ROOT.
2. Create cpp_engine/include/onnx_saliency.h and cpp_engine/src/onnx_saliency.cpp implementing nf_onnx_load, nf_onnx_top32_saliency (catching all Ort::Exception internally), and nf_onnx_unload.
3. Update rust_core/build.rs and .github/workflows/ci.yml to link libonnxruntime using ORT_ROOT.
Do NOT implement the Rust gradient mutator or Bandit scheduler yet.
Verify with: cd rust_core && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test -j 2.
Update docs/PROGRESS.md to mark P4-T1 complete and set P4-T2 as the next task, then stop.
```

---

## P4-T2: Rust FFI Saliency Bindings and Gradient-Guided Byte Mutator

* **ID:** `P4-T2`
* **Goal:** Expose safe Rust wrappers for `nf_onnx_*` in `rust_core/src/ffi.rs` and add `mutate_with_saliency` to `rust_core/src/mutator.rs` to mutate only the top-32 sensitive byte offsets in their gradient directions.
* **Dependencies:** `P4-T1`
* **Files to Create or Edit:**
  * Edit: `rust_core/src/ffi.rs` (add `OnnxSaliencyHandle` safe RAII wrapper)
  * Edit: `rust_core/src/mutator.rs` (add `mutate_with_saliency` method and unit tests)
  * Edit: `docs/PROGRESS.md`

### Exact Steps and Commands

1. Update `rust_core/src/ffi.rs`:
   * Add `#[repr(C)] pub struct NfSaliencyDirective { pub byte_offset: u16, pub direction: i8, pub reserved: u8 }`.
   * Add `extern "C"` declarations for `nf_onnx_load`, `nf_onnx_top32_saliency`, and `nf_onnx_unload`.
   * Implement a safe RAII struct `OnnxSaliencyHandle`:
     * `OnnxSaliencyHandle::load(path: &Path) -> Result<Self, String>` converting `path` to `CString` and checking return code `== 0`.
     * `pub fn top32_saliency(&self, input: &[u8]) -> Result<[NfSaliencyDirective; 32], String>`.
     * `impl Drop for OnnxSaliencyHandle` calling `nf_onnx_unload()`.
2. Update `rust_core/src/mutator.rs`:
   * Add `pub fn mutate_with_saliency(&mut self, seed: &[u8], directives: &[NfSaliencyDirective; 32]) -> Vec<u8>`:
     * Clones `seed` into `out`.
     * Selects a random subset of `1..=8` directives from `directives` using the deterministic `StdRng`.
     * For each chosen directive where `(directive.byte_offset as usize) < out.len()`:
       * Picks a step size in `1..=32` (or `1` for fine nudging) and applies `wrapping_add(step)` if `direction > 0` or `wrapping_sub(step)` if `direction < 0`.
     * Enforces `1 <= out.len() <= 10240`.
3. Add unit tests in `rust_core/src/mutator.rs` verifying:
   * Only byte offsets present in `directives` are modified.
   * Positive `direction` increments the target byte and negative `direction` decrements it.
   * Directives with `byte_offset >= seed.len()` are safely ignored without panicking.
4. Run verification inside WSL2 Ubuntu:

   ```bash
   cd rust_core
   cargo fmt --check
   cargo clippy --all-targets -- -D warnings
   cargo test -j 2
   ```

### Inputs, Outputs, Edge Cases, and Error Handling

* **Inputs:** Seed byte slice and `[NfSaliencyDirective; 32]`.
* **Outputs:** Mutated `Vec<u8>` targeting only gradient-sensitive offsets.
* **Edge Cases & Error Handling:**
  * If all 32 `byte_offset` values exceed `seed.len()` (e.g., a very short 4-byte seed), fall back to mutating 1 random byte within `0..seed.len()` so the mutation is never a wasted no-op.
  * `CString::new` error (interior NUL byte in path) must return `Err(String)` cleanly.

### Tests and Pass Criteria

* All 3 new unit tests in `rust_core/src/mutator.rs` pass.
* `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test -j 2` exit `0`.

### Git Commit Message

```
feat(rust): add safe ONNX saliency FFI wrapper and gradient-guided mutator
```

### Ready-to-Copy Prompt

```
Read docs/PROGRESS.md, AGENTS.md, docs/ARCHITECTURE.md (Section 5), and docs/tasks/PHASE-4-TASKS.md (only subtask P4-T2).
Execute subtask P4-T2 inside WSL2 Ubuntu:
1. Add NfSaliencyDirective and the safe RAII OnnxSaliencyHandle wrapper (with Drop) to rust_core/src/ffi.rs.
2. Add mutate_with_saliency to rust_core/src/mutator.rs along with 3 unit tests covering offset isolation, gradient direction, and out-of-range offset safety.
Do NOT implement the Bandit scheduler or neurofuzz fuzz CLI yet.
Verify with: cd rust_core && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test -j 2.
Update docs/PROGRESS.md to mark P4-T2 complete and set P4-T3 as the next task, then stop.
```

---

## P4-T3: UCB1 Multi-Armed Bandit Scheduler (`rust_core/src/bandit.rs`)

* **ID:** `P4-T3`
* **Goal:** Implement the UCB1 Multi-Armed Bandit scheduler in `rust_core/src/bandit.rs` optimizing `new_edges / exec_cycles` across `Arm::Havoc` and `Arm::NeuralSaliency`, with unit tests proving automatic budget shifting during a coverage stall.
* **Dependencies:** `P4-T2`
* **Files to Create or Edit:**
  * Create: `rust_core/src/bandit.rs`
  * Edit: `rust_core/src/main.rs` (declare `mod bandit;`)
  * Edit: `docs/PROGRESS.md`

### Exact Steps and Commands

1. Create `rust_core/src/bandit.rs`:
   * Define `#[derive(Debug, Clone, Copy, PartialEq, Eq)] pub enum Arm { Havoc = 0, NeuralSaliency = 1 }`.
   * Define `Ucb1Bandit` tracking per-arm `pulls: [u64; 2]`, `total_reward: [f64; 2]`, `total_pulls: u64`, and exploration constant `c: f64` (default `1.414`).
   * Implement `pub fn select_arm(&self) -> Arm`:
     * If either arm has `pulls == 0`, return that arm first (initial exploration).
     * Otherwise compute UCB1 score: `(total_reward[i] / pulls[i] as f64) + c * ((total_pulls as f64).ln() / pulls[i] as f64).sqrt()`.
     * Return the arm with the higher score.
   * Implement `pub fn update(&mut self, arm: Arm, new_edges: u32, exec_cycles: u64)`:
     * Compute normalized reward `reward = (new_edges as f64) / (exec_cycles.max(1) as f64) * 1_000_000.0` (edges per million cycles, preventing floating-point underflow).
     * Increment `pulls[arm]`, `total_pulls`, and `total_reward[arm] += reward`.
2. Write 3 unit tests in `rust_core/src/bandit.rs`:
   * `test_initial_exploration`: verifies both arms are pulled once before UCB1 scoring begins.
   * `test_stall_shifts_to_neural`: simulates 100 rounds where `Arm::Havoc` yields `0` new edges (stall) and `Arm::NeuralSaliency` yields `2` new edges per `500_000` cycles; asserts `Arm::NeuralSaliency` receives **> 75%** of total pulls.
   * `test_zero_cycles_safe`: verifies `update(Arm::Havoc, 1, 0)` does not produce `NaN` or `inf`.
3. Run verification inside WSL2 Ubuntu:

   ```bash
   cd rust_core
   cargo fmt --check
   cargo clippy --all-targets -- -D warnings
   cargo test -j 2
   ```

### Inputs, Outputs, Edge Cases, and Error Handling

* **Inputs:** `new_edges: u32`, `exec_cycles: u64`, `Arm`.
* **Outputs:** Selected `Arm` for the next fuzzing batch.
* **Edge Cases & Error Handling:**
  * `exec_cycles == 0` is guarded with `.max(1)` so division by zero never produces `inf` or `NaN`.
  * `total_pulls == 0` is handled before calling `.ln()` so `ln(0)` is never evaluated.

### Tests and Pass Criteria

* All 3 unit tests in `rust_core/src/bandit.rs` pass.
* `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test -j 2` exit `0`.

### Git Commit Message

```
feat(rust): implement UCB1 Multi-Armed Bandit scheduler for Havoc vs Neural arms
```

### Ready-to-Copy Prompt

```
Read docs/PROGRESS.md, AGENTS.md, docs/SPEC.md (F5), and docs/tasks/PHASE-4-TASKS.md (only subtask P4-T3).
Execute subtask P4-T3 inside WSL2 Ubuntu:
1. Create rust_core/src/bandit.rs implementing Arm (Havoc, NeuralSaliency) and Ucb1Bandit optimizing new_edges per million exec_cycles.
2. Add 3 unit tests verifying initial exploration, budget shift to NeuralSaliency during a Havoc stall (> 75% pulls), and zero-cycle safety.
3. Declare mod bandit; in rust_core/src/main.rs.
Do NOT wire the neurofuzz fuzz CLI subcommand yet.
Verify with: cd rust_core && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test -j 2.
Update docs/PROGRESS.md to mark P4-T3 complete and set P4-T4 as the next task, then stop.
```

---

## P4-T4: `neurofuzz fuzz` CLI Subcommand and Phase 4 Exit Gate Verification

* **ID:** `P4-T4`
* **Goal:** Implement the `neurofuzz fuzz` CLI subcommand combining `Ucb1Bandit`, `OnnxSaliencyHandle`, `HavocMutator`, `CrashTriager`, and the C++ target runner, then verify the `< 5ms` saliency latency gate and 10-minute end-to-end `cJSON` run.
* **Dependencies:** `P4-T3`
* **Files to Create or Edit:**
  * Edit: `rust_core/src/main.rs` (add `fuzz` subcommand and latency benchmark flag)
  * Edit: `docs/PROGRESS.md`

### Exact Steps and Commands

1. Add the `fuzz` subcommand to `rust_core/src/main.rs`:
   * Flags: `--seeds <DIR>`, `--model <PATH_TO_REFLEX_ONNX>`, `--crashes <DIR>`, `--minutes <F64>`, `--seed <U64>`.
   * Loads seeds via `Corpus::load_seeds`, loads `reflex.onnx` via `OnnxSaliencyHandle::load`, initializes `nf_engine_init(100)`, `Ucb1Bandit::default()`, `HavocMutator`, and `CrashTriager`.
   * Main loop (runs until `minutes` elapse):
     * Calls `bandit.select_arm()`.
     * If `Arm::Havoc`: runs a batch of `32` Havoc mutations, summing `new_edge_count` and `exec_cycles`.
     * If `Arm::NeuralSaliency`: calls `onnx.top32_saliency(&seed)` once, measures inference latency, and runs a batch of `32` `mutate_with_saliency` executions, summing `new_edge_count` and `exec_cycles`.
     * Adds any input with `new_edge_found == 1` to the in-memory corpus.
     * Records any crash (`crashed == 1`) via `triager.record_crash`.
     * Updates `bandit.update(arm, batch_new_edges, batch_cycles)`.
     * Prints live telemetry every 5 seconds: `elapsed_sec`, `execs_per_sec`, `total_edges`, `havoc_pulls`, `neural_pulls`, `avg_saliency_ms`, `unique_crashes`.
2. Build and run unit tests plus the Phase 4 exit verification inside WSL2 Ubuntu:

   ```bash
   cd rust_core
   cargo fmt --check
   cargo clippy --all-targets -- -D warnings
   cargo test -j 2
   cargo build --release -j 2
   ./target/release/neurofuzz fuzz \
     --seeds ../targets/cjson/seeds \
     --model ../models/cjson/reflex.onnx \
     --crashes ../crashes/cjson \
     --minutes 10 \
     --seed 42
   ```

### Inputs, Outputs, Edge Cases, and Error Handling

* **Inputs:** Starter seeds directory, trained `models/cjson/reflex.onnx`, crash output directory, duration in minutes, RNG seed.
* **Outputs:** Live terminal telemetry, deduplicated crash files in `--crashes`, clean exit `0`.
* **Edge Cases & Error Handling:**
  * If `--model` does not exist, exit with a clear error message explaining how to run Phase 3 training first.
  * Cap in-memory corpus size (e.g., `10_000` entries) so long runs never exceed the 2GB RAM budget on the 8GB laptop.

### Tests and Pass Criteria

* `avg_saliency_ms` reported by `neurofuzz fuzz` is **under 5.0 milliseconds** on CPU in WSL2.
* 10-minute `cJSON` run completes with zero crashes in the fuzzer itself, RAM under 2GB, and zero outbound network calls.
* GitHub Actions CI passes 100% green after pushing.

### Git Commit Message

```
feat(cli): implement neurofuzz fuzz subcommand with ONNX saliency and UCB1 bandit
```

### Ready-to-Copy Prompt

```
Read docs/PROGRESS.md, AGENTS.md, docs/SPEC.md (Section 5), and docs/tasks/PHASE-4-TASKS.md (only subtask P4-T4).
Execute subtask P4-T4 inside WSL2 Ubuntu:
1. Implement the neurofuzz fuzz subcommand in rust_core/src/main.rs wiring Ucb1Bandit, OnnxSaliencyHandle, HavocMutator (with mutate_with_saliency), CrashTriager, and live telemetry (including avg_saliency_ms).
2. Run cargo fmt --check, cargo clippy --all-targets -- -D warnings, cargo test -j 2, and cargo build --release -j 2.
3. Run a short verification with models/cjson/reflex.onnx (or instruct the user to run the 10-minute exit test) and confirm avg_saliency_ms < 5.0 ms.
Do NOT start Phase 5 Modal benchmarking scripts yet.
Update docs/PROGRESS.md to mark P4-T4 and Phase 4 complete, set Phase 5 (P5-T1) as the next task, and record observed avg_saliency_ms, then stop.
```