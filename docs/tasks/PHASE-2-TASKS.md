# PHASE-2-TASKS.md — Baseline Polyglot Fuzzing Engine and Warm-Up Pipeline

**Phase Goal:** Build the high-throughput coverage-guided persistent-mode fuzzing engine (without AI) across Assembly, C++20, and Rust, integrate the instrumented `cJSON` QA target, and implement the `neurofuzz warmup` pipeline to harvest `(input_bytes, edge_bitmap)` training datasets.

**Phase Exit Gate:**
* `neurofuzz warmup --target cjson --minutes 20` runs locally in WSL2 Ubuntu at **>= 2,000 executions/second** while staying under **2GB RAM**.
* The run produces at least **1,000 unique `(input_NNNN.bin, bitmap_NNNN.bin)` pairs** with exact 65,536-byte bitmaps and zero unhandled crashes in the fuzzer itself.

---

## P2-T1: Full AVX2 SIMD 64KB Bitmap Diff Kernel and Unit Tests

* **ID:** `P2-T1`
* **Goal:** Replace the Phase 1 stub in `asm/bitmap_diff_avx2.asm` with a deterministic AVX2 SIMD loop that compares a 65,536-byte `current_map` against `global_map`, updates `global_map` in place with newly discovered edges, and returns the exact count of newly discovered edges.
* **Dependencies:** `P1-T4` (Phase 1 complete and CI green)
* **Files to Create or Edit:**
  * Edit: `asm/bitmap_diff_avx2.asm`
  * Edit: `rust_core/src/ffi.rs` (add unit tests for `nf_bitmap_diff_avx2`)
  * Edit: `docs/PROGRESS.md`

### Exact Steps and Commands
1. Implement `nf_bitmap_diff_avx2(uint8_t* global_map, const uint8_t* current_map)` in `asm/bitmap_diff_avx2.asm` using System V AMD64 ABI (`rdi = global_map`, `rsi = current_map`, return `eax = new_edge_count`):
   * Loop `2048` iterations (`2048 * 32 bytes = 65536 bytes`).
   * Load 32 bytes from `global_map` (`ymm0`) and `current_map` (`ymm1`) using `vmovdqu`.
   * Compute `new_bits = (~global_byte) & current_byte` (or compare `global == 0` and `current != 0` via `vpcmpeqb` + `vpandn`) to detect bytes transitioning from `0` to non-zero.
   * Extract the 32-bit mask with `vpmovmskb` and accumulate `popcnt` into `eax`.
   * Update `global_map` in place via `vpor ymm2, ymm0, ymm1` and `vmovdqu [rdi], ymm2`.
   * Execute `vzeroupper` before `ret`.
   * Keep `section .note.GNU-stack noalloc noexec nowrite progbits`.
2. Add Rust unit tests in `rust_core/src/ffi.rs` allocating two 65,536-byte arrays to verify:
   * Identical all-zero bitmaps return `0`.
   * Setting 5 distinct indices in `current_map` returns `5` on the first call and updates `global_map`.
   * Calling `nf_bitmap_diff_avx2` a second time with the same `current_map` returns `0`.
   * Setting 1 new index at offset `65535` (boundary test) returns `1`.
3. Run verification inside WSL2 Ubuntu:
   ```bash
   cd rust_core
   cargo fmt --check
   cargo clippy --all-targets -- -D warnings
   cargo test -j 2
   ```

### Inputs, Outputs, Edge Cases, and Error Handling
* **Inputs:** Two non-null pointers to 65,536-byte `uint8_t` buffers (`global_map` mutable, `current_map` read-only).
* **Outputs:** `uint32_t` count of bytes that were `0` in `global_map` and non-zero in `current_map`, with `global_map` updated in place.
* **Edge Cases & Error Handling:**
  * Use `vmovdqu` (unaligned load/store) so callers that pass non-32-byte-aligned buffers do not trigger `SIGSEGV` general protection faults.
  * In `rust_core/src/ffi.rs`, enforce exact slice length `[u8; 65536]` in the safe wrapper signature so out-of-bounds reads are impossible from safe Rust.

### Tests and Pass Criteria
* All 4 bitmap diff unit tests in `rust_core/src/ffi.rs` pass.
* `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test -j 2` exit `0`.

### Git Commit Message
```text
feat(asm): implement AVX2 SIMD 64KB coverage bitmap diff kernel
```

### Ready-to-Copy Prompt
```text
Read docs/PROGRESS.md, AGENTS.md, docs/ARCHITECTURE.md (Sections 4 and 5), and docs/tasks/PHASE-2-TASKS.md (only subtask P2-T1).
Execute subtask P2-T1 inside WSL2 Ubuntu:
1. Implement the full 65,536-byte AVX2 SIMD diff loop in asm/bitmap_diff_avx2.asm using vmovdqu, vpor, vpmovmskb, popcnt, and vzeroupper.
2. Add a safe Rust wrapper enforcing [u8; 65536] lengths and 4 unit tests in rust_core/src/ffi.rs covering zero, new edges, repeat call, and offset 65535 boundary.
Do NOT modify cpp_engine/ or add CLI subcommands yet.
Verify with: cd rust_core && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test -j 2.
Update docs/PROGRESS.md to mark P2-T1 complete and set P2-T2 as the next task, then stop.
```

---

## P2-T2: SanitizerCoverage Callback, Persistent Target Runner, and `cJSON` Harness

* **ID:** `P2-T2`
* **Goal:** Implement the SanitizerCoverage 64KB bitmap callback, the persistent-mode C++20 target runner with crash/timeout signal handling, and the instrumented `cJSON` QA target harness.
* **Dependencies:** `P2-T1`
* **Files to Create or Edit:**
  * Create: `cpp_engine/src/coverage_callback.cpp`
  * Edit: `cpp_engine/src/target_runner.cpp`
  * Create: `targets/cjson/harness.cpp`
  * Create: `targets/cjson/seeds/seed_01.json`
  * Edit: `rust_core/build.rs` (compile `coverage_callback.cpp`, `targets/cjson/harness.cpp`, and vendored `cJSON.c` with `-fsanitize-coverage=trace-pc-guard`)
  * Edit: `docs/PROGRESS.md`

### Exact Steps and Commands
1. Create `cpp_engine/src/coverage_callback.cpp`:
   * Define two 32-byte-aligned 65,536-byte arrays: `g_current_bitmap[65536]` and `g_global_bitmap[65536]`.
   * Implement `__sanitizer_cov_trace_pc_guard_init(uint32_t* start, uint32_t* stop)` assigning sequential guard IDs modulo `65536` (skipping `0`).
   * Implement `__sanitizer_cov_trace_pc_guard(uint32_t* guard)` incrementing `g_current_bitmap[*guard & 0xFFFF]` (saturating or non-zero set).
2. Update `cpp_engine/src/target_runner.cpp`:
   * Declare `extern "C" int nf_target_fuzz_one(const uint8_t* data, size_t len);`.
   * Implement `nf_engine_init(uint32_t timeout_ms)` installing POSIX signal handlers (`SIGSEGV`, `SIGABRT`, `SIGALRM`) using `sigaction` and `sigsetjmp`/`siglongjmp` recovery for crash detection.
   * Implement `nf_engine_run_one(const uint8_t* data, size_t len)`:
     * Zero `g_current_bitmap` via `memset`.
     * Record `start_cycles = nf_read_rdtscp()`.
     * Arm `ualarm` / `setitimer` for `timeout_ms`, invoke `nf_target_fuzz_one(data, len)`, disarm timer.
     * Record `end_cycles = nf_read_rdtscp()`.
     * Call `nf_bitmap_diff_avx2(g_global_bitmap, g_current_bitmap)`.
     * Populate and return `NfExecResult` (including `crashed`, `new_edge_found`, `new_edge_count`, `exec_cycles`, and a 64-bit FNV-1a hash of the crash signal/frame if crashed).
3. Fetch or vendor the single-file open-source `cJSON.c` and `cJSON.h` (`DaveGamble/cJSON`, MIT license — pin exact release tag, `VERIFY`) into `targets/cjson/vendor/`.
4. Create `targets/cjson/harness.cpp` implementing `nf_target_fuzz_one`:
   * Copies `data` into a null-terminated buffer, calls `cJSON_ParseWithLength`, and frees the parsed tree with `cJSON_Delete`.
5. Create `targets/cjson/seeds/seed_01.json` containing `{"a": 1, "b": [true, "hi"]}`.
6. Update `rust_core/build.rs` to compile `targets/cjson/vendor/cJSON.c` and `targets/cjson/harness.cpp` with `-fsanitize-coverage=trace-pc-guard` and link them into `libneurofuzz_native.a`.
7. Add a Rust test in `rust_core/src/ffi.rs` running `run_one(b"{\"a\": 1}")` and asserting `new_edge_found == 1` and `new_edge_count > 0`.
8. Verify inside WSL2 Ubuntu:
   ```bash
   cd rust_core
   cargo fmt --check
   cargo clippy --all-targets -- -D warnings
   cargo test -j 2
   ```

### Inputs, Outputs, Edge Cases, and Error Handling
* **Inputs:** Raw byte buffers passed to `nf_engine_run_one`.
* **Outputs:** Populated `NfExecResult` struct and updated 64KB coverage bitmaps.
* **Edge Cases & Error Handling:**
  * Empty input (`len == 0`) must return cleanly without dereferencing a null pointer.
  * Target crashes (`SIGSEGV`/`SIGABRT`) must be caught via `siglongjmp`, returning `crashed = 1` without terminating the Rust test runner.
  * Inputs exceeding `65536` bytes must be rejected or truncated safely before calling `cJSON_ParseWithLength`.

### Tests and Pass Criteria
* `run_one(b"{\"a\": 1}")` returns `crashed == 0`, `new_edge_found == 1`, and `new_edge_count > 0`.
* Calling `run_one(b"{\"a\": 1}")` a second time returns `new_edge_found == 0`.
* Calling `run_one(b"[1, 2, 3]")` returns `new_edge_found == 1` (proving new branches are detected).
* `cargo test -j 2` passes cleanly.

### Git Commit Message
```text
feat(cpp): add SanitizerCoverage callback, target runner, and cJSON harness
```

### Ready-to-Copy Prompt
```text
Read docs/PROGRESS.md, AGENTS.md, docs/ARCHITECTURE.md (Section 5), and docs/tasks/PHASE-2-TASKS.md (only subtask P2-T2).
Execute subtask P2-T2 inside WSL2 Ubuntu:
1. Create cpp_engine/src/coverage_callback.cpp with __sanitizer_cov_trace_pc_guard_init and __sanitizer_cov_trace_pc_guard writing to a 64KB bitmap.
2. Update cpp_engine/src/target_runner.cpp with signal-safe crash/timeout guards calling nf_target_fuzz_one, nf_read_rdtscp, and nf_bitmap_diff_avx2.
3. Add targets/cjson/harness.cpp, targets/cjson/seeds/seed_01.json, and vendor cJSON.c/cJSON.h (pinning exact tag).
4. Update rust_core/build.rs to compile with -fsanitize-coverage=trace-pc-guard and verify real edge coverage in rust_core/src/ffi.rs tests.
Do NOT implement the Rust corpus manager, mutator, or CLI yet.
Verify with: cd rust_core && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test -j 2.
Update docs/PROGRESS.md to mark P2-T2 complete and set P2-T3 as the next task, then stop.
```

---

## P2-T3: Rust Corpus Manager, Havoc Mutator, and Crash Deduplicator

* **ID:** `P2-T3`
* **Goal:** Implement the memory-safe Rust core modules for seed corpus management, warm-up `(input, bitmap)` dataset writing, Havoc byte mutations, and crash deduplication by hash.
* **Dependencies:** `P2-T2`
* **Files to Create or Edit:**
  * Edit: `rust_core/Cargo.toml` (add `rand`, `serde`, `serde_json`, `sha2` — pin exact semver, `VERIFY`)
  * Create: `rust_core/src/corpus.rs`
  * Create: `rust_core/src/mutator.rs`
  * Create: `rust_core/src/triage.rs`
  * Edit: `rust_core/src/main.rs` (declare modules)
  * Edit: `docs/PROGRESS.md`

### Exact Steps and Commands
1. Add pinned dependencies to `rust_core/Cargo.toml`: `rand`, `serde` (with `derive` feature), `serde_json`, `sha2` (`VERIFY` latest stable semver via `cargo add` or crates.io).
2. Create `rust_core/src/corpus.rs`:
   * `Corpus` struct holding in-memory `Vec<Vec<u8>>` seeds (capped at 10KB per seed and configurable max RAM budget).
   * `load_seeds(dir: &Path) -> io::Result<Self>` reading all files in the seed directory.
   * `save_warmup_pair(out_dir: &Path, id: usize, input: &[u8], bitmap: &[u8; 65536]) -> io::Result<()>` writing `input_{id:06}.bin` and `bitmap_{id:06}.bin`.
3. Create `rust_core/src/mutator.rs`:
   * `HavocMutator` with deterministic `StdRng` seeded from a `u64` seed (for reproducibility).
   * Mutation operators: single bit flip, byte flip, interesting byte substitution (`0x00`, `0xFF`, `0x7F`, `0x80`), byte arithmetic (`+/- 1..35`), random byte insertion, random byte deletion, and chunk splice.
   * Enforces `1 <= output.len() <= 10240`.
4. Create `rust_core/src/triage.rs`:
   * `CrashTriager` maintaining a `HashSet<u64>` of seen `crash_hash` values.
   * `record_crash(out_dir: &Path, crash_hash: u64, input: &[u8]) -> io::Result<bool>` returning `true` only for newly discovered unique crashes and writing `crashes/<hash>.bin` plus `crashes/<hash>.json`.
5. Write unit tests in each module (`corpus.rs`, `mutator.rs`, `triage.rs`) using `std::env::temp_dir()`.
6. Verify inside WSL2 Ubuntu:
   ```bash
   cd rust_core
   cargo fmt --check
   cargo clippy --all-targets -- -D warnings
   cargo test -j 2
   ```

### Inputs, Outputs, Edge Cases, and Error Handling
* **Inputs:** Seed directory path, byte slices, `u64` RNG seed, `u64` crash hashes.
* **Outputs:** Mutated byte buffers, `(input_NNNNNN.bin, bitmap_NNNNNN.bin)` files, deduplicated crash `.bin`/`.json` files.
* **Edge Cases & Error Handling:**
  * Empty seed directory must return a descriptive `io::Error` instead of panicking on modulo-by-zero when selecting a seed.
  * `HavocMutator` must never produce an empty `Vec<u8>` or exceed `10240` bytes.
  * Duplicate `crash_hash` values must not overwrite existing crash files.

### Tests and Pass Criteria
* `corpus.rs` test verifies `save_warmup_pair` writes exact `65536`-byte bitmap files.
* `mutator.rs` test verifies deterministic output for identical RNG seeds and enforces `1..=10240` length bounds over 1,000 iterations.
* `triage.rs` test verifies duplicate crash hashes return `false` and only write once.
* `cargo test -j 2` passes with zero warnings.

### Git Commit Message
```text
feat(rust): add corpus manager, deterministic Havoc mutator, and crash triager
```

### Ready-to-Copy Prompt
```text
Read docs/PROGRESS.md, AGENTS.md, docs/ARCHITECTURE.md (Section 4), and docs/tasks/PHASE-2-TASKS.md (only subtask P2-T3).
Execute subtask P2-T3 inside WSL2 Ubuntu:
1. Add pinned rand, serde (derive), serde_json, and sha2 dependencies to rust_core/Cargo.toml.
2. Implement rust_core/src/corpus.rs, rust_core/src/mutator.rs (deterministic HavocMutator), and rust_core/src/triage.rs (CrashTriager) with unit tests.
Do NOT implement the clap CLI or the UCB1 Bandit scheduler yet.
Verify with: cd rust_core && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test -j 2.
Update docs/PROGRESS.md to mark P2-T3 complete and set P2-T4 as the next task, then stop.
```

---

## P2-T4: Rust CLI (`warmup`, `triage`, `update` Stub) and Phase 2 Exit Gate

* **ID:** `P2-T4`
* **Goal:** Wire the `clap` CLI (`neurofuzz warmup`, `neurofuzz triage`, `neurofuzz update`), run the 20-minute `cJSON` warm-up benchmark in WSL2 Ubuntu, and verify the Phase 2 throughput and dataset exit criteria.
* **Dependencies:** `P2-T3`
* **Files to Create or Edit:**
  * Edit: `rust_core/Cargo.toml` (add `clap` with `derive` feature — pin exact semver, `VERIFY`)
  * Create: `rust_core/src/update.rs` (offline-safe v2.0 LoRA adapter update stub)
  * Edit: `rust_core/src/main.rs` (implement `warmup`, `triage`, `update` subcommands)
  * Edit: `docs/PROGRESS.md`

### Exact Steps and Commands
1. Add `clap` (`features = ["derive"]`) to `rust_core/Cargo.toml`.
2. Create `rust_core/src/update.rs`:
   * Implements `run_update()` printing a clear offline-safe message explaining that v1.0 runs 100% offline with local per-target Brain 1 models, and versioned Brain 2 LoRA adapter downloads will activate in v2.0. Makes zero network calls.
3. Update `rust_core/src/main.rs` with `clap` subcommands:
   * `neurofuzz warmup --seeds <DIR> --out <DIR> --minutes <F64> --seed <U64>`:
     * Initializes `nf_engine_init(100)`, loads seeds, runs the persistent Havoc loop until `minutes` elapse.
     * Saves every input that triggers `new_edge_found == 1` via `corpus.save_warmup_pair`.
     * Prints live stats every 5 seconds: `elapsed_sec`, `execs_per_sec`, `total_edges`, `saved_pairs`, `unique_crashes`.
   * `neurofuzz triage --crashes <DIR>`:
     * Reads all `*.json` crash records in `<DIR>` and prints a deduplicated summary table.
   * `neurofuzz update`:
     * Calls `update::run_update()`.
4. Build in release mode (`-j 2` to respect 8GB RAM) and run a 10-second smoke test followed by the Phase 2 20-minute `cJSON` warm-up run:
   ```bash
   cd rust_core
   cargo fmt --check
   cargo clippy --all-targets -- -D warnings
   cargo test -j 2
   cargo build --release -j 2
   ./target/release/neurofuzz warmup --seeds ../targets/cjson/seeds --out ../warmup_data/cjson --minutes 0.2 --seed 42
   ```
5. Run the full 20-minute warm-up run and verify throughput and output pair count:
   ```bash
   ./target/release/neurofuzz warmup --seeds ../targets/cjson/seeds --out ../warmup_data/cjson --minutes 20 --seed 42
   ls ../warmup_data/cjson/bitmap_*.bin | wc -l
   ```

### Inputs, Outputs, Edge Cases, and Error Handling
* **Inputs:** CLI flags `--seeds`, `--out`, `--minutes`, `--seed`.
* **Outputs:** `warmup_data/cjson/` populated with `(input_NNNNNN.bin, bitmap_NNNNNN.bin)` pairs; terminal throughput report.
* **Edge Cases & Error Handling:**
  * Create `--out` directory automatically with `fs::create_dir_all` if it does not exist.
  * Handle `Ctrl+C` cleanly so partial warm-up runs still leave valid pairs on disk.
  * Confirm `warmup_data/` is ignored by `.gitignore` so large binary datasets are never committed to Git.

### Tests and Pass Criteria
* `neurofuzz update` exits `0` with zero network calls.
* 20-minute `cJSON` warm-up run achieves **>= 2,000 executions/second** while staying under **2GB RAM**.
* `warmup_data/cjson/` contains **>= 1,000 unique `(input, bitmap)` pairs**, each bitmap exactly `65536` bytes.
* GitHub Actions CI passes 100% green after pushing.

### Git Commit Message
```text
feat(cli): implement warmup, triage, and offline update subcommands
```

### Ready-to-Copy Prompt
```text
Read docs/PROGRESS.md, AGENTS.md, docs/SPEC.md (Section 5), and docs/tasks/PHASE-2-TASKS.md (only subtask P2-T4).
Execute subtask P2-T4 inside WSL2 Ubuntu:
1. Add pinned clap (derive) to rust_core/Cargo.toml.
2. Create rust_core/src/update.rs (offline-safe v2.0 stub with zero network calls).
3. Implement neurofuzz warmup, triage, and update subcommands in rust_core/src/main.rs.
4. Run cargo fmt --check, cargo clippy --all-targets -- -D warnings, cargo test -j 2, and cargo build --release -j 2.
5. Run a short warmup smoke test against targets/cjson/seeds and verify execs/sec and saved pairs.
Do NOT start Phase 3 Python ML code yet.
Update docs/PROGRESS.md to mark P2-T4 and Phase 2 complete, set Phase 3 (P3-T1) as the next task, and record observed execs/sec, then stop.
```