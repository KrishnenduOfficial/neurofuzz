# PHASE-6-TASKS.md — Final Testing, Documentation, and v1.0.0 Release

**Phase Goal:** Verify all `docs/SPEC.md` functional and security requirements through an end-to-end integration test suite, write complete user documentation (`README.md` and `CHANGELOG.md`), and publish the tagged `v1.0.0` GitHub Release with 100% green CI.

**Phase Exit Gate:**

* Every measurable "Done" criterion in `docs/SPEC.md` Section 5 is verified and checked off.

* `.github/workflows/ci.yml` passes 100% green on the `v1.0.0` tag.

## P6-T1: End-to-End CLI Integration Tests and Security Audit

* **ID:** `P6-T1`

* **Goal:** Add an automated Rust integration test suite covering all four CLI subcommands (`warmup`, `fuzz`, `triage`, `update`) and execute the security audit checklist (offline-by-default verification, `ffi.rs` bounds-check audit, and target memory/timeout guard verification).

* **Dependencies:** `P5-T4` (Phase 5 complete and CI green)

* **Files to Create or Edit:**

  * Create: `rust_core/tests/cli_integration.rs`

  * Create: `docs/SECURITY_AUDIT.md`

  * Edit: `docs/PROGRESS.md`

### Exact Steps and Commands

1. Create `rust_core/tests/cli_integration.rs` using `std::process::Command` invoking the compiled `neurofuzz` binary (`env!("CARGO_BIN_EXE_neurofuzz")`):

   * `test_cli_update_offline`: runs `neurofuzz update`, asserts exit code `0`, and confirms output states v1.0 runs offline with v2.0 adapter updates reserved.

   * `test_cli_warmup_produces_pairs`: runs `neurofuzz warmup --seeds ../targets/cjson/seeds --out <tmp_dir> --minutes 0.05 --seed 42`, asserts exit code `0`, and verifies at least 1 `input_*.bin` and 1 exact `65536`-byte `bitmap_*.bin` exist.

   * `test_cli_triage_reads_crash_json`: writes a synthetic `crashes/deadbeef.json` record in `<tmp_dir>`, runs `neurofuzz triage --crashes <tmp_dir>`, and asserts exit code `0` with `deadbeef` present in stdout.

   * `test_cli_fuzz_missing_model_errors_cleanly`: runs `neurofuzz fuzz --seeds ../targets/cjson/seeds --model /nonexistent.onnx --crashes <tmp_dir> --minutes 0.05 --seed 42` and asserts a non-zero exit code with a clear error message on stderr (no panic backtrace).

2. Perform the v1.0 security audit inside WSL2 Ubuntu and document results in `docs/SECURITY_AUDIT.md`:

   * **Offline-by-default check:** Run `strace -e trace=network ./target/release/neurofuzz warmup --seeds ../targets/cjson/seeds --out /tmp/nf_audit --minutes 0.05 --seed 42` (install `strace` via `sudo apt-get install -y strace` if missing) and verify zero `socket`, `connect`, or `sendto` syscalls.

   * **Unsafe FFI boundary audit:** Inspect `rust_core/src/ffi.rs` and confirm every `unsafe` block is isolated to `ffi.rs`, validates non-null pointers and slice lengths (`[u8; 65536]` for bitmaps, `[NfSaliencyDirective; 32]` for saliency), and catches C++ exceptions before crossing `extern "C"`.

   * **Target sandbox/resource limits:** Confirm `cpp_engine/src/target_runner.cpp` enforces `timeout_ms` via `setitimer`/`SIGALRM` and rejects inputs larger than `65536` bytes, and `rust_core/src/corpus.rs` caps in-memory corpus size for 8GB RAM safety.

3. Run verification inside WSL2 Ubuntu:

   ```
   cd rust_core
   cargo fmt --check
   cargo clippy --all-targets -- -D warnings
   cargo test -j 2
   
   ```

### Inputs, Outputs, Edge Cases, and Error Handling

* **Inputs:** Compiled `neurofuzz` binary, `targets/cjson/seeds`, temporary test directories.

* **Outputs:** Passing integration tests and signed-off `docs/SECURITY_AUDIT.md`.

* **Edge Cases & Error Handling:**

  * Integration tests must use unique subdirectories under `std::env::temp_dir()` and clean up after themselves so parallel `cargo test` runs never collide.

  * If `strace` is unavailable in CI, run the `strace` network check locally in WSL2 and record the exact command and output in `docs/SECURITY_AUDIT.md`.

### Tests and Pass Criteria

* All 4 integration tests in `rust_core/tests/cli_integration.rs` pass.

* `strace -e trace=network` confirms zero outbound network syscalls during `warmup` and `update`.

* `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test -j 2` exit `0`.

### Git Commit Message

```
test(integration): add CLI end-to-end integration tests and security audit

```

### Ready-to-Copy Prompt

```
Read docs/PROGRESS.md, AGENTS.md, docs/SPEC.md (Sections 5 and 6), and docs/tasks/PHASE-6-TASKS.md (only subtask P6-T1).
Execute subtask P6-T1 inside WSL2 Ubuntu:
1. Create rust_core/tests/cli_integration.rs testing neurofuzz update, warmup, triage, and fuzz (missing model error handling).
2. Run the security audit (strace -e trace=network check, rust_core/src/ffi.rs unsafe audit, and target timeout/memory limit audit) and record the findings in docs/SECURITY_AUDIT.md.
Do NOT write README.md or create the v1.0.0 release tag yet.
Verify with: cd rust_core && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test -j 2.
Update docs/PROGRESS.md to mark P6-T1 complete and set P6-T2 as the next task, then stop.

```

## P6-T2: Complete `README.md` and `CHANGELOG.md`

* **ID:** `P6-T2`

* **Goal:** Write a clear, reproducible `README.md` covering NeuroFuzz's polyglot architecture, WSL2 Ubuntu setup instructions, CLI usage examples, Modal training/benchmark workflow, and Phase 5 DuckDB benchmark results, plus `CHANGELOG.md` for `v1.0.0`.

* **Dependencies:** `P6-T1`

* **Files to Create or Edit:**

  * Create: `README.md`

  * Create: `CHANGELOG.md`

  * Edit: `docs/PROGRESS.md`

### Exact Steps and Commands

1. Create `README.md` with the following sections:

   * **Overview:** Concise description of NeuroFuzz v1.0 (offline-first, polyglot neural-guided coverage fuzzer for defensive QA on C/C++ libraries).

   * **Architecture:** Concise summary and ASCII data-flow diagram showing Assembly (`NASM`), C++20 (`Clang` + ONNX Runtime), Rust (`Cargo` + UCB1 Bandit), and Python (`PyTorch` + Modal + DuckDB).

   * **Prerequisites & WSL2 Ubuntu Setup:** Exact `apt-get` commands (`nasm`, `clang`, `cmake`, `build-essential`, `python3-venv`), Rust installation, and `ORT_ROOT` ONNX Runtime setup.

   * **Quickstart (End-to-End `cJSON` Workflow):**

     1. Build: `cd rust_core && cargo build --release -j 2`

     2. Warm-up: `./target/release/neurofuzz warmup --seeds ../targets/cjson/seeds --out ../warmup_data/cjson --minutes 20 --seed 42`

     3. Train Brain 1 (Modal GPU): `modal run --detach modal_jobs/train_reflex.py --target cjson`

     4. Fuzz: `./target/release/neurofuzz fuzz --seeds ../targets/cjson/seeds --model ../models/cjson/reflex.onnx --crashes ../crashes/cjson --minutes 10 --seed 42`

     5. Triage: `./target/release/neurofuzz triage --crashes ../crashes/cjson`

   * **Benchmark Results (Phase 5):** Embed `benchmarks_report/summary_table.md` comparing NeuroFuzz against stock AFL++ across `cJSON`, `zlib`, and `libpng`.

   * **Security & Offline Guarantee:** Explicit statement of offline-by-default operation, zero telemetry, and authorized QA targets only.

   * **License:** Apache-2.0 (`LICENSE`).

2. Create `CHANGELOG.md` following Keep a Changelog format documenting `v1.0.0` features (`F1` through `F7`).

3. Verify all Markdown links and code blocks in `README.md` and `CHANGELOG.md` match actual file paths in the repository.

### Inputs, Outputs, Edge Cases, and Error Handling

* **Inputs:** `docs/SPEC.md`, `docs/ARCHITECTURE.md`, `benchmarks_report/summary_table.md`.

* **Outputs:** Complete `README.md` and `CHANGELOG.md`.

* **Edge Cases & Error Handling:**

  * Ensure every CLI command and flag in `README.md` matches the exact `clap` definitions in `rust_core/src/main.rs` (`./target/release/neurofuzz --help`).

### Tests and Pass Criteria

* Running `./target/release/neurofuzz --help` and `./target/release/neurofuzz <subcommand> --help` matches every flag documented in `README.md`.

* Zero broken relative file links in `README.md`.

### Git Commit Message

```
docs(readme): add full README, quickstart, benchmark results, and v1.0.0 changelog

```

### Ready-to-Copy Prompt

```
Read docs/PROGRESS.md, AGENTS.md, docs/SPEC.md, docs/ARCHITECTURE.md, and docs/tasks/PHASE-6-TASKS.md (only subtask P6-T2).
Execute subtask P6-T2:
1. Create README.md with Overview, Polyglot Architecture, WSL2 Ubuntu Setup, Quickstart CLI workflow, Phase 5 Benchmark Results table, Security Guarantee, and Apache-2.0 License reference.
2. Create CHANGELOG.md for v1.0.0.
3. Verify every CLI flag in README.md matches rust_core/src/main.rs.
Do NOT create the v1.0.0 git tag yet.
Update docs/PROGRESS.md to mark P6-T2 complete and set P6-T3 as the next task, then stop.

```

## P6-T3: Final Release Gate Verification and `v1.0.0` GitHub Release

* **ID:** `P6-T3`

* **Goal:** Run the complete local and CI verification suite, confirm every measurable "Done" criterion in `docs/SPEC.md` Section 5 is satisfied, tag `v1.0.0`, and publish the GitHub Release.

* **Dependencies:** `P6-T2`

* **Files to Create or Edit:**

  * Edit: `docs/PROGRESS.md` (mark all phases and `v1.0.0` release complete)

### Exact Steps and Commands

1. Run the full local verification suite inside WSL2 Ubuntu:

   ```
   cd rust_core
   cargo fmt --check
   cargo clippy --all-targets -- -D warnings
   cargo test -j 2
   cd ../py_ml
   source .venv/bin/activate
   pytest -v
   deactivate
   
   ```

2. Verify all 6 measurable "Done" criteria from `docs/SPEC.md` Section 5:

   * Criterion 1: `.github/workflows/ci.yml` passes 100% green on `ubuntu-24.04`.

   * Criterion 2: Baseline engine achieves >= 2,000 execs/sec on `cJSON` in WSL2 under 2GB RAM.

   * Criterion 3: Brain 1 achieves Macro-F1 >= 0.55, Test Accuracy >= 90%, `reflex.onnx` < 20 MB.

   * Criterion 4: C++ ONNX Runtime top-32 saliency < 5ms/batch on CPU; Bandit shifts to neural arm on stall.

   * Criterion 5: Multi-seed Modal benchmark (`cJSON`, `zlib`, `libpng`) and DuckDB plots completed.

   * Criterion 6: Apache-2.0 `LICENSE`, complete `README.md`, and `v1.0.0` tag ready.

3. Commit final `docs/PROGRESS.md`, create the annotated `v1.0.0` tag, and push to GitHub:

   ```
   git add docs/PROGRESS.md
   git commit -m "chore(release): finalize v1.0.0 release gate and progress log"
   git tag -a v1.0.0 -m "NeuroFuzz v1.0.0 — Offline-first polyglot neural-guided coverage fuzzer"
   git push origin main --tags
   
   ```

4. On GitHub, verify that `.github/workflows/ci.yml` passes 100% green on `main` and publish the `v1.0.0` GitHub Release using the notes from `CHANGELOG.md`.

### Inputs, Outputs, Edge Cases, and Error Handling

* **Inputs:** Final verified repository state on `main`.

* **Outputs:** Tagged `v1.0.0` release on GitHub with green CI.

* **Edge Cases & Error Handling:**

  * If any CI check fails after pushing `main`, do not tag `v1.0.0` until the failure is fixed and CI is 100% green.

### Tests and Pass Criteria

* All Rust and Python unit and integration tests pass locally and in GitHub Actions (`ubuntu-24.04`).

* `git tag -l` shows `v1.0.0` and the GitHub Release is live.

### Git Commit Message

```
chore(release): finalize v1.0.0 release gate and progress log

```

### Ready-to-Copy Prompt

```
Read docs/PROGRESS.md, AGENTS.md, docs/SPEC.md (Section 5), and docs/tasks/PHASE-6-TASKS.md (only subtask P6-T3).
Execute subtask P6-T3 inside WSL2 Ubuntu:
1. Run the full local test suite (cd rust_core && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test -j 2; cd ../py_ml && source .venv/bin/activate && pytest -v).
2. Verify all 6 release criteria in docs/SPEC.md Section 5 are met.
3. Update docs/PROGRESS.md to mark P6-T3, Phase 6, and v1.0.0 Release complete.
4. Provide the exact git commit, git tag -a v1.0.0, and git push origin main --tags commands for the user to execute, then stop.

```