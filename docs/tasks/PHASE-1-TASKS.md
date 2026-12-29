# PHASE-1-TASKS.md — Project Setup, Polyglot Build Pipeline, and CI/CD

**Phase Goal:** Establish the repository structure, verify WSL2 Ubuntu toolchains, link `x86_64` Assembly (`NASM`) and C++20 (`Clang`) stubs into Rust (`Cargo` + `build.rs`), set up the Python ML test harness, and activate GitHub Actions CI/CD on `ubuntu-24.04`.

**Phase Exit Gate:**
- Local WSL2 build (`cargo test -j 2` inside `rust_core/` and `pytest` inside `py_ml/`) passes with zero warnings and under 1GB RAM.
- Pushing to GitHub triggers `.github/workflows/ci.yml` and passes 100% green on `ubuntu-24.04`.

---

## P1-T1: Repository Skeleton, License, Toolchain Pinning, and WSL2 Verification

- **ID:** `P1-T1`
- **Goal:** Create the directory tree matching `docs/ARCHITECTURE.md`, add Apache-2.0 `LICENSE`, `.gitignore`, and `rust-toolchain.toml`, initialize Git, and verify all required Linux build tools in WSL2 Ubuntu.
- **Dependencies:** None (all planning docs in `docs/` are complete).
- **Files to Create or Edit:**
  - Create: `LICENSE` (Apache-2.0)
  - Create: `.gitignore`
  - Create: `rust-toolchain.toml`
  - Create: Empty `.gitkeep` files in `asm/`, `cpp_engine/include/`, `cpp_engine/src/`, `rust_core/src/`, `py_ml/src/`, `py_ml/tests/`, `modal_jobs/`, `targets/cjson/seeds/`, `targets/zlib/seeds/`, `targets/libpng/seeds/`
  - Edit: `docs/PROGRESS.md`

### Exact Steps and Commands
Run all commands inside **WSL2 Ubuntu**:
1. Initialize the Git repository if not already initialized:
   ```bash
   git init -b main
   ```
2. Create the directory structure:
   ```bash
   mkdir -p .github/workflows asm cpp_engine/include cpp_engine/src rust_core/src py_ml/src py_ml/tests modal_jobs targets/cjson/seeds targets/zlib/seeds targets/libpng/seeds
   ```
3. Verify installed toolchains in WSL2 Ubuntu (install any missing packages via `sudo apt-get update && sudo apt-get install -y nasm clang cmake build-essential python3 python3-venv`):
   ```bash
   nasm -v
   clang++ --version
   cmake --version
   rustc --version
   cargo --version
   python3 --version
   ```
4. Create `LICENSE` with the standard Apache License 2.0 text.
5. Create `.gitignore` excluding:
   - Rust: `rust_core/target/`, `**/*.rs.bk`
   - C++/NASM: `cpp_engine/build/`, `*.o`, `*.a`, `*.so`
   - Python: `py_ml/.venv/`, `**/__pycache__/`, `**/*.pyc`, `.pytest_cache/`
   - Fuzzing artifacts: `warmup_data/`, `crashes/`, `*.onnx`, `*.npz`, `*.parquet`
   - OS/Editor: `.DS_Store`, `Thumbs.db`, `.vscode/`
6. Create `rust-toolchain.toml` pinning the stable Rust channel (check `rustc --version` output and record exact version, marked `VERIFY` until checked):
   ```toml
   [toolchain]
   channel = "stable" # VERIFY: pin exact 1.83+ version observed in WSL2
   components = ["rustfmt", "clippy"]
   ```

### Inputs, Outputs, Edge Cases, and Error Handling
- **Inputs:** WSL2 Ubuntu environment with internet access for `apt-get` and `rustup`.
- **Outputs:** Clean Git repository with verified directory tree and pinned toolchain config.
- **Edge Cases & Error Handling:**
  - If `nasm`, `clang++`, or `cmake` is missing, install via `apt-get` and re-run version checks.
  - If `rustc` is missing, install via `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh` and reload `$HOME/.cargo/env`.
  - If `git status` shows untracked temporary files from Windows editors, add their patterns to `.gitignore`.

### Tests and Pass Criteria
- `nasm -v`, `clang++ --version`, `cmake --version`, `cargo --version`, and `python3 --version` all exit with status `0`.
- `git status` shows only the expected skeleton files, `LICENSE`, `.gitignore`, and `rust-toolchain.toml`.

### Git Commit Message
```text
chore(setup): initialize repo skeleton, Apache-2.0 license, and toolchain config
```

### Ready-to-Copy Prompt
```text
Read docs/PROGRESS.md, AGENTS.md, and docs/tasks/PHASE-1-TASKS.md (only subtask P1-T1).
Execute subtask P1-T1 inside WSL2 Ubuntu:
1. Create the repository directory tree matching docs/ARCHITECTURE.md.
2. Create LICENSE (Apache-2.0), .gitignore, and rust-toolchain.toml.
3. Run version checks for nasm, clang++, cmake, rustc, cargo, and python3, and record the verified versions.
Do NOT write any Assembly, C++, Rust, or Python source code yet.
Verify that all toolchain commands exit 0 and git status is clean of unwanted artifacts.
Update docs/PROGRESS.md to mark P1-T1 complete and set P1-T2 as the next task, then stop.
```

---

## P1-T2: Polyglot Stubs (NASM + C++20) and Rust `build.rs` FFI Smoke Test

- **ID:** `P1-T2`
- **Goal:** Create minimal compiling stubs for `x86_64` Assembly (`asm/`), C++20 (`cpp_engine/`), and Rust (`rust_core/`) linked via `rust_core/build.rs`, proving end-to-end C-FFI execution on Linux.
- **Dependencies:** `P1-T1`
- **Files to Create or Edit:**
  - Create: `asm/bitmap_diff_avx2.asm`
  - Create: `asm/rdtscp_timer.asm`
  - Create: `cpp_engine/include/neurofuzz_ffi.h`
  - Create: `cpp_engine/src/target_runner.cpp`
  - Create: `rust_core/Cargo.toml`
  - Create: `rust_core/build.rs`
  - Create: `rust_core/src/ffi.rs`
  - Create: `rust_core/src/main.rs`
  - Edit: `docs/PROGRESS.md`

### Exact Steps and Commands
1. Create `asm/rdtscp_timer.asm` (ELF64 NASM) exporting `nf_read_rdtscp`:
   - Executes `rdtscp`, combines `edx:eax` into `rax`, and returns `uint64_t`.
2. Create `asm/bitmap_diff_avx2.asm` (ELF64 NASM) exporting `nf_bitmap_diff_avx2`:
   - Stub implementation for Phase 1 that returns `0` in `eax` (full AVX2 loop is implemented in Phase 2).
3. Create `cpp_engine/include/neurofuzz_ffi.h` with the exact C-ABI structs (`NfExecResult`, `NfSaliencyDirective`) and function declarations defined in `docs/ARCHITECTURE.md` Section 5.
4. Create `cpp_engine/src/target_runner.cpp` implementing stub versions of `nf_engine_init`, `nf_engine_run_one` (calling `nf_read_rdtscp` and `nf_bitmap_diff_avx2`), and `nf_engine_get_current_bitmap` (returning a static 32-byte-aligned 65,536-byte array).
5. Create `rust_core/Cargo.toml` with package name `neurofuzz`, edition `2021`, and zero external crates for this smoke test (CLI crates are added in Phase 2).
6. Create `rust_core/build.rs` that:
   - Runs `nasm -f elf64` on `asm/rdtscp_timer.asm` and `asm/bitmap_diff_avx2.asm` into `OUT_DIR`.
   - Runs `clang++ -std=c++20 -O2 -Wall -Wextra -c` on `cpp_engine/src/target_runner.cpp` into `OUT_DIR`.
   - Archives the `.o` files into `libneurofuzz_native.a` using `ar rcs`.
   - Emits `cargo:rustc-link-search=native=<OUT_DIR>`, `cargo:rustc-link-lib=static=neurofuzz_native`, `cargo:rustc-link-lib=stdc++`, and `cargo:rerun-if-changed=...` directives.
7. Create `rust_core/src/ffi.rs` declaring the `extern "C"` bindings and safe Rust wrapper functions (`init_engine`, `run_one`, `read_rdtscp`).
8. Create `rust_core/src/main.rs` printing `"neurofuzz ready"` and add a unit test in `rust_core/src/ffi.rs` verifying:
   - `read_rdtscp()` returns a non-zero monotonically increasing cycle count.
   - `init_engine(1000)` returns `0`.
   - `run_one(b"test")` returns `crashed == 0` and `exec_cycles > 0`.
9. Build and test inside WSL2 Ubuntu (respecting the 8GB RAM rule with `-j 2`):
   ```bash
   cd rust_core
   cargo fmt --check
   cargo clippy --all-targets -- -D warnings
   cargo test -j 2
   ```

### Inputs, Outputs, Edge Cases, and Error Handling
- **Inputs:** Byte slice `b"test"` passed from Rust to C++ across FFI.
- **Outputs:** Static library `libneurofuzz_native.a` linked into the `neurofuzz` Rust binary; passing unit tests.
- **Edge Cases & Error Handling:**
  - `build.rs` must panic with a clear error message showing `stderr` if `nasm`, `clang++`, or `ar` exits with a non-zero status.
  - `rust_core/src/ffi.rs` must check for empty slices before passing raw pointers to C++ (pass a valid non-null pointer or handle `len == 0` safely).
  - Add `section .note.GNU-stack noalloc noexec nowrite progbits` to both `.asm` files so the linker does not warn about an executable stack.

### Tests and Pass Criteria
- `cargo fmt --check` exits `0`.
- `cargo clippy --all-targets -- -D warnings` exits `0` with zero warnings.
- `cargo test -j 2` passes all FFI smoke tests in under 1GB RAM.

### Git Commit Message
```text
feat(build): link x86_64 NASM and C++20 stubs into Rust via build.rs FFI
```

### Ready-to-Copy Prompt
```text
Read docs/PROGRESS.md, AGENTS.md, docs/ARCHITECTURE.md (Section 5), and docs/tasks/PHASE-1-TASKS.md (only subtask P1-T2).
Execute subtask P1-T2 inside WSL2 Ubuntu:
1. Create asm/rdtscp_timer.asm and asm/bitmap_diff_avx2.asm (with .note.GNU-stack).
2. Create cpp_engine/include/neurofuzz_ffi.h and cpp_engine/src/target_runner.cpp stubs.
3. Create rust_core/Cargo.toml, rust_core/build.rs, rust_core/src/ffi.rs, and rust_core/src/main.rs.
Do NOT implement the full AVX2 diff loop, SanitizerCoverage, or CLI subcommands yet.
Verify with: cd rust_core && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test -j 2.
Update docs/PROGRESS.md to mark P1-T2 complete and set P1-T3 as the next task, then stop.
```

---

## P1-T3: Python ML Workspace Setup and `pytest` Smoke Test

- **ID:** `P1-T3`
- **Goal:** Configure the `py_ml/` Python workspace with pinned dependencies and a passing `pytest` smoke test so CI and local ML development have a clean baseline.
- **Dependencies:** `P1-T1`
- **Files to Create or Edit:**
  - Create: `py_ml/pyproject.toml`
  - Create: `py_ml/requirements.txt`
  - Create: `py_ml/src/__init__.py`
  - Create: `py_ml/tests/test_smoke.py`
  - Edit: `docs/PROGRESS.md`

### Exact Steps and Commands
1. Create `py_ml/pyproject.toml` configuring `pytest` (`testpaths = ["tests"]`, `pythonpath = ["src"]`).
2. Create `py_ml/requirements.txt` listing core CPU-safe dependencies (verify exact installed versions in WSL2 and pin them; mark unverified versions as `VERIFY` until checked):
   - `numpy` (`VERIFY`)
   - `scikit-learn` (`VERIFY`)
   - `pytest` (`VERIFY`)
   - Note: Keep heavy `torch` and `onnx` installs out of the lightweight local smoke-test venv if RAM/disk is tight, or install CPU-only `torch` wheel (`--index-url https://download.pytorch.org/whl/cpu`) so CI does not download a 2GB CUDA wheel.
3. Create `py_ml/src/__init__.py` exporting `__version__ = "0.1.0"`.
4. Create `py_ml/tests/test_smoke.py` verifying that `src.__version__ == "0.1.0"` and `numpy` can allocate a `(1, 1024)` `float32` array.
5. Create a local virtual environment and run `pytest` inside WSL2 Ubuntu:
   ```bash
   cd py_ml
   python3 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   pytest -v
   deactivate
   ```

### Inputs, Outputs, Edge Cases, and Error Handling
- **Inputs:** `py_ml/requirements.txt` and `py_ml/tests/test_smoke.py`.
- **Outputs:** Verified Python test suite passing via `pytest`.
- **Edge Cases & Error Handling:**
  - If `python3 -m venv` fails on Ubuntu, install `python3-venv` via `sudo apt-get install -y python3-venv`.
  - Ensure `py_ml/.venv/` is listed in `.gitignore` so virtual environment binaries are never committed.

### Tests and Pass Criteria
- `pytest -v` inside `py_ml/` exits `0` with all smoke tests passing.
- `git status` does not show any files inside `py_ml/.venv/`.

### Git Commit Message
```text
chore(py_ml): configure Python ML workspace and pytest smoke test
```

### Ready-to-Copy Prompt
```text
Read docs/PROGRESS.md, AGENTS.md, and docs/tasks/PHASE-1-TASKS.md (only subtask P1-T3).
Execute subtask P1-T3 inside WSL2 Ubuntu:
1. Create py_ml/pyproject.toml, py_ml/requirements.txt, py_ml/src/__init__.py, and py_ml/tests/test_smoke.py.
2. Create a local venv in py_ml/.venv, install requirements.txt, and run pytest -v.
Do NOT implement preprocessing, PyTorch models, or ONNX export yet.
Verify that pytest exits 0 and py_ml/.venv is ignored by git.
Update docs/PROGRESS.md to mark P1-T3 complete and set P1-T4 as the next task, then stop.
```

---

## P1-T4: GitHub Actions CI/CD Pipeline (`ubuntu-24.04`) and Phase 1 Exit Verification

- **ID:** `P1-T4`
- **Goal:** Create `.github/workflows/ci.yml` pinned to `ubuntu-24.04` to run Rust formatting, linting, polyglot NASM+Clang+Rust tests, and Python `pytest` on every push and pull request, then push to GitHub and confirm a green CI run.
- **Dependencies:** `P1-T2`, `P1-T3`
- **Files to Create or Edit:**
  - Create: `.github/workflows/ci.yml`
  - Edit: `docs/PROGRESS.md`

### Exact Steps and Commands
1. Create `.github/workflows/ci.yml` with:
   - Triggers: `push` on `main` and `pull_request` on `main`.
   - Runner: `runs-on: ubuntu-24.04`.
   - Job 1 (`rust-native-ci`):
     - `actions/checkout@v4`
     - Install system dependencies: `sudo apt-get update && sudo apt-get install -y nasm clang cmake build-essential`
     - Install Rust toolchain (`dtolnay/rust-toolchain@stable` with `components: rustfmt, clippy` — `VERIFY` action tag)
     - Run `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test` inside `rust_core/`.
   - Job 2 (`python-ml-ci`):
     - `actions/checkout@v4`
     - `actions/setup-python@v5` with `python-version: "3.12"`
     - Install `py_ml/requirements.txt` and run `pytest -v` inside `py_ml/`.
2. Commit and push to your GitHub repository:
   ```bash
   git remote add origin <YOUR_GITHUB_REPO_URL>
   git push -u origin main
   ```
3. Open the GitHub Actions tab in your repository and verify both `rust-native-ci` and `python-ml-ci` pass 100% green.

### Inputs, Outputs, Edge Cases, and Error Handling
- **Inputs:** Git push to `main` branch on GitHub.
- **Outputs:** Green GitHub Actions workflow run on `ubuntu-24.04`.
- **Edge Cases & Error Handling:**
  - If `clang++` version on `ubuntu-24.04` emits any new warnings, fix them in `cpp_engine/src/target_runner.cpp` rather than disabling `-Wall -Wextra`.
  - If `cargo fmt --check` fails in CI, run `cargo fmt` locally inside `rust_core/` and push the fix.

### Tests and Pass Criteria
- Both `rust-native-ci` and `python-ml-ci` jobs complete with green checkmarks on GitHub Actions (`ubuntu-24.04`).
- Phase 1 Exit Gate in `docs/PLAN.md` is 100% satisfied.

### Git Commit Message
```text
ci(github): add ubuntu-24.04 workflow for Rust, NASM, C++20, and Python tests
```

### Ready-to-Copy Prompt
```text
Read docs/PROGRESS.md, AGENTS.md, and docs/tasks/PHASE-1-TASKS.md (only subtask P1-T4).
Execute subtask P1-T4:
1. Create .github/workflows/ci.yml pinned to ubuntu-24.04 running rust-native-ci (nasm, clang, cargo fmt --check, cargo clippy, cargo test) and python-ml-ci (pytest).
2. Verify all local checks still pass (cd rust_core && cargo test -j 2; cd ../py_ml && pytest -v).
Do NOT start Phase 2 tasks.
Update docs/PROGRESS.md to mark P1-T4 and Phase 1 complete, set Phase 2 (P2-T1) as the next task, and record the CI status, then stop.
```