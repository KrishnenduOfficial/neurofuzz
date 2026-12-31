# Contributing to NeuroFuzz

Thanks for your interest in contributing to NeuroFuzz. Every contribution should preserve the project's core invariants: **offline-by-default execution**, **strict FFI safety**, and **8 GB RAM WSL2 buildability**.

## Local Development Setup

Follow the prerequisites in [`README.md`](README.md#prerequisites--wsl2-ubuntu-setup) (Ubuntu 24.04 / WSL2, `nasm`, `clang`, `cmake`, Rust `1.101.0`, ONNX Runtime `v1.32.0`, and `py_ml/.venv`).

Use `-j 2` for Cargo builds on 8 GB RAM hosts to avoid OOM kills.

## Mandatory Pre-PR Verification

Run both suites locally before opening a pull request:

```bash
# Native Rust + C++20 + x86_64 NASM suite
cd rust_core
cargo fmt --check
NEUROFUZZ_TARGET=cjson cargo clippy --all-targets -- -D warnings
NEUROFUZZ_TARGET=cjson cargo test -j 2

# Python ML, ONNX export, and DuckDB analytics suite
cd ../py_ml
source .venv/bin/activate
pytest -v
deactivate
```

## Architectural & Safety Rules

1. **Zero Network Calls in `neurofuzz`:** Never add HTTP/networking crates or outbound telemetry to `rust_core/`, `cpp_engine/`, or `asm/`.
2. **`unsafe` Isolation:** All `unsafe` Rust blocks and `extern "C"` declarations must remain strictly isolated in `rust_core/src/ffi.rs`.
3. **C++ Exception Safety:** Every C++ function exposed over `extern "C"` must catch all exceptions (`try { ... } catch (...)`) before returning.
4. **Bounded Resources:** Keep target inputs clamped to `65,536` bytes, enforce `setitimer`/`SIGALRM` timeouts, and avoid heap allocations that can leak across `siglongjmp`.
5. **Commercial-Safe Licenses Only:** Vendored targets, datasets, and dependencies must use permissive licenses (Apache-2.0, MIT, BSD, zlib, libpng, CC0, or CC-BY).

## Adding a New Vendored QA Target

1. Vendor the upstream C/C++ library and its license under `targets/<name>/vendor/`.
2. Add a persistent-mode harness in `targets/<name>/harness.cpp` implementing `nf_target_fuzz_one(const uint8_t* data, size_t len)` with static/bounded buffers.
3. Add minimal valid starter seeds under `targets/<name>/seeds/`.
4. Register `<name>` in `rust_core/build.rs` under `NEUROFUZZ_TARGET`.
5. Verify with `NEUROFUZZ_TARGET=<name> cargo test -j 2`.

## Pull Request Process

1. Branch off `main` using a descriptive name (`feat/...`, `fix/...`, `docs/...`, `test/...`).
2. Keep PRs focused and use [Conventional Commits](https://www.conventionalcommits.org/) (`feat(...)`, `fix(...)`, `docs(...)`, `test(...)`, `chore(...)`).
3. Ensure `.github/workflows/ci.yml` (`rust-native-ci` and `python-ml-ci`) passes 100% green on `ubuntu-24.04`.
