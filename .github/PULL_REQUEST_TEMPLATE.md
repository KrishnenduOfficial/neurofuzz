## Summary

<!-- Describe what this PR changes and why. -->

## Changes
-

## Verification
- [ ] `cd rust_core && cargo fmt --check`
- [ ] `cd rust_core && NEUROFUZZ_TARGET=cjson cargo clippy --all-targets -- -D warnings`
- [ ] `cd rust_core && NEUROFUZZ_TARGET=cjson cargo test -j 2`
- [ ] `cd py_ml && pytest -v`

## Safety & Offline Checklist
- [ ] No outbound network calls or telemetry added to the `neurofuzz` binary
- [ ] Any `unsafe` Rust code remains isolated in `rust_core/src/ffi.rs`
- [ ] C++ FFI boundaries trap all exceptions before crossing `extern "C"`
