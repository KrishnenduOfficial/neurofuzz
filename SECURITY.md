# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `1.0.x` | :white_check_mark: |
| `< 1.0.0` | :x: |

## Reporting a Vulnerability

**Please do not report security vulnerabilities in public GitHub issues.**

Report suspected vulnerabilities privately using GitHub Security Advisories:

- **Private Advisory:** https://github.com/KrishnenduOfficial/neurofuzz/security/advisories/new

Include as much of the following as possible to speed up triage:
- Affected version or commit hash and environment (OS, WSL2/Linux, Rust/Clang/ONNX Runtime versions)
- Affected component (`rust_core`, `cpp_engine`, `asm`, `py_ml`, or `modal_jobs`)
- Minimal reproduction steps, CLI flags, and proof-of-concept input (if applicable)
- Impact assessment (e.g., memory corruption across FFI, sandbox escape, unintended network activity)

**Response targets:**
- Initial acknowledgment within **72 hours**
- Triage confirmation and remediation plan within **7 days**

## Scope

### In Scope
- Memory safety, UB, or pointer/bounds bugs across the Rust/C++/NASM FFI boundary (`rust_core/src/ffi.rs`, `cpp_engine/`, `asm/`)
- Uncaught C++ or ONNX Runtime exceptions unwinding across `extern "C"`
- Target runner timeout (`setitimer`/`SIGALRM`), signal-recovery (`sigsetjmp`), or `65,536`-byte input-clamp bypasses
- Unintended outbound network syscalls or telemetry violating NeuroFuzz's offline-by-default guarantee
- Path traversal or unsafe deserialization in `neurofuzz triage`, warm-up dataset handling, or ONNX model loading

### Out of Scope
- Crashes or vulnerabilities discovered *inside* the vendored third-party QA targets (`cJSON`, `zlib`, `libpng`) during fuzzing—please report those directly to their respective upstream maintainers
- Denial-of-service caused solely by intentionally raising resource limits (`--timeout-ms`, `--max-corpus`) beyond host RAM capacity

## Security Architecture & Audit

NeuroFuzz v1.0 enforces an offline-by-default execution model (`0` network syscalls verified via `strace`), strict `unsafe` isolation in `rust_core/src/ffi.rs`, C++ exception trapping before `extern "C"`, and bounded corpus/input limits. Full verification details are documented in [`docs/SECURITY_AUDIT.md`](docs/SECURITY_AUDIT.md).

## Authorized Defensive Use Only

NeuroFuzz is built strictly for defensive QA, coverage analysis, and reliability testing on authorized software targets. Do not use this tool against systems or binaries without explicit authorization.
