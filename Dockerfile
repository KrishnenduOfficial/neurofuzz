# NeuroFuzz v2.1.0 — Reproducible Linux x86_64 Build & Fuzzing Container
# Example:
#   docker build --build-arg NEUROFUZZ_TARGET=cjson --build-arg NEUROFUZZ_SANITIZER=asan -t neurofuzz:v2.1.0 .
#   docker run --rm neurofuzz:v2.1.0 --help

FROM ubuntu:24.04 AS builder

ARG NEUROFUZZ_TARGET=cjson
ARG NEUROFUZZ_SANITIZER=none
ARG CARGO_JOBS=2
ARG ORT_VERSION=1.32.0
ARG RUST_VERSION=1.101.0

ENV DEBIAN_FRONTEND=noninteractive \
    ORT_ROOT=/opt/onnxruntime-linux-x64-${ORT_VERSION} \
    PATH="/root/.cargo/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        clang \
        cmake \
        curl \
        git \
        llvm \
        nasm \
        pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Install pinned Rust toolchain
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --default-toolchain "${RUST_VERSION}" --profile minimal

# Install ONNX Runtime C++ SDK
RUN mkdir -p /opt \
    && curl -fsSL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-${ORT_VERSION}.tgz" -o /tmp/ort.tgz \
    && tar -xzf /tmp/ort.tgz -C /opt \
    && rm -f /tmp/ort.tgz

WORKDIR /src/neurofuzz
COPY . .
RUN mkdir -p /src/neurofuzz/models

RUN cd rust_core \
    && NEUROFUZZ_TARGET="${NEUROFUZZ_TARGET}" \
       NEUROFUZZ_SANITIZER="${NEUROFUZZ_SANITIZER}" \
       cargo build --release -j "${CARGO_JOBS}"

FROM ubuntu:24.04 AS runtime

ARG ORT_VERSION=1.32.0
ENV DEBIAN_FRONTEND=noninteractive \
    ORT_ROOT=/opt/onnxruntime-linux-x64-${ORT_VERSION} \
    LD_LIBRARY_PATH=/opt/onnxruntime-linux-x64-${ORT_VERSION}/lib \
    ASAN_SYMBOLIZER_PATH=/usr/bin/llvm-symbolizer

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        libstdc++6 \
        llvm \
        python3 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/onnxruntime-linux-x64-${ORT_VERSION}/lib /opt/onnxruntime-linux-x64-${ORT_VERSION}/lib
COPY --from=builder /src/neurofuzz/rust_core/target/release/neurofuzz /usr/local/bin/neurofuzz
COPY --from=builder /src/neurofuzz/targets /opt/neurofuzz/targets
COPY --from=builder /src/neurofuzz/models /opt/neurofuzz/models
COPY --from=builder /src/neurofuzz/py_ml/src/strategist_infer.py /opt/neurofuzz/py_ml/src/strategist_infer.py
COPY --from=builder /src/neurofuzz/LICENSE /opt/neurofuzz/LICENSE
COPY --from=builder /src/neurofuzz/NOTICE /opt/neurofuzz/NOTICE

WORKDIR /opt/neurofuzz
ENTRYPOINT ["/usr/local/bin/neurofuzz"]
CMD ["--help"]
