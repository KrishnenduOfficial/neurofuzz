"""Detached Modal batch runner for sharded NeuroFuzz v2.0 40-CVE campaign slices."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import modal

app = modal.App("neurofuzz-cve-suite")
vol = modal.Volume.from_name("neurofuzz-vol", create_if_missing=True)

image = (
    modal.Image.from_registry("ubuntu:24.04", add_python="3.11")
    .apt_install("build-essential", "clang", "cmake", "curl", "git", "llvm", "nasm", "pkg-config")
    .add_local_dir(".", remote_path="/src/neurofuzz", ignore=[".git", "rust_core/target", "py_ml/.venv"])
)


@app.function(image=image, cpu=2.0, memory=4096, timeout=3600, volumes={"/vol": vol})
def run_slice(start: int = 0, limit: int = 1, minutes: float = 0.25, seed: int = 42) -> str:
    manifest = json.loads(Path("/src/neurofuzz/benchmarks/cve_suite/manifest.json").read_text())
    sliced = manifest["entries"][start : start + limit]
    sub_manifest = Path("/tmp/slice_manifest.json")
    sub_manifest.write_text(json.dumps({**manifest, "count": len(sliced), "entries": sliced}, indent=2))

    out_dir = Path(f"/vol/cve_campaign/slice_{start}_{start + len(sliced)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "python3",
        "/src/neurofuzz/benchmarks/cve_suite/run_campaign.py",
        "--manifest", str(sub_manifest),
        "--binary", "/src/neurofuzz/rust_core/target/release/neurofuzz",
        "--seeds-dir", "/src/neurofuzz/targets/cjson/seeds",
        "--model", "/src/neurofuzz/models/cjson/reflex.onnx",
        "--out-dir", str(out_dir),
        "--limit", str(len(sliced)),
        "--minutes", str(minutes),
        "--seed", str(seed),
    ]
    subprocess.run(cmd, check=True)
    vol.commit()
    return str(out_dir / "campaign_results.json")


@app.local_entrypoint()
def main(start: int = 0, limit: int = 1, minutes: float = 0.25, seed: int = 42) -> None:
    report = run_slice.remote(start=start, limit=limit, minutes=minutes, seed=seed)
    print(f"Slice report written to volume: {report}")
