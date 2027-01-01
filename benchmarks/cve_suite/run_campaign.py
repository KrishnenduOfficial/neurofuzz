"""Orchestrates 3-way NeuroFuzz v2.0 CVE campaign runs and aggregates summary metrics."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path


def summarize_crashes(crashes_dir: Path) -> dict:
    jsons = sorted(crashes_dir.glob("*.json"))
    logs = sorted(crashes_dir.glob("*.log"))
    signals = sorted({json.loads(p.read_text(encoding="utf-8")).get("signal", 0) for p in jsons})
    return {
        "unique_crashes": len(jsons),
        "log_files": len(logs),
        "signals": signals,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NeuroFuzz v2.0 CVE campaign slice")
    parser.add_argument("--manifest", type=Path, default=Path("benchmarks/cve_suite/manifest.json"))
    parser.add_argument("--binary", type=Path, required=True, help="Compiled neurofuzz release binary")
    parser.add_argument("--seeds-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=1, help="Number of manifest entries to execute")
    parser.add_argument("--minutes", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strategist-cmd", type=str, default=None)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entries = manifest["entries"][: args.limit]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for entry in entries:
        cid = entry["id"]
        for arm in entry["arms"]:
            crashes_dir = args.out_dir / cid / arm
            crashes_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                str(args.binary),
                "fuzz",
                "--seeds", str(args.seeds_dir),
                "--model", str(args.model),
                "--crashes", str(crashes_dir),
                "--minutes", str(args.minutes),
                "--seed", str(args.seed),
                "--target-name", entry["library"],
            ]
            env = None
            if arm == "havoc_only":
                import os
                env = os.environ.copy()
                env["NEUROFUZZ_HAVOC_ONLY"] = "1"
            elif arm == "brain1_brain2_strategist" and args.strategist_cmd:
                cmd.extend(["--stall-sec", "5", "--strategist-cmd", args.strategist_cmd])

            t0 = time.monotonic()
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
            elapsed = round(time.monotonic() - t0, 2)
            summary = summarize_crashes(crashes_dir)
            results.append(
                {
                    "id": cid,
                    "reference_cve": entry["reference_cve"],
                    "arm": arm,
                    "elapsed_sec": elapsed,
                    **summary,
                    "stdout_tail": proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "",
                }
            )

    report_path = args.out_dir / "campaign_results.json"
    report_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
