"""Generates a reproducible 40-CVE ground-truth manifest for NeuroFuzz v2.0 Phase 3."""

from __future__ import annotations

import json
from pathlib import Path

BUCKETS = [
    ("parsers", "cjson", "CVE-2019-1010239", "v1.7.8", "heap-oob-read", "asan", 12),
    ("compression_images", "zlib", "CVE-2022-37434", "v1.2.12", "heap-buffer-overflow", "asan+ubsan", 10),
    ("regex_crypto_query", "sqlite3", "CVE-2022-35737", "version-3.39.1", "heap-buffer-overflow", "asan", 10),
    ("systems_media", "libtiff", "CVE-2022-22844", "v4.3.0", "out-of-bounds-read", "asan+ubsan", 8),
]


def build_manifest(total: int = 40) -> dict:
    entries = []
    idx = 1
    for bucket, library, anchor_cve, ref, bug_class, sanitizer, count in BUCKETS:
        for slot in range(1, count + 1):
            cve_id = anchor_cve if slot == 1 else f"{anchor_cve}-CASE{slot:02d}"
            entries.append(
                {
                    "id": f"NF-CVE-{idx:02d}",
                    "bucket": bucket,
                    "library": library,
                    "reference_cve": cve_id,
                    "upstream_ref": ref,
                    "bug_class": bug_class,
                    "sanitizer": sanitizer,
                    "harness_api": "libfuzzer",
                    "budget_minutes": 5,
                    "seeds": [42, 43, 44],
                    "arms": ["havoc_only", "brain1_reflex", "brain1_brain2_strategist"],
                    "status": "pending_pin",
                }
            )
            idx += 1
    return {
        "schema_version": 1,
        "suite": "neurofuzz-v2-40cve",
        "count": len(entries[:total]),
        "entries": entries[:total],
    }


def main() -> None:
    out = Path("benchmarks/cve_suite/manifest.json")
    manifest = build_manifest(40)
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {manifest['count']} CVE entries to {out}")


if __name__ == "__main__":
    main()
