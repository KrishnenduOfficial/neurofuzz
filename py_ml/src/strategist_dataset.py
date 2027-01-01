"""Brain 2 (Strategist) QLoRA dataset synthesizer for NeuroFuzz v2.0.

Converts coverage-expanding warmup/fuzz seeds, optional harness context, and crash
artifacts into chat-format instruction-tuning JSONL targeting Apache-2.0
Qwen2.5-Coder-1.5B/3B-Instruct.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = (
    "You are NeuroFuzz Brain 2 (Strategist), an offline security-testing assistant. "
    "Given a target parser name, sample corpus seeds, and optional harness context, "
    "output strictly valid JSON with two keys: "
    "`tokens` (list of short ASCII/hex format tokens to add to the fuzzer dictionary) and "
    "`seeds_hex` (list of hex-encoded structural boundary inputs to break coverage stalls)."
)

TOKEN_RE = re.compile(rb"[A-Za-z0-9_\-/:;{}\[\]<>=\"'\\]{2,24}")


def extract_candidate_tokens(samples: list[bytes], max_tokens: int = 16) -> list[str]:
    """Extracts deterministic, deduplicated structural tokens from corpus bytes."""
    counts: dict[str, int] = {}
    for blob in samples:
        for match in TOKEN_RE.findall(blob[:512]):
            try:
                tok = match.decode("ascii")
            except UnicodeDecodeError:
                continue
            counts[tok] = counts.get(tok, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [tok for tok, _ in ranked[:max_tokens]]


def build_strategist_examples(
    target_name: str,
    seed_blobs: list[bytes],
    harness_snippet: str = "",
    max_examples: int = 512,
    window_size: int = 4,
) -> list[dict[str, Any]]:
    """Builds deterministic QLoRA chat-format examples from coverage-expanding seeds."""
    cleaned = [b[:512] for b in seed_blobs if b]
    if not cleaned:
        return []

    examples: list[dict[str, Any]] = []
    step = max(1, window_size // 2)
    for start in range(0, len(cleaned), step):
        if len(examples) >= max_examples:
            break
        context_seeds = cleaned[start : start + window_size]
        next_seeds = cleaned[start + window_size : start + window_size + 2]
        if not next_seeds:
            next_seeds = context_seeds[-1:]

        tokens = extract_candidate_tokens(context_seeds + next_seeds, max_tokens=12)
        user_payload = {
            "target": target_name,
            "stalled_corpus_samples_hex": [s[:128].hex() for s in context_seeds],
            "harness_excerpt": harness_snippet[:800],
        }
        assistant_payload = {
            "tokens": tokens,
            "seeds_hex": [s[:256].hex() for s in next_seeds],
        }
        examples.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(user_payload, sort_keys=True)},
                    {"role": "assistant", "content": json.dumps(assistant_payload, sort_keys=True)},
                ]
            }
        )
    return examples


def load_warmup_inputs(input_dir: Path, limit: int = 2000) -> list[bytes]:
    """Loads sorted input_*.bin (or generic seed files) from a directory."""
    files = sorted(input_dir.glob("input_*.bin"))
    if not files:
        files = sorted(p for p in input_dir.iterdir() if p.is_file() and not p.name.startswith("."))
    blobs: list[bytes] = []
    for path in files[:limit]:
        data = path.read_bytes()
        if data:
            blobs.append(data)
    return blobs


def write_jsonl(examples: list[dict[str, Any]], out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex, ensure_ascii=True) + "\n")
    return len(examples)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Brain 2 Strategist QLoRA JSONL dataset")
    parser.add_argument("--target", required=True, help="Target name (e.g., cjson, libpng)")
    parser.add_argument("--inputs", required=True, type=Path, help="Warmup or corpus seed directory")
    parser.add_argument("--out", required=True, type=Path, help="Destination JSONL file")
    parser.add_argument("--harness", type=Path, default=None, help="Optional target harness.cpp")
    parser.add_argument("--max-examples", type=int, default=512)
    args = parser.parse_args()

    harness_text = args.harness.read_text(encoding="utf-8", errors="ignore") if args.harness else ""
    blobs = load_warmup_inputs(args.inputs)
    examples = build_strategist_examples(
        target_name=args.target,
        seed_blobs=blobs,
        harness_snippet=harness_text,
        max_examples=args.max_examples,
    )
    count = write_jsonl(examples, args.out)
    print(f"Wrote {count} strategist QLoRA examples to {args.out}")


if __name__ == "__main__":
    main()
