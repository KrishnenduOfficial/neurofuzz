"""Offline stall-triggered Brain 2 (Strategist) inference bridge for NeuroFuzz v2.0.

Invoked by `neurofuzz fuzz --strategist-cmd ...` only when coverage stalls.
Supports:
  1. Local `llama-cli` GGUF inference (`--gguf <model.gguf> --llama-cli <path>`), or
  2. Deterministic offline structural mutation fallback when no GGUF is supplied.
Writes strict JSON (`{"tokens": [...], "seeds_hex": [...]}`) to `--out`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any


def heuristic_stall_break(context: dict[str, Any]) -> dict[str, Any]:
    """Deterministic zero-dependency offline fallback for tests and CPU-only hosts."""
    target = str(context.get("target", "generic")).lower()
    samples_hex = context.get("sample_seeds_hex", [])
    tokens: list[str] = []
    seeds: list[bytes] = []

    if "json" in target:
        tokens = ["null", "true", "false", "-0", "1e309", "\\u0000", "[[[[]]]]"]
        seeds = [
            b'{"a":[null,true,false,-0,1e309,"\\u0000"]}',
            b"[[[[[[[[[[[[[[[[0]]]]]]]]]]]]]]]]",
        ]
    elif "png" in target:
        tokens = ["IHDR", "PLTE", "IDAT", "IEND", "tRNS", "zTXt"]
        seeds = [b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00"]
    elif "xml" in target:
        tokens = ["<?xml", "<!DOCTYPE", "<!ENTITY", "<![CDATA[", "xmlns"]
        seeds = [b"<?xml version='1.0'?><!DOCTYPE a [<!ENTITY x '1'>]><a>&x;</a>"]
    else:
        tokens = ["\x00\x00\x00\x00", "\xff\xff\xff\xff"]
        if samples_hex:
            base = bytes.fromhex(samples_hex[0])
            seeds = [base + base, base[::-1]]
        else:
            seeds = [b"\x00" * 16, b"\xff" * 16]

    return {
        "tokens": tokens,
        "seeds_hex": [s.hex() for s in seeds],
    }


def run_local_gguf(llama_cli: str, gguf_path: Path, context: dict[str, Any]) -> dict[str, Any]:
    prompt = (
        "Output ONLY valid JSON with keys `tokens` (array of strings) and `seeds_hex` "
        "(array of hex strings) to break a fuzzing coverage stall.\n"
        f"Context: {json.dumps(context, sort_keys=True)}\nJSON:"
    )
    proc = subprocess.run(
        [llama_cli, "-m", str(gguf_path), "-n", "256", "--temp", "0.3", "-p", prompt],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    text = proc.stdout.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict) and ("tokens" in parsed or "seeds_hex" in parsed):
            return {
                "tokens": [str(t) for t in parsed.get("tokens", [])][:32],
                "seeds_hex": [str(h) for h in parsed.get("seeds_hex", [])][:16],
            }
    return heuristic_stall_break(context)


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Brain 2 Strategist stall-breaker")
    parser.add_argument("--context", required=True, type=Path, help="Stall context JSON from neurofuzz")
    parser.add_argument("--out", required=True, type=Path, help="Output JSON with tokens & seeds_hex")
    parser.add_argument("--gguf", type=Path, default=None, help="Optional local Q4_K_M GGUF model")
    parser.add_argument("--llama-cli", default="llama-cli", help="Path to local llama.cpp CLI binary")
    args = parser.parse_args()

    ctx = json.loads(args.context.read_text(encoding="utf-8"))
    if args.gguf and args.gguf.is_file():
        result = run_local_gguf(args.llama_cli, args.gguf, ctx)
    else:
        result = heuristic_stall_break(ctx)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
