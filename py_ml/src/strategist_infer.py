"""Offline stall-triggered Brain 2 (Strategist) inference bridge for NeuroFuzz v2.1.

Invoked asynchronously by `neurofuzz fuzz --strategist-cmd ...` only when coverage stalls.
Supports three offline backends (in priority order):
  1. Persistent local `llama-server` HTTP endpoint (`--server-url http://127.0.0.1:8080`),
  2. One-shot local `llama-cli` GGUF invocation (`--gguf <model.gguf> --llama-cli <path> [--n-gpu-layers N]`),
  3. Deterministic zero-dependency heuristic fallback.
Writes strict JSON (`{"tokens": [...], "seeds_hex": [...]}`) to `--out`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]")
_HELP_CACHE: dict[str, str] = {}

SYSTEM_PROMPT = (
    "You are NeuroFuzz Brain 2 (Strategist), an offline security-testing assistant. "
    "Given a target parser name, sample corpus seeds, and optional harness context, "
    "output strictly valid JSON with two keys: "
    "`tokens` (list of short ASCII/hex format tokens to add to the fuzzer dictionary) and "
    "`seeds_hex` (list of hex-encoded structural boundary inputs to break coverage stalls)."
)

STRATEGIST_SCHEMA_DICT: dict[str, Any] = {
    "type": "object",
    "properties": {
        "tokens": {
            "type": "array",
            "items": {"type": "string", "maxLength": 20},
            "minItems": 1,
            "maxItems": 8,
        },
        "seeds_hex": {
            "type": "array",
            "items": {"type": "string", "maxLength": 48},
            "minItems": 1,
            "maxItems": 2,
        },
    },
    "required": ["tokens", "seeds_hex"],
    "additionalProperties": False,
}

STRATEGIST_JSON_SCHEMA = json.dumps(STRATEGIST_SCHEMA_DICT, separators=(",", ":"))


def _detect_cpu_threads(cap: int = 7, reserve_cpus: int = 1) -> int:
    """Respects Linux cgroup v2 CPU quotas and reserves core(s) for the fuzzing loop."""
    detected = None
    cgroup_max = Path("/sys/fs/cgroup/cpu.max")
    if cgroup_max.is_file():
        try:
            quota, period = cgroup_max.read_text(encoding="utf-8").strip().split()[:2]
            if quota != "max" and int(period) > 0:
                detected = max(1, int(quota) // int(period))
        except Exception:
            pass
    if detected is None:
        try:
            detected = len(os.sched_getaffinity(0))
        except AttributeError:
            detected = os.cpu_count() or 4
    usable = max(1, detected - reserve_cpus) if detected > 1 else 1
    return min(usable, cap)


def heuristic_stall_break(context: dict[str, Any]) -> dict[str, Any]:
    """Deterministic zero-dependency offline fallback for tests and CPU-only hosts."""
    target = str(context.get("target", "generic")).lower()
    samples_hex = context.get("sample_seeds_hex") or context.get("stalled_corpus_samples_hex") or []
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
        seeds = [
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00"
        ]
    elif "xml" in target:
        tokens = ["<?xml", "<!DOCTYPE", "<!ENTITY", "<![CDATA[", "xmlns"]
        seeds = [b"<?xml version='1.0'?><!DOCTYPE a [<!ENTITY x '1'>]><a>&x;</a>"]
    elif "sql" in target:
        tokens = ["SELECT", "UNION", "PRAGMA", "TRIGGER", "RECURSIVE", "VACUUM"]
        seeds = [b"CREATE TABLE t(a INT); WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c LIMIT 8) SELECT * FROM c;"]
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


def _normalize_user_payload(context: dict[str, Any]) -> dict[str, Any]:
    """Maps runtime neurofuzz stall context onto the exact QLoRA training payload schema."""
    samples = context.get("stalled_corpus_samples_hex")
    if not samples:
        samples = context.get("sample_seeds_hex", [])
    if not samples and context.get("recent_tokens"):
        samples = [
            str(tok).encode("utf-8", errors="ignore")[:64].hex()
            for tok in context["recent_tokens"][:4]
        ]
    return {
        "target": str(context.get("target", "generic")),
        "stalled_corpus_samples_hex": [str(s)[:128] for s in list(samples)[:4]],
        "harness_excerpt": str(context.get("harness_excerpt", ""))[:400],
    }


def _get_llama_help(llama_cli: str) -> str:
    if llama_cli not in _HELP_CACHE:
        try:
            proc = subprocess.run(
                [llama_cli, "--help"],
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
            _HELP_CACHE[llama_cli] = (proc.stdout or "") + "\n" + (proc.stderr or "")
        except OSError:
            _HELP_CACHE[llama_cli] = ""
    return _HELP_CACHE[llama_cli]


def _extract_strategist_json(raw_text: str) -> dict[str, Any] | None:
    cleaned = _ANSI_RE.sub("", raw_text).strip()
    if not cleaned:
        return None

    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    idx = 0
    while idx < len(cleaned):
        brace = cleaned.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(cleaned, brace)
            if isinstance(obj, dict) and ("tokens" in obj or "seeds_hex" in obj):
                found.append(obj)
            idx = max(end, brace + 1)
        except json.JSONDecodeError:
            idx = brace + 1

    if not found:
        return None

    parsed = found[-1]
    raw_tokens = parsed.get("tokens", [])
    raw_seeds = parsed.get("seeds_hex", [])
    if not isinstance(raw_tokens, list):
        raw_tokens = []
    if not isinstance(raw_seeds, list):
        raw_seeds = []
    valid_seeds: list[str] = []
    for item in raw_seeds:
        h = str(item).strip()
        if not h:
            continue
        if len(h) % 2 == 1:
            h = h[:-1]
        if not h:
            continue
        try:
            bytes.fromhex(h)
            valid_seeds.append(h)
        except ValueError:
            continue
    tokens = [str(t) for t in raw_tokens if str(t)][:32]
    if not tokens and not valid_seeds:
        return None
    return {
        "tokens": tokens,
        "seeds_hex": valid_seeds[:16],
    }


def run_local_server_with_meta(
    server_url: str,
    context: dict[str, Any],
    *,
    timeout: int = 60,
    max_tokens: int = 256,
    strict_gguf: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Queries a persistent local `llama-server` over localhost HTTP (no cold GGUF reload)."""
    user_payload = _normalize_user_payload(context)
    user_prompt = json.dumps(user_payload, sort_keys=True)
    endpoint = f"{server_url.rstrip('/')}/v1/chat/completions"

    body = {
        "model": "neurofuzz-strategist",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.2,
        "max_tokens": max_tokens,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "strategist_output",
                "strict": True,
                "schema": STRATEGIST_SCHEMA_DICT,
            },
        },
    }

    meta: dict[str, Any] = {
        "source": "heuristic_fallback",
        "backend": "llama_server",
        "threads": None,
        "error": None,
        "raw_preview": "",
    }
    try:
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp_raw = resp.read().decode("utf-8", errors="replace")
        resp_obj = json.loads(resp_raw)
        choices = resp_obj.get("choices") or []
        content = ""
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            content = str(msg.get("content", ""))
        meta["raw_preview"] = _ANSI_RE.sub("", content)[-320:]
        parsed = _extract_strategist_json(content)
        if parsed is not None:
            meta["source"] = "gguf"
            return parsed, meta
        meta["error"] = "no_valid_strategist_json_in_server_output"
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[-320:]
        meta["error"] = f"HTTPError(status={exc.code})"
        meta["raw_preview"] = _ANSI_RE.sub("", err_body)
    except Exception as exc:
        meta["error"] = f"{type(exc).__name__}: {exc}"

    if strict_gguf:
        raise RuntimeError(
            f"Strict llama-server inference failed ({meta['error']}): {meta['raw_preview']}"
        )
    return heuristic_stall_break(context), meta


def run_local_gguf_with_meta(
    llama_cli: str,
    gguf_path: Path,
    context: dict[str, Any],
    *,
    timeout: int = 90,
    max_tokens: int = 256,
    n_gpu_layers: int = 0,
    strict_gguf: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    user_payload = _normalize_user_payload(context)
    user_prompt = json.dumps(user_payload, sort_keys=True)
    help_text = _get_llama_help(llama_cli)
    threads = _detect_cpu_threads(cap=7, reserve_cpus=1)

    cmd = [
        llama_cli,
        "-m",
        str(gguf_path),
        "-c",
        "1024",
        "-t",
        str(threads),
        "-n",
        str(max_tokens),
        "--temp",
        "0.2",
        "-p",
        user_prompt,
    ]
    if n_gpu_layers != 0:
        if "--gpu-layers" in help_text or "-ngl" in help_text:
            cmd.extend(["-ngl", str(n_gpu_layers)])
    if "--system-prompt" in help_text:
        cmd.extend(["--system-prompt", SYSTEM_PROMPT])
    elif "-sys" in help_text:
        cmd.extend(["-sys", SYSTEM_PROMPT])
    if "--json-schema" in help_text:
        cmd.extend(["--json-schema", STRATEGIST_JSON_SCHEMA])
    if "--single-turn" in help_text:
        cmd.append("--single-turn")
    elif "--no-conversation" in help_text:
        cmd.append("--no-conversation")
    elif "-no-cnv" in help_text:
        cmd.append("-no-cnv")
    if "--simple-io" in help_text:
        cmd.append("--simple-io")
    if "--no-display-prompt" in help_text:
        cmd.append("--no-display-prompt")
    if "--no-warmup" in help_text:
        cmd.append("--no-warmup")

    meta: dict[str, Any] = {
        "source": "heuristic_fallback",
        "backend": "llama_cli",
        "threads": threads,
        "n_gpu_layers": n_gpu_layers,
        "error": None,
        "raw_preview": "",
    }
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=timeout,
            check=True,
        )
        raw = proc.stdout.strip()
        meta["raw_preview"] = _ANSI_RE.sub("", raw)[-320:]
        parsed = _extract_strategist_json(raw)
        if parsed is not None:
            meta["source"] = "gguf"
            return parsed, meta
        meta["error"] = "no_valid_strategist_json_in_gguf_output"
    except subprocess.CalledProcessError as exc:
        err_tail = ((exc.stderr or "") + " " + (exc.stdout or "")).strip()[-320:]
        meta["error"] = f"CalledProcessError(rc={exc.returncode})"
        meta["raw_preview"] = _ANSI_RE.sub("", err_tail)
    except Exception as exc:
        meta["error"] = f"{type(exc).__name__}: {exc}"

    if strict_gguf:
        raise RuntimeError(
            f"Strict GGUF inference failed ({meta['error']}): {meta['raw_preview']}"
        )
    return heuristic_stall_break(context), meta


def run_local_gguf(llama_cli: str, gguf_path: Path, context: dict[str, Any]) -> dict[str, Any]:
    result, _ = run_local_gguf_with_meta(llama_cli, gguf_path, context)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Brain 2 Strategist stall-breaker")
    parser.add_argument("--context", required=True, type=Path, help="Stall context JSON from neurofuzz")
    parser.add_argument("--out", required=True, type=Path, help="Output JSON with tokens & seeds_hex")
    parser.add_argument(
        "--server-url",
        default=None,
        help="Optional persistent local llama-server base URL (e.g. http://127.0.0.1:8080)",
    )
    parser.add_argument("--gguf", type=Path, default=None, help="Optional local Q4_K_M GGUF model")
    parser.add_argument("--llama-cli", default="llama-cli", help="Path to local llama.cpp CLI binary")
    parser.add_argument("--n-gpu-layers", type=int, default=0, help="GPU layers to offload (-ngl)")
    parser.add_argument("--timeout", type=int, default=90, help="Inference timeout in seconds")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max tokens for GGUF generation")
    parser.add_argument("--strict-gguf", action="store_true", help="Fail instead of falling back to heuristic")
    parser.add_argument("--meta-jsonl", type=Path, default=None, help="Optional JSONL telemetry log")
    args = parser.parse_args()

    ctx = json.loads(args.context.read_text(encoding="utf-8"))
    if args.server_url:
        result, meta = run_local_server_with_meta(
            args.server_url,
            ctx,
            timeout=args.timeout,
            max_tokens=args.max_tokens,
            strict_gguf=args.strict_gguf,
        )
    elif args.gguf and args.gguf.is_file():
        result, meta = run_local_gguf_with_meta(
            args.llama_cli,
            args.gguf,
            ctx,
            timeout=args.timeout,
            max_tokens=args.max_tokens,
            n_gpu_layers=args.n_gpu_layers,
            strict_gguf=args.strict_gguf,
        )
    else:
        result = heuristic_stall_break(ctx)
        meta = {"source": "heuristic", "backend": "heuristic", "error": None, "raw_preview": ""}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    if args.meta_jsonl is not None:
        args.meta_jsonl.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            **meta,
            "tokens_count": len(result.get("tokens", [])),
            "seeds_hex_count": len(result.get("seeds_hex", [])),
        }
        with args.meta_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")


if __name__ == "__main__":
    main()
