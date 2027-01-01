"""Unit tests for Brain 2 (Strategist) dataset builder, dry-run QLoRA manifest, and offline inference."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from strategist_dataset import build_strategist_examples, write_jsonl
from strategist_infer import heuristic_stall_break
from train_strategist import train_qlora


def test_strategist_dataset_and_dry_run_manifest(tmp_path: Path) -> None:
    blobs = [
        b'{"a": 1, "ok": true}',
        b'[1, 2, 3, null]',
        b'{"nested": {"k": -0}}',
        b'"escaped\\u0000string"',
        b'[false, 1e309]',
    ]
    examples = build_strategist_examples("cjson", blobs, harness_snippet="cJSON_Parse(buf);")
    assert len(examples) >= 1
    assert len(examples[0]["messages"]) == 3

    ds_path = tmp_path / "train.jsonl"
    assert write_jsonl(examples, ds_path) == len(examples)

    manifest_path = train_qlora(
        dataset_path=ds_path,
        out_dir=tmp_path / "bundle",
        target_name="cjson",
        dry_run=True,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["target"] == "cjson"
    assert len(manifest["artifacts"]) == 1
    assert len(manifest["artifacts"][0]["sha256"]) == 64


def test_strategist_offline_heuristic_returns_tokens_and_seeds() -> None:
    res = heuristic_stall_break({"target": "cjson", "sample_seeds_hex": ["7b7d"]})
    assert len(res["tokens"]) >= 3
    assert len(res["seeds_hex"]) >= 1
    assert bytes.fromhex(res["seeds_hex"][0]).startswith(b"{")


def test_strategist_llama_server_mode_parses_strict_json() -> None:
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from strategist_infer import run_local_server_with_meta

    seen_payloads: list[dict] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            seen_payloads.append(json.loads(self.rfile.read(length).decode("utf-8")))
            resp = {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "tokens": ["1e309", "\\u0000"],
                                    "seeds_hex": ["7b2261223a317d"],
                                }
                            )
                        }
                    }
                ]
            }
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        res, meta = run_local_server_with_meta(
            f"http://127.0.0.1:{port}",
            {"target": "cjson", "sample_seeds_hex": ["7b7d"]},
            timeout=5,
            strict_gguf=True,
        )
    finally:
        server.shutdown()
        server.server_close()

    assert meta["source"] == "gguf"
    assert meta["backend"] == "llama_server"
    assert res["tokens"] == ["1e309", "\\u0000"]
    assert res["seeds_hex"] == ["7b2261223a317d"]
    assert seen_payloads[0]["response_format"]["type"] == "json_schema"
