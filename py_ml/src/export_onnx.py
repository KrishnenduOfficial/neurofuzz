"""Combined forward + input-gradient (dY/dX) ONNX exporter for Brain 1 (The Reflex).

Exports a single deterministic `reflex.onnx` graph (`docs/ARCHITECTURE.md` Section 4
& `docs/DECISIONS.md` ADR-007):
- Input:  `input_bytes` (`float32[B, 1024]`)
- Output: `edge_probs`  (`float32[B, K]`)   — sigmoid edge probabilities
          `input_grads` (`float32[B, 1024]`) — exact d(sum(edge_probs)) / d(input_bytes)

Uses explicit analytical backward ops (`matmul`, ReLU mask, `conv_transpose1d`) so the
exported ONNX opset-17 graph is fully supported by native C++ ONNX Runtime with zero
Python runtime dependency.
"""

from __future__ import annotations

import argparse
import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import onnx
import torch
import torch.nn.functional as F
from torch import nn

from src.model import DEFAULT_INPUT_LEN, ReflexSurrogate

DEFAULT_OPSET_VERSION = 17
DEFAULT_MAX_ONNX_MB = 20.0


@dataclass(frozen=True)
class OnnxExportSummary:
    """Metadata summary returned after exporting and validating `reflex.onnx`."""

    onnx_path: Path
    size_bytes: int
    size_mb: float
    input_len: int
    num_active_edges: int
    opset_version: int


class ReflexSaliencyExport(nn.Module):
    """Wraps a trained `ReflexSurrogate` to emit `(edge_probs, input_grads)` in one pass."""

    def __init__(self, surrogate: ReflexSurrogate) -> None:
        super().__init__()
        self.surrogate = surrogate

    def forward(self, input_bytes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute edge probabilities and exact input-byte saliency gradients."""
        s = self.surrogate

        # --- Forward pass ---
        h0 = input_bytes.unsqueeze(1)                                  # [B, 1, 1024]
        z1 = s.conv1(h0)                                               # [B, 64, 512]
        a1 = torch.relu(z1)
        z2 = s.conv2(a1)                                               # [B, 128, 256]
        a2 = torch.relu(z2)
        z3 = s.conv3(a2)                                               # [B, 256, 64]
        a3 = torch.relu(z3)
        coarse = a3.reshape(-1, 256, 16, 4).mean(dim=3).flatten(1)     # [B, 4096]
        g_mean = a3.mean(dim=2)                                        # [B, 256]
        g_max = torch.amax(a3, dim=2)                                  # [B, 256]
        feat = torch.cat([coarse, g_mean, g_max], dim=1)               # [B, 4608]
        z4 = s.fc1(feat)                                               # [B, 416]
        a4 = torch.relu(z4)
        logits = s.fc2(a4)                                             # [B, K]
        edge_probs = torch.sigmoid(logits)

        # --- Exact analytical backward pass for d(sum(edge_probs)) / d(input_bytes) ---
        d_logits = edge_probs * (1.0 - edge_probs)
        d_a4 = torch.matmul(d_logits, s.fc2.weight)
        d_z4 = d_a4 * (z4 > 0).to(d_a4.dtype)
        d_feat = torch.matmul(d_z4, s.fc1.weight)

        d_coarse = d_feat[:, :4096]
        d_g_mean = d_feat[:, 4096:4352]
        d_g_max = d_feat[:, 4352:]

        d_a3_coarse = (
            d_coarse.reshape(-1, 256, 16, 1)
            .expand(-1, 256, 16, 4)
            .reshape(-1, 256, 64)
            / 4.0
        )
        d_a3_mean = d_g_mean.unsqueeze(2) / 64.0
        max_mask = (a3 == g_max.unsqueeze(2)).to(d_a4.dtype)
        max_mask = max_mask / max_mask.sum(dim=2, keepdim=True)
        d_a3_max = d_g_max.unsqueeze(2) * max_mask

        d_a3 = d_a3_coarse + d_a3_mean + d_a3_max
        d_z3 = d_a3 * (z3 > 0).to(d_a3.dtype)
        d_a2 = F.conv_transpose1d(
            d_z3,
            s.conv3.weight,
            bias=None,
            stride=s.conv3.stride[0],
            padding=s.conv3.padding[0],
        )
        d_z2 = d_a2 * (z2 > 0).to(d_a2.dtype)
        d_a1 = F.conv_transpose1d(
            d_z2,
            s.conv2.weight,
            bias=None,
            stride=s.conv2.stride[0],
            padding=s.conv2.padding[0],
        )
        d_z1 = d_a1 * (z1 > 0).to(d_a1.dtype)
        d_h0 = F.conv_transpose1d(
            d_z1,
            s.conv1.weight,
            bias=None,
            stride=s.conv1.stride[0],
            padding=s.conv1.padding[0],
        )
        input_grads = d_h0.squeeze(1)                                  # [B, 1024]

        return edge_probs, input_grads


def load_surrogate_from_checkpoint(
    weights_path: Path,
    edge_map_path: Path | None = None,
) -> ReflexSurrogate:
    """Load a trained `ReflexSurrogate` from `reflex_weights.pt` and optionally validate `edge_map.json`."""
    if not weights_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {weights_path}")

    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    input_len = int(checkpoint.get("input_len", DEFAULT_INPUT_LEN))
    num_active_edges = int(checkpoint["num_active_edges"])

    if edge_map_path is not None:
        if not edge_map_path.is_file():
            raise FileNotFoundError(f"Edge map file not found: {edge_map_path}")
        edge_map = json.loads(edge_map_path.read_text(encoding="utf-8"))
        map_num_active = int(edge_map["num_active"])
        map_input_len = int(edge_map["input_len"])
        if map_num_active != num_active_edges:
            raise ValueError(
                f"edge_map.json num_active={map_num_active} does not match "
                f"checkpoint num_active_edges={num_active_edges}"
            )
        if map_input_len != input_len:
            raise ValueError(
                f"edge_map.json input_len={map_input_len} does not match "
                f"checkpoint input_len={input_len}"
            )

    model = ReflexSurrogate(num_active_edges=num_active_edges, input_len=input_len)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def export_surrogate_to_onnx(
    surrogate: ReflexSurrogate,
    out_path: Path,
    opset_version: int = DEFAULT_OPSET_VERSION,
    max_size_mb: float = DEFAULT_MAX_ONNX_MB,
) -> OnnxExportSummary:
    """Export a `ReflexSurrogate` as a combined forward + gradient ONNX graph and verify it."""
    surrogate_cpu = surrogate.to("cpu").eval()
    exporter = ReflexSaliencyExport(surrogate_cpu).eval()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_input = torch.zeros((2, surrogate_cpu.input_len), dtype=torch.float32)

    export_kwargs: dict[str, object] = {
        "export_params": True,
        "opset_version": int(opset_version),
        "do_constant_folding": True,
        "input_names": ["input_bytes"],
        "output_names": ["edge_probs", "input_grads"],
        "dynamic_axes": {
            "input_bytes": {0: "batch_size"},
            "edge_probs": {0: "batch_size"},
            "input_grads": {0: "batch_size"},
        },
    }

    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(exporter, (dummy_input,), str(out_path), **export_kwargs)

    onnx.checker.check_model(str(out_path))

    size_bytes = out_path.stat().st_size
    size_mb = size_bytes / (1024.0 * 1024.0)
    if size_mb >= max_size_mb:
        raise ValueError(
            f"Exported ONNX model {out_path} is {size_mb:.2f} MB; "
            f"must be strictly under {max_size_mb:.2f} MB"
        )

    return OnnxExportSummary(
        onnx_path=out_path,
        size_bytes=size_bytes,
        size_mb=size_mb,
        input_len=surrogate_cpu.input_len,
        num_active_edges=surrogate_cpu.num_active_edges,
        opset_version=int(opset_version),
    )


def export_checkpoint_to_onnx(
    weights_path: Path,
    out_path: Path,
    edge_map_path: Path | None = None,
    opset_version: int = DEFAULT_OPSET_VERSION,
    max_size_mb: float = DEFAULT_MAX_ONNX_MB,
) -> OnnxExportSummary:
    """Load `reflex_weights.pt`, validate against `edge_map.json`, and export `reflex.onnx`."""
    surrogate = load_surrogate_from_checkpoint(weights_path, edge_map_path=edge_map_path)
    return export_surrogate_to_onnx(
        surrogate=surrogate,
        out_path=out_path,
        opset_version=opset_version,
        max_size_mb=max_size_mb,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export trained NeuroFuzz Brain 1 checkpoint to combined forward+gradient ONNX."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Path to trained reflex_weights.pt checkpoint from py_ml/src/train.py.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output path for exported reflex.onnx file.",
    )
    parser.add_argument(
        "--edge-map",
        type=Path,
        default=None,
        help="Optional edge_map.json to verify active-edge count and input length parity.",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=DEFAULT_OPSET_VERSION,
        help=f"ONNX opset version (default: {DEFAULT_OPSET_VERSION}).",
    )
    parser.add_argument(
        "--max-size-mb",
        type=float,
        default=DEFAULT_MAX_ONNX_MB,
        help=f"Maximum allowed ONNX model size in MB (default: {DEFAULT_MAX_ONNX_MB}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = export_checkpoint_to_onnx(
        weights_path=args.weights,
        out_path=args.out,
        edge_map_path=args.edge_map,
        opset_version=args.opset,
        max_size_mb=args.max_size_mb,
    )
    print(
        f"Exported {summary.onnx_path} "
        f"(size={summary.size_mb:.2f} MB, active_edges={summary.num_active_edges}, "
        f"opset={summary.opset_version}) — onnx.checker passed"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
