"""Unit tests for py_ml/src/export_onnx.py (P3-T3)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from src.export_onnx import (
    DEFAULT_MAX_ONNX_MB,
    export_surrogate_to_onnx,
    main,
)
from src.model import ReflexSurrogate


def _pytorch_reference_probs_and_grads(
    model: ReflexSurrogate,
    x_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute reference edge probabilities and d(sum(edge_probs))/d(x) via PyTorch autograd."""
    model.eval()
    x_t = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    logits = model(x_t)
    edge_probs = torch.sigmoid(logits)
    (grads,) = torch.autograd.grad(edge_probs.sum(), x_t, create_graph=False)
    return edge_probs.detach().numpy(), grads.detach().numpy()


def test_onnx_export_checker_shapes_and_autograd_gradient_parity(tmp_path: Path) -> None:
    torch.manual_seed(42)
    num_active = 24
    model = ReflexSurrogate(num_active_edges=num_active)
    onnx_path = tmp_path / "reflex.onnx"

    summary = export_surrogate_to_onnx(model, onnx_path)
    assert summary.onnx_path == onnx_path
    assert summary.size_mb < DEFAULT_MAX_ONNX_MB
    assert onnx_path.is_file()

    # 1. ONNX checker validation and exact I/O names.
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    assert [inp.name for inp in onnx_model.graph.input] == ["input_bytes"]
    assert [out.name for out in onnx_model.graph.output] == ["edge_probs", "input_grads"]

    # 2. ONNX Runtime CPU execution on dynamic batch sizes (2 and 5).
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(1337)

    for batch_size in (2, 5):
        x_np = rng.random((batch_size, 1024), dtype=np.float32)
        ort_probs, ort_grads = session.run(
            ["edge_probs", "input_grads"],
            {"input_bytes": x_np},
        )

        assert ort_probs.shape == (batch_size, num_active)
        assert ort_grads.shape == (batch_size, 1024)
        assert ort_probs.dtype == np.float32
        assert ort_grads.dtype == np.float32
        assert np.all((ort_probs >= 0.0) & (ort_probs <= 1.0))

        # 3. Numerical parity against PyTorch autograd within atol=1e-4.
        ref_probs, ref_grads = _pytorch_reference_probs_and_grads(model, x_np)
        np.testing.assert_allclose(ort_probs, ref_probs, atol=1e-5, rtol=1e-4)
        np.testing.assert_allclose(ort_grads, ref_grads, atol=1e-4, rtol=1e-4)


def test_export_cli_with_checkpoint_and_edge_map_validation(tmp_path: Path) -> None:
    torch.manual_seed(7)
    num_active = 16
    model = ReflexSurrogate(num_active_edges=num_active)

    weights_path = tmp_path / "reflex_weights.pt"
    torch.save(
        {
            "input_len": 1024,
            "num_active_edges": num_active,
            "best_epoch": 1,
            "state_dict": model.state_dict(),
        },
        weights_path,
    )

    edge_map_path = tmp_path / "edge_map.json"
    edge_map_path.write_text(
        json.dumps(
            {
                "input_len": 1024,
                "active_edges": list(range(1, num_active + 1)),
                "num_active": num_active,
            }
        ),
        encoding="utf-8",
    )

    out_path = tmp_path / "reflex.onnx"
    rc = main(
        [
            "--weights",
            str(weights_path),
            "--edge-map",
            str(edge_map_path),
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    assert out_path.is_file()
    onnx.checker.check_model(str(out_path))

    # Mismatched edge_map.json must fail loudly.
    bad_edge_map = tmp_path / "bad_edge_map.json"
    bad_edge_map.write_text(
        json.dumps({"input_len": 1024, "active_edges": [1, 2], "num_active": 2}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="does not match"):
        main(
            [
                "--weights",
                str(weights_path),
                "--edge-map",
                str(bad_edge_map),
                "--out",
                str(tmp_path / "should_fail.onnx"),
            ]
        )
