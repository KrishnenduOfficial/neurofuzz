"""Brain 1 (The Reflex) neural surrogate model for NeuroFuzz.

Architecture (docs/DECISIONS.md ADR-005 & PHASE-3-TASKS.md P3-T2):
- Input: float32 tensor of shape [B, 1024] normalized to [0.0, 1.0].
- 1D-CNN front-end:
    Conv1d(1, 32, kernel_size=8, stride=4, padding=2) -> ReLU   # [B, 32, 256]
    Conv1d(32, 64, kernel_size=4, stride=4, padding=0) -> ReLU  # [B, 64, 64]
    Flatten                                                     # [B, 4096]
- 2-layer MLP head:
    Linear(4096, 512) -> ReLU -> Linear(512, num_active_edges)  # raw logits
"""

from __future__ import annotations

import torch
from torch import nn

DEFAULT_INPUT_LEN = 1024


class ReflexSurrogate(nn.Module):
    """Lightweight 1D-CNN + 2-layer MLP coverage-edge surrogate model (~2M-4M params)."""

    def __init__(self, num_active_edges: int, input_len: int = DEFAULT_INPUT_LEN) -> None:
        super().__init__()
        if num_active_edges <= 0:
            raise ValueError(f"num_active_edges must be positive, got {num_active_edges}")
        if input_len != DEFAULT_INPUT_LEN:
            raise ValueError(
                f"ReflexSurrogate expects input_len={DEFAULT_INPUT_LEN}, got {input_len}"
            )

        self.input_len = int(input_len)
        self.num_active_edges = int(num_active_edges)

        self.conv1 = nn.Conv1d(
            in_channels=1,
            out_channels=32,
            kernel_size=8,
            stride=4,
            padding=2,
        )
        self.conv2 = nn.Conv1d(
            in_channels=32,
            out_channels=64,
            kernel_size=4,
            stride=4,
            padding=0,
        )
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(64 * 64, 512)
        self.fc2 = nn.Linear(512, self.num_active_edges)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw per-edge logits for a batch of normalized byte vectors [B, 1024]."""
        if x.ndim != 2 or x.shape[1] != self.input_len:
            raise ValueError(
                f"Expected input shape [B, {self.input_len}], got {tuple(x.shape)}"
            )
        h = x.unsqueeze(1)
        h = self.relu(self.conv1(h))
        h = self.relu(self.conv2(h))
        h = h.flatten(start_dim=1)
        h = self.relu(self.fc1(h))
        return self.fc2(h)

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(param.numel() for param in self.parameters() if param.requires_grad)
