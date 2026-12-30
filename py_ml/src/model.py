"""Brain 1 (The Reflex) neural surrogate model for NeuroFuzz.

Architecture (docs/DECISIONS.md ADR-005 & PHASE-3-TASKS.md P3-T2):
- Input: float32 tensor of shape [B, 1024] normalized to [0.0, 1.0].
- 1D-CNN front-end (shift-invariant token + coarse positional extractor):
    Conv1d(1, 64, kernel_size=8, stride=2, padding=3) -> ReLU    # [B, 64, 512]
    Conv1d(64, 128, kernel_size=4, stride=2, padding=1) -> ReLU  # [B, 128, 256]
    Conv1d(128, 256, kernel_size=4, stride=4, padding=0) -> ReLU # [B, 256, 64]
    Concat(CoarseAvgPool(16) [4096], GlobalAvgPool [256], GlobalMaxPool [256]) -> [B, 4608]
- 2-layer MLP head:
    Linear(4608, 416) -> ReLU -> [Dropout (train-only)] -> Linear(416, num_active_edges)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

DEFAULT_INPUT_LEN = 1024


class ReflexSurrogate(nn.Module):
    """Lightweight 1D-CNN + 2-layer MLP coverage-edge surrogate model (~2M-4M params)."""

    def __init__(
        self,
        num_active_edges: int,
        input_len: int = DEFAULT_INPUT_LEN,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if num_active_edges <= 0:
            raise ValueError(f"num_active_edges must be positive, got {num_active_edges}")
        if input_len != DEFAULT_INPUT_LEN:
            raise ValueError(
                f"ReflexSurrogate expects input_len={DEFAULT_INPUT_LEN}, got {input_len}"
            )
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")

        self.input_len = int(input_len)
        self.num_active_edges = int(num_active_edges)
        self.dropout = float(dropout)

        self.conv1 = nn.Conv1d(
            in_channels=1,
            out_channels=64,
            kernel_size=8,
            stride=2,
            padding=3,
        )
        self.conv2 = nn.Conv1d(
            in_channels=64,
            out_channels=128,
            kernel_size=4,
            stride=2,
            padding=1,
        )
        self.conv3 = nn.Conv1d(
            in_channels=128,
            out_channels=256,
            kernel_size=4,
            stride=4,
            padding=0,
        )
        self.relu = nn.ReLU()
        # 256*16 coarse spatial + 256 global mean + 256 global max = 4608
        self.fc1 = nn.Linear(256 * 16 + 256 + 256, 416)
        self.fc2 = nn.Linear(416, self.num_active_edges)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw per-edge logits for a batch of normalized byte vectors [B, 1024]."""
        if x.ndim != 2 or x.shape[1] != self.input_len:
            raise ValueError(
                f"Expected input shape [B, {self.input_len}], got {tuple(x.shape)}"
            )
        h = x.unsqueeze(1)
        h = self.relu(self.conv1(h))
        h = self.relu(self.conv2(h))
        h = self.relu(self.conv3(h))
        coarse = h.reshape(-1, 256, 16, 4).mean(dim=3).flatten(start_dim=1)
        g_mean = h.mean(dim=2)
        g_max = torch.amax(h, dim=2)
        feat = torch.cat([coarse, g_mean, g_max], dim=1)
        if self.dropout > 0.0 and self.training:
            feat = F.dropout(feat, p=self.dropout, training=True)
        feat = self.relu(self.fc1(feat))
        if self.dropout > 0.0 and self.training:
            feat = F.dropout(feat, p=self.dropout, training=True)
        return self.fc2(feat)

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(param.numel() for param in self.parameters() if param.requires_grad)
