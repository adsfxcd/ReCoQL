"""Deterministic adaptive average pooling (same algebra as torch.nn.AdaptiveAvgPool1d)."""
import torch
from torch import nn


class DeterministicAdaptiveAvgPool1d(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        if not isinstance(output_size, int) or output_size < 1:
            raise ValueError("A positive integer output size is required.")
        self.output_size = output_size

    def forward(self, x):
        size = x.size(-1)
        return torch.cat([
            x[..., (i * size) // self.output_size:
              ((i + 1) * size + self.output_size - 1) // self.output_size].mean(-1, keepdim=True)
            for i in range(self.output_size)
        ], dim=-1)
