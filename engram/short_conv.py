"""
Short Convolution for Engram

Implements depthwise separable causal convolution with dilation.
"""

import torch
import torch.nn as nn


class ShortConv(nn.Module):
    """Depthwise separable causal convolution with zero init for identity mapping."""

    def __init__(self, hidden_size: int, kernel_size: int = 4, dilation: int = 3, zero_init: bool = True):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) * dilation,
            dilation=dilation,
            groups=hidden_size,
            bias=False
        )
        if zero_init:
            nn.init.zeros_(self.conv.weight)
        self.norm = nn.RMSNorm(hidden_size, eps=1e-8)
        self.activation = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_t = x.transpose(1, 2)
        y = self.conv(x_t)[..., :x.shape[1]]
        y = y.transpose(1, 2)
        y = self.activation(self.norm(y))
        return y + x
