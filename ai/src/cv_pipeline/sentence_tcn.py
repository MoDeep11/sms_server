"""Length-preserving, padding-safe sentence TCN; isolated GlossTCN is unchanged."""
from __future__ import annotations

from typing import Optional, List
import torch
from torch import nn
from torch.nn import functional as F

MODEL_CONTRACT_VERSION = "sentence-tcn-ctc-v1"


class SentenceTemporalBlock(nn.Module):
    def __init__(self, width: int, kernel_size: int, dilation: int,
                 dropout: float, causal: bool) -> None:
        super().__init__()
        span = dilation * (kernel_size - 1)
        self.left = span if causal else span // 2
        self.right = 0 if causal else span // 2
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.conv1 = nn.Conv1d(width, width, kernel_size, dilation=dilation)
        self.conv2 = nn.Conv1d(width, width, kernel_size, dilation=dilation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        z = self.norm1(x) * mask
        z = self.conv1(F.pad(z.transpose(1, 2), (self.left, self.right))).transpose(1, 2)
        z = self.dropout(F.gelu(z)) * mask
        z = self.norm2(z) * mask
        z = self.conv2(F.pad(z.transpose(1, 2), (self.left, self.right))).transpose(1, 2)
        return (x + self.dropout(F.gelu(z)) * mask) * mask


class SentenceTCNEncoder(nn.Module):
    def __init__(self, input_size: int = 465, hidden_size: int = 256,
                 num_layers: int = 6, dropout: float = 0.3,
                 kernel_size: int = 3, dilations: Optional[List[int]] = None,
                 mode: str = "noncausal", norm: str = "layernorm",
                 model_contract_version: str = MODEL_CONTRACT_VERSION) -> None:
        super().__init__()
        if min(input_size, hidden_size, num_layers, kernel_size) < 1 or kernel_size % 2 == 0:
            raise ValueError("positive dimensions and an odd kernel are required")
        if not 0 <= dropout < 1 or mode not in ("causal", "noncausal") or norm != "layernorm":
            raise ValueError("invalid TCN dropout, mode or normalization")
        if model_contract_version != MODEL_CONTRACT_VERSION:
            raise ValueError("unsupported sentence TCN model contract")
        rates = dilations if dilations is not None else [2 ** i for i in range(num_layers)]
        if len(rates) != num_layers or any(not isinstance(d, int) or isinstance(d, bool) or d < 1 for d in rates):
            raise ValueError("dilations must contain one positive integer per block")
        self.input_size = input_size
        self.output_size = hidden_size
        self.receptive_field = 1 + 2 * (kernel_size - 1) * sum(rates)
        self.input_norm = nn.LayerNorm(input_size)
        self.input_projection = nn.Linear(input_size, hidden_size)
        self.temporal = nn.ModuleList([
            SentenceTemporalBlock(hidden_size, kernel_size, d, dropout, mode == "causal")
            for d in rates
        ])

    def encode_sequence(self, x: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3 or x.size(2) != self.input_size or x.size(1) < 1:
            raise ValueError("expected nonempty sentence features [B,T,input_size]")
        if frame_mask.dim() != 2 or frame_mask.size(0) != x.size(0) or frame_mask.size(1) != x.size(1):
            raise ValueError("sentence mask dimensions differ")
        if frame_mask.dtype != torch.bool or x.size(0) < 1 or not bool(torch.isfinite(x).all()):
            raise ValueError("expected finite features and a boolean time mask")
        lengths = frame_mask.sum(1)
        expected = torch.arange(x.size(1), device=x.device)[None, :] < lengths[:, None]
        if bool(torch.any(lengths < 1)) or not torch.equal(expected, frame_mask):
            raise ValueError("sentence mask must be a nonempty prefix followed by padding")
        mask = frame_mask.unsqueeze(-1).to(x.dtype)
        x = torch.where(frame_mask.unsqueeze(-1), x, torch.zeros_like(x))
        encoded = self.input_projection(self.input_norm(x)) * mask
        for block in self.temporal:
            encoded = block(encoded, mask)
        return encoded

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
        return self.encode_sequence(x, frame_mask)

    def encoder_parameters(self):
        return self.parameters()
