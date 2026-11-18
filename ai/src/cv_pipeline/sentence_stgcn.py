"""SMS canonical74 ST-GCN-CTC encoder; preserves joints and the full time axis.

The isolated-word graph/classifier remains in model.py unchanged. This is the
versioned SMS adaptation specified by ST-GCN!!!.md, not an AAAI reproduction.
"""
from __future__ import annotations

import hashlib
import json
from typing import List, Optional

import torch
from torch import nn
from torch.nn import functional as F

from .canonical_schema import BODY_NAMES

MODEL_CONTRACT_VERSION = "sms-stgcn-ctc-v1"
GRAPH_VERSION = "canonical74-sms-graph-v1"


def canonical_graph() -> dict:
    hand = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
            (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16),
            (0, 17), (17, 18), (18, 19), (19, 20)]
    body = [(73, 62), (73, 63), (62, 63), (62, 64), (64, 66), (66, 0),
            (63, 65), (65, 67), (67, 21), (62, 68), (63, 69), (68, 69),
            (73, 70), (70, 71), (70, 72)]
    face = [(42, 43), (43, 44), (44, 45), (46, 47), (47, 48), (48, 49)]
    face += [(i, i + 1) for i in range(50, 61)] + [(61, 50)]
    face += [(70, 45), (70, 46), (71, 45), (72, 46), (70, 50), (70, 56)]
    edges = sorted({tuple(sorted(edge)) for edge in hand + [(a+21, b+21) for a, b in hand] + body + face})
    return {"graph_version": GRAPH_VERSION, "schema_version": "canonical74-common2d-v1",
            "node_names": [f"left_hand_{i}" for i in range(21)]
                          + [f"right_hand_{i}" for i in range(21)]
                          + [f"left_brow_{i}" for i in range(4)]
                          + [f"right_brow_{i}" for i in range(4)]
                          + [f"outer_lip_{i}" for i in range(12)] + list(BODY_NAMES),
            "edges": [list(e) for e in edges], "undirected": True,
            "partition": "self+neighbor-v1",
            "normalization": "per-frame-observed-source-degree-v1",
            "motion_mask": "observed-current-and-previous-frame-first-zero-v1",
            "readout": "observed-mean-left-hand-right-hand-face-body-v1"}


def graph_digest(graph: dict) -> str:
    return hashlib.sha256(json.dumps(graph, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


class MaskedGraphConvolution(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        # No message bias: a node without any observed sources has zero update.
        self.self_projection = nn.Linear(width, width, bias=False)
        self.neighbor_projection = nn.Linear(width, width, bias=False)

    def forward(self, x: torch.Tensor, observed: torch.Tensor,
                neighbor: torch.Tensor) -> torch.Tensor:
        masked = x * observed
        degree = torch.matmul(neighbor, observed).clamp_min(1.0)
        message = torch.matmul(neighbor, masked) / degree
        return self.self_projection(masked) + self.neighbor_projection(message)


class SentenceSTBlock(nn.Module):
    def __init__(self, width: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.spatial = MaskedGraphConvolution(width)
        self.spatial_norm = nn.LayerNorm(width)
        self.temporal_norm = nn.LayerNorm(width)
        self.temporal = nn.Conv2d(width, width, (kernel_size, 1),
                                  padding=(dilation * (kernel_size - 1) // 2, 0),
                                  dilation=(dilation, 1))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, observed: torch.Tensor,
                time_mask: torch.Tensor, neighbor: torch.Tensor) -> torch.Tensor:
        x = x * time_mask
        spatial = self.spatial(x, observed, neighbor)
        spatial = self.dropout(F.gelu(self.spatial_norm(spatial))) * time_mask
        spatial = self.temporal_norm(spatial) * time_mask
        temporal = self.temporal(spatial.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return (x + self.dropout(F.gelu(temporal)) * time_mask) * time_mask


class SentenceSTGCNEncoder(nn.Module):
    def __init__(self, input_size: int = 465, node_width: int = 64,
                 num_layers: int = 4, dropout: float = 0.3, kernel_size: int = 9,
                 dilations: Optional[List[int]] = None, global_width: int = 128,
                 fusion_width: int = 256, graph_sha256: Optional[str] = None,
                 graph_mode: str = "physical",
                 model_contract_version: str = MODEL_CONTRACT_VERSION) -> None:
        super().__init__()
        if input_size != 465 or min(node_width, num_layers, kernel_size, global_width, fusion_width) < 1:
            raise ValueError("ST-GCN requires common2d465 and positive architecture dimensions")
        if kernel_size % 2 == 0 or not 0 <= dropout < 1:
            raise ValueError("an odd temporal kernel and dropout in [0,1) are required")
        if model_contract_version != MODEL_CONTRACT_VERSION or graph_mode not in ("physical", "self-only"):
            raise ValueError("unsupported ST-GCN architecture or graph mode")
        rates = dilations if dilations is not None else [2 ** i for i in range(num_layers)]
        if len(rates) != num_layers or any(not isinstance(d, int) or isinstance(d, bool) or d < 1 for d in rates):
            raise ValueError("one positive integer dilation per ST block is required")
        graph = canonical_graph()
        digest = graph_digest(graph)
        if graph_sha256 is not None and graph_sha256 != digest:
            raise ValueError("graph content hash differs from the versioned canonical74 graph")
        self.graph_sha256 = digest
        self.input_size = input_size
        self.output_size = fusion_width
        self.receptive_field = 1 + (kernel_size - 1) * sum(rates)
        adjacency = torch.zeros(74, 74)
        for a, b in graph["edges"]:
            adjacency[a, b] = adjacency[b, a] = 1.0
        if graph_mode == "self-only":
            adjacency = torch.eye(74)
        self.register_buffer("neighbor", adjacency, persistent=True)
        self.node_projection = nn.Linear(5, node_width)
        self.blocks = nn.ModuleList([SentenceSTBlock(node_width, kernel_size, d, dropout) for d in rates])
        self.global_norm = nn.LayerNorm(input_size)
        self.global_projection = nn.Linear(input_size, global_width)
        self.fusion = nn.Linear(node_width * 4 + global_width, fusion_width)
        self.dropout = nn.Dropout(dropout)

    def group_mean(self, x: torch.Tensor, observed: torch.Tensor, start: int, end: int) -> torch.Tensor:
        weights = observed[:, :, start:end]
        return (x[:, :, start:end] * weights).sum(2) / weights.sum(2).clamp_min(1.0)

    def encode_sequence(self, x: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3 or x.size(0) < 1 or x.size(1) < 1 or x.size(2) != self.input_size:
            raise ValueError("expected nonempty common2d features [B,T,465]")
        if frame_mask.dim() != 2 or frame_mask.size(0) != x.size(0) or frame_mask.size(1) != x.size(1):
            raise ValueError("time mask dimensions differ from features")
        if frame_mask.dtype != torch.bool or not bool(torch.isfinite(x).all()):
            raise ValueError("expected finite features and boolean time mask")
        lengths = frame_mask.sum(1)
        expected = torch.arange(x.size(1), device=x.device)[None, :] < lengths[:, None]
        if bool(torch.any(lengths < 1)) or not torch.equal(expected, frame_mask):
            raise ValueError("time mask must be a nonempty prefix followed by padding")
        x = torch.where(frame_mask.unsqueeze(-1), x, torch.zeros_like(x))
        mask = frame_mask[:, :, None, None].to(x.dtype)
        batch, frames = x.size(0), x.size(1)
        observed = x[:, :, 296:370].unsqueeze(-1)
        if bool(torch.any((observed != 0) & (observed != 1))):
            raise ValueError("landmark masks must be binary common2d observations")
        xy = x[:, :, :148].reshape(batch, frames, 74, 2) * observed
        previous = F.pad(observed[:, :-1], (0, 0, 0, 0, 1, 0))
        velocity = x[:, :, 148:296].reshape(batch, frames, 74, 2) * observed * previous
        nodes = F.gelu(self.node_projection(torch.cat((xy, velocity, observed), dim=-1))) * observed * mask
        for block in self.blocks:
            nodes = block(nodes, observed, mask, self.neighbor)
        graph_frames = torch.cat((self.group_mean(nodes, observed, 0, 21),
                                  self.group_mean(nodes, observed, 21, 42),
                                  self.group_mean(nodes, observed, 42, 62),
                                  self.group_mean(nodes, observed, 62, 74)), dim=-1)
        global_frames = self.global_projection(self.global_norm(x)) * frame_mask.unsqueeze(-1)
        return self.dropout(F.gelu(self.fusion(torch.cat((graph_frames, global_frames), dim=-1)))) * frame_mask.unsqueeze(-1)

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
        return self.encode_sequence(x, frame_mask)

    def encoder_parameters(self):
        return self.parameters()
