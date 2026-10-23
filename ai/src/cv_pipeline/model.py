from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import torch
from torch import nn


MODEL_NAMES = ("bilstm", "tcn", "transformer", "stgcn")


class MaskedAttentionPooling(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(width, max(width // 2, 1)), nn.Tanh(), nn.Linear(max(width // 2, 1), 1)
        )

    def forward(self, encoded: torch.Tensor, frame_mask: torch.Tensor | None) -> torch.Tensor:
        scores = self.attention(encoded).squeeze(-1)
        if frame_mask is not None:
            scores = scores.masked_fill(~frame_mask.bool(), -1e4)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return (encoded * weights).sum(dim=1)


class GlossLSTM(nn.Module):
    model_name = "bilstm"

    def __init__(
        self,
        input_size: int,
        num_classes: int,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
        sentence_cpu_backend: str = "packed",
    ) -> None:
        super().__init__()
        self.output_size = hidden_size * (2 if bidirectional else 1)
        self.sentence_cpu_backend = sentence_cpu_backend
        self.input_norm = nn.LayerNorm(input_size)
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=bidirectional,
        )
        # Preserve historical state-dict keys for the existing BiLSTM checkpoint.
        self.attention = nn.Sequential(
            nn.Linear(self.output_size, max(self.output_size // 2, 1)),
            nn.Tanh(),
            nn.Linear(max(self.output_size // 2, 1), 1),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.output_size, num_classes))

    def encode(self, x: torch.Tensor, frame_mask: torch.Tensor | None = None) -> torch.Tensor:
        encoded, _ = self.lstm(self.input_norm(x))
        return encoded

    def encode_sequence(self, x: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
        """Sentence path; preserve the historical isolated-classifier path above."""
        from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

        mask = frame_mask.bool()
        if mask.shape != x.shape[:2]:
            raise ValueError("sentence time mask shape differs from features")
        lengths = mask.sum(1)
        expected = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
        if mask.shape != x.shape[:2] or (lengths < 1).any() or not torch.equal(mask, expected):
            raise ValueError("sentence masks must contain a nonempty prefix followed by padding")
        if self.sentence_cpu_backend == "dense-directions-v1" and x.device.type == "cpu":
            # CPU packed LSTM bypasses oneDNN. Run each direction over its own
            # valid prefix instead: forward padding follows the valid frames;
            # reverse padding also follows the reversed valid frames. No padded
            # step can influence any valid hidden state in either direction.
            encoded = self.input_norm(x)
            positions = torch.arange(x.shape[1], device=x.device)[None, :].expand(x.shape[0], -1)
            reverse_order = torch.where(mask, lengths[:, None] - 1 - positions, positions)
            for layer in range(self.lstm.num_layers):
                directions = []
                for backward in (False, True) if self.lstm.bidirectional else (False,):
                    values = encoded.gather(1, reverse_order[..., None].expand_as(encoded)) if backward else encoded
                    suffix = f"_l{layer}" + ("_reverse" if backward else "")
                    weights = [getattr(self.lstm, name + suffix) for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")]
                    state = values.new_zeros(1, values.shape[0], self.lstm.hidden_size)
                    # Same ATen entry point used by torch.nn.LSTM.forward.
                    result, _, _ = torch._VF.lstm(values.contiguous(), (state, state.clone()), weights,
                                                   True, 1, 0.0, self.training, False, True)
                    if backward:
                        result = result.gather(1, reverse_order[..., None].expand_as(result))
                    directions.append(result)
                encoded = torch.cat(directions, -1) * mask[..., None]
                if layer + 1 < self.lstm.num_layers:
                    encoded = torch.nn.functional.dropout(encoded, self.lstm.dropout, self.training)
            return encoded
        packed = pack_padded_sequence(self.input_norm(x), lengths.cpu(), batch_first=True, enforce_sorted=False)
        encoded, _ = self.lstm(packed)
        return pad_packed_sequence(encoded, batch_first=True, total_length=x.shape[1])[0]

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor | None = None) -> torch.Tensor:
        encoded = self.encode(x, frame_mask)
        scores = self.attention(encoded).squeeze(-1)
        if frame_mask is not None:
            scores = scores.masked_fill(~frame_mask.bool(), -1e4)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return self.head((encoded * weights).sum(dim=1))

    def encoder_parameters(self) -> Iterable[nn.Parameter]:
        return list(self.input_norm.parameters()) + list(self.lstm.parameters())


class TemporalConvBlock(nn.Module):
    def __init__(self, width: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.layers = nn.Sequential(
            nn.Conv1d(width, width, kernel_size, padding=padding, dilation=dilation),
            nn.BatchNorm1d(width), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(width, width, kernel_size, padding=padding, dilation=dilation),
            nn.BatchNorm1d(width), nn.GELU(), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.layers(x)


class GlossTCN(nn.Module):
    model_name = "tcn"

    def __init__(
        self,
        input_size: int,
        num_classes: int,
        hidden_size: int = 256,
        num_layers: int = 4,
        dropout: float = 0.3,
        kernel_size: int = 3,
        **_: Any,
    ) -> None:
        super().__init__()
        self.output_size = hidden_size
        self.input_norm = nn.LayerNorm(input_size)
        self.input_projection = nn.Linear(input_size, hidden_size)
        self.temporal = nn.Sequential(*[
            TemporalConvBlock(hidden_size, kernel_size, 2**index, dropout)
            for index in range(num_layers)
        ])
        self.pool = MaskedAttentionPooling(hidden_size)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, num_classes))

    def encode(self, x: torch.Tensor, frame_mask: torch.Tensor | None = None) -> torch.Tensor:
        if frame_mask is not None:
            x = x * frame_mask.unsqueeze(-1).to(x.dtype)
        encoded = self.input_projection(self.input_norm(x)).transpose(1, 2)
        return self.temporal(encoded).transpose(1, 2)

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.pool(self.encode(x, frame_mask), frame_mask))

    def encoder_parameters(self) -> Iterable[nn.Parameter]:
        return list(self.input_norm.parameters()) + list(self.input_projection.parameters()) + list(self.temporal.parameters())


class SinusoidalPositionEncoding(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length, width = x.shape[1], x.shape[2]
        position = torch.arange(length, device=x.device, dtype=x.dtype).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, width, 2, device=x.device, dtype=x.dtype)
            * (-math.log(10000.0) / width)
        )
        encoding = torch.zeros(length, width, device=x.device, dtype=x.dtype)
        encoding[:, 0::2] = torch.sin(position * div)
        encoding[:, 1::2] = torch.cos(position * div[: encoding[:, 1::2].shape[1]])
        return x + encoding.unsqueeze(0)


class GlossTransformer(nn.Module):
    model_name = "transformer"

    def __init__(
        self,
        input_size: int,
        num_classes: int,
        hidden_size: int = 256,
        num_layers: int = 4,
        dropout: float = 0.3,
        num_heads: int = 4,
        **_: Any,
    ) -> None:
        super().__init__()
        if hidden_size % num_heads:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.output_size = hidden_size
        self.input_norm = nn.LayerNorm(input_size)
        self.input_projection = nn.Linear(input_size, hidden_size)
        self.position = SinusoidalPositionEncoding()
        layer = nn.TransformerEncoderLayer(
            hidden_size, num_heads, dim_feedforward=hidden_size * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.pool = MaskedAttentionPooling(hidden_size)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, num_classes))

    def encode(self, x: torch.Tensor, frame_mask: torch.Tensor | None = None) -> torch.Tensor:
        encoded = self.position(self.input_projection(self.input_norm(x)))
        padding_mask = ~frame_mask.bool() if frame_mask is not None else None
        return self.transformer(encoded, src_key_padding_mask=padding_mask)

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.pool(self.encode(x, frame_mask), frame_mask))

    def encoder_parameters(self) -> Iterable[nn.Parameter]:
        return list(self.input_norm.parameters()) + list(self.input_projection.parameters()) + list(self.transformer.parameters())


def _canonical_adjacency() -> torch.Tensor:
    adjacency = torch.eye(74, dtype=torch.float32)
    hand_edges = (
        (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20),
    )
    edges = list(hand_edges) + [(a + 21, b + 21) for a, b in hand_edges]
    edges += [(index, index + 1) for index in range(42, 61)]
    edges += [(62, 64), (64, 66), (63, 65), (65, 67), (62, 63), (62, 68), (63, 68)]
    edges += [(66, 0), (67, 21), (68, 70), (70, 73)]
    for first, second in edges:
        adjacency[first, second] = adjacency[second, first] = 1.0
    inverse = adjacency.sum(1).clamp_min(1.0).rsqrt()
    return inverse[:, None] * adjacency * inverse[None, :]


class SpatialGraphBlock(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.linear = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        neighbours = torch.einsum("ij,btjc->btic", adjacency, x)
        update = torch.nn.functional.gelu(self.linear(neighbours))
        return self.norm(x + self.dropout(update))


class GlossSTGCN(nn.Module):
    """Spatial graph + temporal convolution classifier for canonical74 features."""

    model_name = "stgcn"

    def __init__(
        self,
        input_size: int,
        num_classes: int,
        hidden_size: int = 256,
        num_layers: int = 3,
        dropout: float = 0.3,
        **_: Any,
    ) -> None:
        super().__init__()
        if input_size < 370:
            raise ValueError("ST-GCN requires canonical74 xy/velocity/mask features (at least 370 values)")
        self.output_size = hidden_size
        node_width = max(hidden_size // 4, 16)
        self.node_projection = nn.Linear(5, node_width)
        self.graph = nn.ModuleList([SpatialGraphBlock(node_width, dropout) for _ in range(num_layers)])
        self.global_projection = nn.Sequential(nn.LayerNorm(input_size), nn.Linear(input_size, hidden_size))
        self.frame_projection = nn.Linear(node_width + hidden_size, hidden_size)
        self.temporal = nn.Sequential(*[
            TemporalConvBlock(hidden_size, 3, 2**index, dropout) for index in range(num_layers)
        ])
        self.pool = MaskedAttentionPooling(hidden_size)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, num_classes))
        self.register_buffer("adjacency", _canonical_adjacency(), persistent=True)

    def encode(self, x: torch.Tensor, frame_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, frames, _ = x.shape
        xy = x[..., :148].reshape(batch, frames, 74, 2)
        velocity = x[..., 148:296].reshape(batch, frames, 74, 2)
        landmark_mask = x[..., 296:370].reshape(batch, frames, 74, 1)
        nodes = self.node_projection(torch.cat((xy, velocity, landmark_mask), dim=-1))
        for layer in self.graph:
            nodes = layer(nodes, self.adjacency)
        graph_frames = (nodes * landmark_mask).sum(dim=2) / landmark_mask.sum(dim=2).clamp_min(1.0)
        encoded = self.frame_projection(torch.cat((graph_frames, self.global_projection(x)), dim=-1))
        if frame_mask is not None:
            encoded = encoded * frame_mask.unsqueeze(-1).to(encoded.dtype)
        return self.temporal(encoded.transpose(1, 2)).transpose(1, 2)

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.pool(self.encode(x, frame_mask), frame_mask))

    def encoder_parameters(self) -> Iterable[nn.Parameter]:
        modules = (self.node_projection, self.graph, self.global_projection, self.frame_projection, self.temporal)
        return [parameter for module in modules for parameter in module.parameters()]


MODEL_CLASSES: dict[str, type[nn.Module]] = {
    "bilstm": GlossLSTM,
    "tcn": GlossTCN,
    "transformer": GlossTransformer,
    "stgcn": GlossSTGCN,
}


def build_model(model_name: str, **model_args: Any) -> nn.Module:
    try:
        model_class = MODEL_CLASSES[model_name]
    except KeyError as exception:
        raise ValueError(f"unsupported model {model_name!r}; choose from {MODEL_NAMES}") from exception
    return model_class(**model_args)


def load_model_from_checkpoint(checkpoint: dict[str, Any]) -> nn.Module:
    model = build_model(str(checkpoint.get("model_name") or "bilstm"), **checkpoint["model_args"])
    model.load_state_dict(checkpoint["model_state"])
    return model
