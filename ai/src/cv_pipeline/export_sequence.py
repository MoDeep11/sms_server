"""Export a trained BiLSTM-CTC to TorchScript with dynamic batch/time lengths.

Export is an explicit later action. It does not run during training or import.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .sequence import file_sha256
from .sentence_runtime import load_sentence_checkpoint, write_json


class PackedBiLSTMExport(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.input_norm = copy.deepcopy(model.backbone.input_norm)
        self.lstm = copy.deepcopy(model.backbone.lstm)
        self.ctc_head = copy.deepcopy(model.ctc_head)

    def forward(self, features: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if features.dim() != 3 or features.size(2) != 465:
            raise ValueError("expected features [B,T,465]")
        if lengths.dim() != 1 or lengths.size(0) != features.size(0):
            raise ValueError("expected lengths [B]")
        if lengths.dtype != torch.int64:
            raise ValueError("lengths must be int64")
        if bool(torch.any(lengths < 1)) or bool(torch.any(lengths > features.size(1))):
            raise ValueError("invalid input lengths")
        packed = pack_padded_sequence(self.input_norm(features), lengths.cpu().long(), batch_first=True, enforce_sorted=False)
        encoded, _ = self.lstm(packed)
        padded, _ = pad_packed_sequence(encoded, batch_first=True, total_length=features.size(1))
        return self.ctc_head(padded)


class SentenceTCNExport(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.encoder = copy.deepcopy(model.backbone)
        self.ctc_head = copy.deepcopy(model.ctc_head)

    def forward(self, features: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if lengths.dim() != 1 or lengths.dtype != torch.int64 or lengths.size(0) != features.size(0):
            raise ValueError("expected int64 lengths [B]")
        if bool(torch.any(lengths < 1)) or bool(torch.any(lengths > features.size(1))):
            raise ValueError("invalid input lengths")
        mask = torch.arange(features.size(1), device=features.device)[None, :] < lengths.to(features.device)[:, None]
        return self.ctc_head(self.encoder(features, mask))


def inference_wrapper(model: nn.Module) -> nn.Module:
    if model.model_name in ("tcn", "stgcn"):
        return SentenceTCNExport(model)
    if model.model_name == "bilstm":
        return PackedBiLSTMExport(model)
    raise ValueError("unsupported sentence inference architecture")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="TorchScript .pt; metadata stored beside it")
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        raise FileExistsError("export output already exists")
    model, checkpoint = load_sentence_checkpoint(args.checkpoint, torch.device("cpu"))
    exported = torch.jit.script(inference_wrapper(model).eval())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    exported.save(str(args.output))
    write_json(args.output.with_suffix(".json"), {
        "checkpoint_sha256": file_sha256(args.checkpoint), "export_sha256": file_sha256(args.output),
        "inputs": {"features": "float32 [B,T,465]", "lengths": "int64 [B], nonempty prefix lengths"},
        "output": "frame logits [B,T,num_glosses+1]; decode only lengths[b] frames",
        "blank_id": 0, "gloss_to_id": checkpoint["gloss_to_id"], "task": checkpoint["task"],
        "pipeline_version": checkpoint["pipeline_version"], "provenance": checkpoint["provenance"],
    })


if __name__ == "__main__":
    main()
