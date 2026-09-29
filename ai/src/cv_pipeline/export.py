from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import GlossLSTM


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = GlossLSTM(**checkpoint["model_args"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    dummy = torch.zeros(1, 15, checkpoint["model_args"]["input_size"])
    mask = torch.ones(1, 15, dtype=torch.bool)
    torch.onnx.export(
        model,
        (dummy, mask),
        args.output,
        input_names=["features", "frame_mask"],
        output_names=["logits"],
        dynamic_axes={"features": {0: "batch"}, "frame_mask": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )


if __name__ == "__main__":
    main()
