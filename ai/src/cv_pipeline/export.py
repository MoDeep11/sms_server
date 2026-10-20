from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import load_model_from_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = load_model_from_checkpoint(checkpoint)
    model.eval()
    target_frames = int(checkpoint["labels"]["target_frames"])
    dummy = torch.zeros(1, target_frames, checkpoint["model_args"]["input_size"])
    mask = torch.ones(1, target_frames, dtype=torch.bool)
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
