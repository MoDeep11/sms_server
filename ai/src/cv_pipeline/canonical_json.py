from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .preprocess import assemble_74


def load_canonical_json(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load an adapter-neutral JSON representation.

    Expected form: {"frames": [{"left_hand": [[x,y,z],...], "right_hand": ...,
    "face": ..., "pose": ...}, ...]}. Missing groups are allowed and preserved
    through landmark_mask. AI Hub releases have changed schemas, so conversion to
    this explicit intermediate format is intentionally kept outside model code.
    """
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    frames = document.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"{path}: expected a non-empty 'frames' list")
    xyz, masks = [], []
    for frame in frames:
        points, valid = assemble_74(
            frame.get("left_hand"), frame.get("right_hand"), frame.get("face"), frame.get("pose")
        )
        xyz.append(points)
        masks.append(valid)
    return np.stack(xyz), np.stack(masks)
