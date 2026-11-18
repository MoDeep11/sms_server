from __future__ import annotations

from dataclasses import dataclass

import numpy as np


SCHEMA_VERSION = "canonical74-common2d-v1"
FEATURE_VERSION = "common2d74-v1"
N_LANDMARKS = 74

LEFT_HAND_SLICE = slice(0, 21)
RIGHT_HAND_SLICE = slice(21, 42)
FACE_SLICE = slice(42, 62)
BODY_SLICE = slice(62, 74)

BODY_NAMES = (
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "nose",
    "left_eye",
    "right_eye",
    "neck_or_shoulder_midpoint",
)


@dataclass(frozen=True)
class CanonicalSequence:
    """Extractor-neutral 74-landmark image-plane sequence."""

    xy: np.ndarray  # float32 [T, 74, 2]
    confidence: np.ndarray  # float32 [T, 74]
    landmark_mask: np.ndarray  # float32 [T, 74]
    frame_index: np.ndarray  # int64 [T]
    timestamp_sec: np.ndarray  # float32 [T]
    source: str
    schema_version: str = SCHEMA_VERSION

    def validate(self) -> None:
        frames = len(self.xy)
        if self.xy.shape != (frames, N_LANDMARKS, 2):
            raise ValueError(f"expected xy [T,74,2], got {self.xy.shape}")
        if self.confidence.shape != (frames, N_LANDMARKS):
            raise ValueError(f"invalid confidence shape {self.confidence.shape}")
        if self.landmark_mask.shape != (frames, N_LANDMARKS):
            raise ValueError(f"invalid mask shape {self.landmark_mask.shape}")
        if self.frame_index.shape != (frames,) or self.timestamp_sec.shape != (frames,):
            raise ValueError("frame_index and timestamp_sec must be [T]")
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version={self.schema_version}")
        if not all(np.isfinite(x).all() for x in (self.xy, self.confidence, self.landmark_mask)):
            raise ValueError("canonical sequence contains NaN or Inf")
