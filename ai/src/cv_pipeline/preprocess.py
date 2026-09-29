from __future__ import annotations

from dataclasses import dataclass

import numpy as np


FEATURE_VERSION = "mp74-v1"
N_LANDMARKS = 74
N_COORDS = 3

# MediaPipe landmark indices. Output order is part of FEATURE_VERSION.
LEFT_HAND = tuple(range(21))
RIGHT_HAND = tuple(range(21))
EYEBROWS = (70, 63, 105, 66, 296, 334, 293, 300)
LIPS = (61, 146, 91, 181, 17, 405, 321, 375, 291, 308, 324, 78)
UPPER_POSE = tuple(range(11, 23))  # shoulders through thumb tips


@dataclass(frozen=True)
class ProcessedSequence:
    features: np.ndarray  # [T, F]
    frame_mask: np.ndarray  # [T]
    landmark_mask: np.ndarray  # [T, 74]


def assemble_74(
    left_hand: np.ndarray | None,
    right_hand: np.ndarray | None,
    face: np.ndarray | None,
    pose: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Map one frame of MediaPipe-style arrays to the canonical 74x3 layout."""
    groups: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for values, indices in (
        (left_hand, LEFT_HAND),
        (right_hand, RIGHT_HAND),
        (face, EYEBROWS + LIPS),
        (pose, UPPER_POSE),
    ):
        count = len(indices)
        out = np.zeros((count, N_COORDS), dtype=np.float32)
        valid = np.zeros(count, dtype=np.float32)
        if values is not None:
            arr = np.asarray(values, dtype=np.float32)
            if arr.ndim != 2 or arr.shape[1] < 2:
                raise ValueError(f"landmarks must be [N,2+] but got {arr.shape}")
            for dst, src in enumerate(indices):
                if src < len(arr) and np.isfinite(arr[src, : min(3, arr.shape[1])]).all():
                    out[dst, : min(3, arr.shape[1])] = arr[src, :3]
                    valid[dst] = 1.0
        groups.append(out)
        masks.append(valid)
    return np.concatenate(groups), np.concatenate(masks)


def _impute(sequence: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Forward-fill missing points; leading misses remain zero."""
    out = sequence.copy()
    for t in range(1, len(out)):
        missing = valid[t] == 0
        out[t, missing] = out[t - 1, missing]
    return out


def _normalize(sequence: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Center on shoulders and scale by shoulder width, frame by frame."""
    out = sequence.copy()
    pose_offset = 42 + 20
    left_shoulder = pose_offset
    right_shoulder = pose_offset + 1
    last_center = np.zeros(3, dtype=np.float32)
    last_scale = np.float32(1.0)
    for t in range(len(out)):
        if valid[t, left_shoulder] and valid[t, right_shoulder]:
            ls, rs = out[t, left_shoulder], out[t, right_shoulder]
            last_center = (ls + rs) / 2.0
            last_scale = max(float(np.linalg.norm(ls[:2] - rs[:2])), 1e-4)
        out[t] = (out[t] - last_center) / last_scale
        out[t, valid[t] == 0] = 0.0
    return out


def _fit_length(values: np.ndarray, target_frames: int) -> np.ndarray:
    if len(values) == 0:
        return np.zeros((target_frames, *values.shape[1:]), dtype=values.dtype)
    if len(values) <= target_frames:
        output = np.zeros((target_frames, *values.shape[1:]), dtype=values.dtype)
        output[: len(values)] = values
        return output
    if len(values) == target_frames:
        return values
    positions = np.linspace(0, len(values) - 1, target_frames)
    if values.dtype == np.bool_ or np.array_equal(values, values.astype(bool)):
        return values[np.rint(positions).astype(int)]
    lo = np.floor(positions).astype(int)
    hi = np.ceil(positions).astype(int)
    weight = (positions - lo).reshape((-1,) + (1,) * (values.ndim - 1))
    return ((1 - weight) * values[lo] + weight * values[hi]).astype(values.dtype)


def _engineered_features(xyz: np.ndarray) -> np.ndarray:
    """Small set of scale-normalized hand geometry features per frame."""
    pairs = ((4, 8), (4, 12), (8, 12), (8, 20), (25, 29), (25, 33), (29, 33), (29, 41))
    distances = [np.linalg.norm(xyz[:, a] - xyz[:, b], axis=1) for a, b in pairs]
    # Eyebrow height relative to two representative eye-adjacent lip/face anchors.
    brow_left = xyz[:, 42:46, 1].mean(axis=1)
    brow_right = xyz[:, 46:50, 1].mean(axis=1)
    mouth_width = np.linalg.norm(xyz[:, 50] - xyz[:, 58], axis=1)
    return np.stack([*distances, brow_left, brow_right, mouth_width], axis=1).astype(np.float32)


def preprocess_sequence(
    xyz: np.ndarray,
    landmark_mask: np.ndarray,
    target_frames: int = 15,
) -> ProcessedSequence:
    """Convert variable-length 74-point coordinates to an LSTM-ready tensor.

    Features are normalized coordinates, first-order velocity, landmark validity,
    and a compact hand/face geometry vector. The validity mask prevents a real
    coordinate of zero from being confused with an imputed/missing point.
    """
    xyz = np.asarray(xyz, dtype=np.float32)
    mask = np.asarray(landmark_mask, dtype=np.float32)
    if xyz.ndim != 3 or xyz.shape[1:] != (N_LANDMARKS, N_COORDS):
        raise ValueError(f"expected [T,74,3], got {xyz.shape}")
    if mask.shape != xyz.shape[:2]:
        raise ValueError(f"expected mask {xyz.shape[:2]}, got {mask.shape}")

    xyz = _impute(xyz, mask)
    xyz = _normalize(xyz, mask)
    xyz = _fit_length(xyz, target_frames)
    mask = _fit_length(mask, target_frames).astype(np.float32)
    velocity = np.diff(xyz, axis=0, prepend=xyz[:1])
    geometry = _engineered_features(xyz)
    features = np.concatenate(
        [xyz.reshape(target_frames, -1), velocity.reshape(target_frames, -1), mask, geometry],
        axis=1,
    ).astype(np.float32)
    frame_mask = (mask.sum(axis=1) > 0).astype(np.float32)
    return ProcessedSequence(features, frame_mask, mask)
