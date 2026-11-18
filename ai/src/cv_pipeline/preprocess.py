from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .canonical_schema import FEATURE_VERSION, N_LANDMARKS


N_COORDS = 2
MAX_INTERPOLATION_GAP = 3

# Legacy MediaPipe selection retained for canonical_json/video compatibility.
# The AI Hub training path uses aihub_openpose_adapter and never these indices.
LEFT_HAND = tuple(range(21))
RIGHT_HAND = tuple(range(21))
EYEBROWS = (70, 63, 105, 66, 296, 334, 293, 300)
LIPS = (61, 146, 91, 181, 17, 405, 321, 375, 291, 308, 324, 78)
MEDIAPIPE_BODY = (11, 12, 13, 14, 15, 16, 23, 24, 0, 2, 5)
MEDIAPIPE_MAPPING_VERSION = 'mediapipe-canonical74-v2'
# Match OpenPose left-brow outer->inner, right-brow inner->outer and
# outer-lip upper-left->upper-right->lower-left ordering. Legacy selection
# above remains available for reproducibility of older demo clients.
SEMANTIC_EYEBROWS = (300, 293, 334, 296, 66, 105, 63, 70)
SEMANTIC_LIPS = (61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91)


@dataclass(frozen=True)
class ProcessedSequence:
    features: np.ndarray  # [T, F]
    frame_mask: np.ndarray  # [T]
    landmark_mask: np.ndarray  # [T, 74]
    original_frame_count: int
    valid_frame_count: int


def assemble_74(
    left_hand: np.ndarray | None,
    right_hand: np.ndarray | None,
    face: np.ndarray | None,
    pose: np.ndarray | None,
    *, mapping_version: str = 'legacy-v1', pose_visibility: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Map one MediaPipe-style frame to canonical semantic order."""
    output = np.zeros((N_LANDMARKS, 2), dtype=np.float32)
    valid = np.zeros(N_LANDMARKS, dtype=np.float32)

    def copy_group(values: np.ndarray | None, indices: tuple[int, ...], offset: int) -> None:
        if values is None:
            return
        array = np.asarray(values, dtype=np.float32)
        if array.ndim != 2 or array.shape[1] < 2:
            raise ValueError(f"landmarks must be [N,2+] but got {array.shape}")
        for destination, source in enumerate(indices, start=offset):
            if source < len(array) and np.isfinite(array[source, :2]).all():
                output[destination] = array[source, :2]
                valid[destination] = 1.0

    copy_group(left_hand, LEFT_HAND, 0)
    copy_group(right_hand, RIGHT_HAND, 21)
    if mapping_version not in ('legacy-v1', MEDIAPIPE_MAPPING_VERSION):
        raise ValueError('Unknown MediaPipe mapping version')
    facial = SEMANTIC_EYEBROWS + SEMANTIC_LIPS if mapping_version == MEDIAPIPE_MAPPING_VERSION else EYEBROWS + LIPS
    copy_group(face, facial, 42)
    copy_group(pose, MEDIAPIPE_BODY, 62)
    if pose_visibility is not None:
        visibility = np.asarray(pose_visibility)
        for index, source in enumerate(MEDIAPIPE_BODY,62):
            if source >= len(visibility) or not np.isfinite(visibility[source]) or visibility[source] < .5:
                valid[index] = 0
                output[index] = 0
    if valid[62] and valid[63]:
        output[73] = (output[62] + output[63]) / 2.0
        valid[73] = 1.0
    return output, valid


def _interpolate_short_gaps(sequence: np.ndarray, valid: np.ndarray, max_gap: int) -> np.ndarray:
    """Interpolate short internal gaps while preserving the original mask."""
    output = sequence.copy()
    for landmark in range(valid.shape[1]):
        indices = np.flatnonzero(valid[:, landmark] > 0)
        for left, right in zip(indices[:-1], indices[1:]):
            gap = right - left - 1
            if 0 < gap <= max_gap:
                weights = np.arange(1, gap + 1, dtype=np.float32) / np.float32(gap + 1)
                output[left + 1 : right, landmark] = (
                    (1.0 - weights[:, None]) * output[left, landmark]
                    + weights[:, None] * output[right, landmark]
                )
    return output


def _normalize(sequence: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Shoulder-center and scale xy, without inventing long missing tracks."""
    output = sequence.copy()
    last_center: np.ndarray | None = None
    last_scale: float | None = None
    for index in range(len(output)):
        if valid[index, 62] and valid[index, 63]:
            left_shoulder, right_shoulder = output[index, 62], output[index, 63]
            last_center = (left_shoulder + right_shoulder) / 2.0
            last_scale = max(float(np.linalg.norm(left_shoulder - right_shoulder)), 1e-4)
        if last_center is not None and last_scale is not None:
            output[index] = (output[index] - last_center) / last_scale
        output[index, valid[index] == 0] = 0.0
    return output


def _fit_length(values: np.ndarray, target_frames: int) -> np.ndarray:
    if target_frames < 1:
        raise ValueError("target_frames must be positive")
    if len(values) == 0:
        return np.zeros((target_frames, *values.shape[1:]), dtype=values.dtype)
    if len(values) <= target_frames:
        output = np.zeros((target_frames, *values.shape[1:]), dtype=values.dtype)
        output[: len(values)] = values
        return output
    positions = np.linspace(0, len(values) - 1, target_frames)
    if values.dtype == np.bool_ or np.array_equal(values, values.astype(bool)):
        return values[np.rint(positions).astype(int)]
    lower = np.floor(positions).astype(int)
    upper = np.ceil(positions).astype(int)
    weight = (positions - lower).reshape((-1,) + (1,) * (values.ndim - 1))
    return ((1 - weight) * values[lower] + weight * values[upper]).astype(values.dtype)


def _hand_local_features(xy: np.ndarray, mask: np.ndarray) -> np.ndarray:
    groups = []
    for offset in (0, 21):
        hand = xy[:, offset : offset + 21].copy()
        hand_mask = mask[:, offset : offset + 21]
        wrist = hand[:, 0:1]
        palm_scale = np.linalg.norm(hand[:, 9] - hand[:, 0], axis=1)
        palm_scale = np.maximum(palm_scale, 1e-4)
        hand = (hand - wrist) / palm_scale[:, None, None]
        valid_scale = (hand_mask[:, 0] > 0) & (hand_mask[:, 9] > 0)
        hand[~valid_scale] = 0.0
        hand[hand_mask == 0] = 0.0
        groups.append(hand.reshape(len(xy), -1))
    return np.concatenate(groups, axis=1).astype(np.float32)


def _safe_distance(xy: np.ndarray, mask: np.ndarray, first: int, second: int) -> np.ndarray:
    distance = np.linalg.norm(xy[:, first] - xy[:, second], axis=1)
    distance[(mask[:, first] == 0) | (mask[:, second] == 0)] = 0.0
    return distance


def _engineered_features(xy: np.ndarray, mask: np.ndarray) -> np.ndarray:
    nose = 70
    mouth_left, mouth_right = 50, 56
    values = [
        _safe_distance(xy, mask, 0, nose),
        _safe_distance(xy, mask, 21, nose),
        _safe_distance(xy, mask, 0, 21),
        _safe_distance(xy, mask, 0, mouth_left),
        _safe_distance(xy, mask, 21, mouth_right),
        _safe_distance(xy, mask, 4, 8),
        _safe_distance(xy, mask, 8, 12),
        _safe_distance(xy, mask, 25, 29),
        _safe_distance(xy, mask, 29, 33),
    ]
    shoulder = xy[:, 63] - xy[:, 62]
    shoulder_norm = np.maximum(np.linalg.norm(shoulder, axis=1), 1e-4)
    shoulder_valid = (mask[:, 62] > 0) & (mask[:, 63] > 0)
    angle_sin = shoulder[:, 1] / shoulder_norm
    angle_cos = shoulder[:, 0] / shoulder_norm
    angle_sin[~shoulder_valid] = 0.0
    angle_cos[~shoulder_valid] = 0.0
    return np.stack([*values, angle_sin, angle_cos], axis=1).astype(np.float32)


def preprocess_sequence(
    coordinates: np.ndarray,
    landmark_mask: np.ndarray,
    target_frames: int = 45,
) -> ProcessedSequence:
    """Create common2d global/local/velocity/mask/geometry features."""
    values = np.asarray(coordinates, dtype=np.float32)
    mask = np.asarray(landmark_mask, dtype=np.float32)
    if values.ndim != 3 or values.shape[1] != N_LANDMARKS or values.shape[2] < 2:
        raise ValueError(f"expected [T,74,2+], got {values.shape}")
    xy = values[:, :, :2].copy()
    if mask.shape != xy.shape[:2]:
        raise ValueError(f"expected mask {xy.shape[:2]}, got {mask.shape}")
    if not np.isfinite(xy).all() or not np.isfinite(mask).all():
        raise ValueError("input contains NaN or Inf")

    original_frame_count = len(xy)
    xy = _interpolate_short_gaps(xy, mask, MAX_INTERPOLATION_GAP)
    xy = _normalize(xy, mask)
    xy = _fit_length(xy, target_frames)
    mask = _fit_length(mask, target_frames).astype(np.float32)
    velocity = np.diff(xy, axis=0, prepend=xy[:1])
    hand_local = _hand_local_features(xy, mask)
    geometry = _engineered_features(xy, mask)
    features = np.concatenate(
        [
            xy.reshape(target_frames, -1),
            velocity.reshape(target_frames, -1),
            mask,
            hand_local,
            geometry,
        ],
        axis=1,
    ).astype(np.float32)
    frame_mask = (mask.sum(axis=1) > 0).astype(np.float32)
    return ProcessedSequence(
        features=features,
        frame_mask=frame_mask,
        landmark_mask=mask,
        original_frame_count=original_frame_count,
        valid_frame_count=int(frame_mask.sum()),
    )
