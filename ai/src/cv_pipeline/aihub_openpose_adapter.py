from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from .canonical_schema import CanonicalSequence, N_LANDMARKS


SOURCE = "aihub_openpose"
DEFAULT_FPS = 30.0
FRAME_INDEX_RE = re.compile(r"_(\d+)_keypoints\.json$")

# Canonical body order is defined in canonical_schema.BODY_NAMES.
BODY_25_INDICES = (5, 2, 6, 3, 7, 4, 12, 9, 0, 16, 15, 1)

# Anatomical left brow outer->inner, anatomical right brow inner->outer,
# followed by OpenPose's 12-point outer lip contour.
FACE_70_INDICES = (26, 25, 23, 22, 21, 20, 18, 17, *range(48, 60))


def _flat_points(values: Any, count: int, stride: int, field: str) -> np.ndarray:
    if values is None or values == []:
        return np.zeros((count, stride), dtype=np.float32)
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 1 or len(array) != count * stride:
        raise ValueError(f"{field}: expected flat {count}x{stride}, got {array.shape}")
    return array.reshape(count, stride)


def _person(document: dict[str, Any]) -> dict[str, Any] | None:
    people = document.get("people")
    if isinstance(people, dict):
        return people
    if isinstance(people, list):
        return people[0] if people and isinstance(people[0], dict) else None
    return None


def parse_frame_document(
    document: dict[str, Any], confidence_threshold: float = 0.05
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert one AI Hub/OpenPose frame to canonical xy/confidence/mask.

    The 2D confidence channel is never treated as z. Empty people records yield a
    fully masked frame so brief detector dropouts remain auditable.
    """
    person = _person(document)
    if person is None:
        return (
            np.zeros((N_LANDMARKS, 2), dtype=np.float32),
            np.zeros(N_LANDMARKS, dtype=np.float32),
            np.zeros(N_LANDMARKS, dtype=np.float32),
        )

    left = _flat_points(person.get("hand_left_keypoints_2d"), 21, 3, "hand_left_keypoints_2d")
    right = _flat_points(person.get("hand_right_keypoints_2d"), 21, 3, "hand_right_keypoints_2d")
    face = _flat_points(person.get("face_keypoints_2d"), 70, 3, "face_keypoints_2d")
    pose = _flat_points(person.get("pose_keypoints_2d"), 25, 3, "pose_keypoints_2d")

    selected = np.concatenate(
        [left, right, face[list(FACE_70_INDICES)], pose[list(BODY_25_INDICES)]], axis=0
    )
    xy = selected[:, :2].astype(np.float32, copy=True)
    confidence = selected[:, 2].astype(np.float32, copy=True)
    finite = np.isfinite(xy).all(axis=1) & np.isfinite(confidence)
    mask = (finite & (confidence >= confidence_threshold)).astype(np.float32)
    xy[mask == 0] = 0.0
    confidence[~finite] = 0.0
    return xy, confidence, mask


def frame_index(path: Path) -> int:
    match = FRAME_INDEX_RE.search(path.name)
    if not match:
        raise ValueError(f"cannot parse numeric frame index: {path}")
    return int(match.group(1))


def list_frame_files(keypoint_dir: str | Path) -> list[Path]:
    directory = Path(keypoint_dir)
    files = list(directory.glob("*_keypoints.json"))
    files.sort(key=frame_index)
    if not files:
        raise ValueError(f"no frame JSON files under {directory}")
    indices = [frame_index(path) for path in files]
    if len(indices) != len(set(indices)):
        raise ValueError(f"duplicate frame indices under {directory}")
    return files


def crop_frame_bounds(
    total_frames: int,
    start_sec: float | None,
    end_sec: float | None,
    fps: float = DEFAULT_FPS,
    context_frames: int = 4,
    duration_sec: float | None = None,
) -> tuple[int, int]:
    if start_sec is None or end_sec is None:
        return 0, total_frames
    if not (math.isfinite(start_sec) and math.isfinite(end_sec) and 0 <= start_sec < end_sec):
        raise ValueError(f"invalid annotation interval start={start_sec}, end={end_sec}")
    # Most clips are 30 fps, but the release also contains clips whose frame
    # count is near 10 fps or otherwise disagrees with duration*30. Align the
    # annotation to the actual sequence duration instead of producing an empty
    # or shifted crop. The declared fps remains metadata, not a blind assumption.
    timeline_fps = total_frames / duration_sec if duration_sec and duration_sec > 0 else fps
    start = max(0, math.floor(start_sec * timeline_fps) - context_frames)
    end = min(total_frames, math.ceil(end_sec * timeline_fps) + context_frames)
    if start >= end:
        raise ValueError(f"empty crop [{start}:{end}] for {total_frames} frames")
    return start, end


def load_aihub_keypoint_dir(
    keypoint_dir: str | Path,
    *,
    start_sec: float | None = None,
    end_sec: float | None = None,
    fps: float = DEFAULT_FPS,
    duration_sec: float | None = None,
    context_frames: int = 4,
    confidence_threshold: float = 0.05,
) -> CanonicalSequence:
    files = list_frame_files(keypoint_dir)
    timeline_fps = len(files) / duration_sec if duration_sec and duration_sec > 0 else fps
    start, end = crop_frame_bounds(
        len(files), start_sec, end_sec, fps, context_frames, duration_sec=duration_sec
    )
    files = files[start:end]
    xy_values: list[np.ndarray] = []
    confidence_values: list[np.ndarray] = []
    mask_values: list[np.ndarray] = []
    indices: list[int] = []
    for path in files:
        document = json.loads(path.read_text(encoding="utf-8"))
        xy, confidence, mask = parse_frame_document(document, confidence_threshold)
        xy_values.append(xy)
        confidence_values.append(confidence)
        mask_values.append(mask)
        indices.append(frame_index(path))
    sequence = CanonicalSequence(
        xy=np.stack(xy_values),
        confidence=np.stack(confidence_values),
        landmark_mask=np.stack(mask_values),
        frame_index=np.asarray(indices, dtype=np.int64),
        timestamp_sec=np.asarray(indices, dtype=np.float32) / np.float32(timeline_fps),
        source=SOURCE,
    )
    sequence.validate()
    return sequence
