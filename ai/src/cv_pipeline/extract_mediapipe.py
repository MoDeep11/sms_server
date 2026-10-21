from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .preprocess import FEATURE_VERSION, assemble_74


def _as_array(landmarks: object | None) -> np.ndarray | None:
    if landmarks is None:
        return None
    items = getattr(landmarks, "landmark", None)
    if items is None:
        return None
    return np.asarray([(p.x, p.y, p.z) for p in items], dtype=np.float32)


def extract_video(video_path: str | Path, target_fps: float = 15.0) -> tuple[np.ndarray, np.ndarray]:
    xy, mask, _ = extract_video_timed(video_path, target_fps)
    return xy, mask


def extract_video_timed(video_path: str | Path, target_fps: float = 30.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run pretrained MediaPipe Holistic over a video at target_fps.

    MediaPipe is an extractor here, not a model trained by this repository.
    """
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError("Install the optional mediapipe dependency before video extraction") from exc

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video_path}")
    source_fps = cap.get(cv2.CAP_PROP_FPS) or target_fps
    step_ms = 1000.0 / target_fps
    next_ms = 0.0
    xyz_frames: list[np.ndarray] = []
    mask_frames: list[np.ndarray] = []
    timestamps: list[float] = []
    with mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        refine_face_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:
        frame_index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            timestamp_ms = frame_index * 1000.0 / source_fps
            frame_index += 1
            if timestamp_ms + 1e-6 < next_ms:
                continue
            next_ms += step_ms
            result = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            xyz, valid = assemble_74(
                _as_array(result.left_hand_landmarks),
                _as_array(result.right_hand_landmarks),
                _as_array(result.face_landmarks),
                _as_array(result.pose_landmarks),
            )
            xyz[:, 0] *= frame.shape[1]
            xyz[:, 1] *= frame.shape[0]
            xyz_frames.append(xyz)
            mask_frames.append(valid)
            timestamps.append(timestamp_ms / 1000.0)
    cap.release()
    if not xyz_frames:
        raise ValueError(f"video has no decodable frames: {video_path}")
    return np.stack(xyz_frames), np.stack(mask_frames), np.asarray(timestamps, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("output")
    parser.add_argument("--fps", type=float, default=15.0)
    args = parser.parse_args()
    xyz, mask = extract_video(args.video, args.fps)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, xyz=xyz, landmark_mask=mask, feature_version=FEATURE_VERSION)
    print(json.dumps({"frames": len(xyz), "output": args.output, "feature_version": FEATURE_VERSION}))


if __name__ == "__main__":
    main()
