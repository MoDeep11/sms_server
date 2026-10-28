from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .preprocess import FEATURE_VERSION, assemble_74, MEDIAPIPE_MAPPING_VERSION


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


def extract_video_timed(video_path: str | Path, target_fps: float = 15.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    if not np.isfinite(target_fps) or target_fps <= 0:
        cap.release()
        raise ValueError('target_fps must be finite and positive')
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(source_fps) or not 0 < source_fps < 1000:
        source_fps = target_fps
    step_ms = 1000.0 / target_fps
    next_ms = 0.0
    xyz_frames: list[np.ndarray] = []
    mask_frames: list[np.ndarray] = []
    timestamps: list[float] = []
    try:
        with mp.solutions.holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            refine_face_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as holistic:
            frame_index = 0
            last_timestamp_ms = -float('inf')
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                pts = cap.get(cv2.CAP_PROP_POS_MSEC)
                timestamp_ms = pts if np.isfinite(pts) and pts >= 0 and pts > last_timestamp_ms else frame_index * 1000.0 / source_fps
                if timestamp_ms <= last_timestamp_ms:
                    timestamp_ms = last_timestamp_ms + 1000.0 / source_fps
                last_timestamp_ms = timestamp_ms
                frame_index += 1
                if timestamp_ms + 1e-6 < next_ms:
                    continue
                next_ms = (np.floor((timestamp_ms + 1e-6) / step_ms) + 1) * step_ms
                result = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                pose_points = getattr(result.pose_landmarks, 'landmark', None)
                xyz, valid = assemble_74(
                    _as_array(result.left_hand_landmarks),
                    _as_array(result.right_hand_landmarks),
                    _as_array(result.face_landmarks),
                    _as_array(result.pose_landmarks),
                    mapping_version=MEDIAPIPE_MAPPING_VERSION,
                    pose_visibility=np.asarray([p.visibility for p in pose_points]) if pose_points else None,
                )
                xyz[:, 0] *= frame.shape[1]
                xyz[:, 1] *= frame.shape[0]
                xyz_frames.append(xyz)
                mask_frames.append(valid)
                timestamps.append(timestamp_ms / 1000.0)
    finally:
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
    xyz, mask, times = extract_video_timed(args.video, args.fps)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, xyz=xyz, landmark_mask=mask, timestamp_sec=times,
                        feature_version=FEATURE_VERSION, input_source='mediapipe',
                        nominal_fps=args.fps, mapping_version=MEDIAPIPE_MAPPING_VERSION)
    print(json.dumps({"frames": len(xyz), "output": args.output, "feature_version": FEATURE_VERSION}))


if __name__ == "__main__":
    main()
