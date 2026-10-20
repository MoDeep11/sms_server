from __future__ import annotations

import argparse
import json
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from .model import load_model_from_checkpoint
from .preprocess import assemble_74, preprocess_sequence


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    top3: tuple[tuple[str, float], ...]


def _landmarks_to_pixels(landmarks: Any | None, width: int, height: int) -> np.ndarray | None:
    """Convert MediaPipe normalized xy to pixel-equivalent coordinates."""
    if landmarks is None:
        return None
    points = getattr(landmarks, "landmark", None)
    if points is None:
        return None
    return np.asarray([(point.x * width, point.y * height) for point in points], dtype=np.float32)


def _load_model(checkpoint_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict[int, str], int]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = load_model_from_checkpoint(checkpoint)
    model.to(device).eval()
    metadata = checkpoint["labels"]
    target_frames = int(metadata["target_frames"])
    id_to_label = {int(index): label for label, index in metadata["label_to_id"].items()}
    if checkpoint["model_args"]["input_size"] != int(metadata["feature_dim"]):
        raise ValueError("checkpoint model input size and preprocessing metadata disagree")
    return model, id_to_label, target_frames


@torch.inference_mode()
def _predict(
    model: torch.nn.Module,
    coordinates: deque[np.ndarray],
    masks: deque[np.ndarray],
    id_to_label: dict[int, str],
    device: torch.device,
) -> Prediction:
    target_frames = coordinates.maxlen
    if target_frames is None or len(coordinates) != target_frames:
        raise ValueError("prediction requires one complete window")
    processed = preprocess_sequence(
        np.stack(coordinates), np.stack(masks), target_frames=target_frames
    )
    features = torch.from_numpy(processed.features).unsqueeze(0).to(device)
    frame_mask = torch.from_numpy(processed.frame_mask).unsqueeze(0).bool().to(device)
    probabilities = model(features, frame_mask).softmax(dim=-1)[0]
    values, indices = probabilities.topk(min(3, len(id_to_label)))
    top3 = tuple(
        (id_to_label[int(index)], float(value))
        for value, index in zip(values.cpu(), indices.cpu())
    )
    return Prediction(top3[0][0], top3[0][1], top3)


def _status_text(prediction: Prediction | None, threshold: float) -> str:
    if prediction is None:
        return "COLLECTING"
    if prediction.confidence < threshold:
        return f"UNCERTAIN ({prediction.confidence:.2f})"
    return f"{prediction.label} ({prediction.confidence:.2f})"


def run(
    checkpoint_path: Path,
    camera_index: int,
    threshold: float,
    hop_frames: int,
    requested_fps: float,
    device_name: str,
) -> None:
    try:
        import mediapipe as mp
    except ImportError as exception:
        raise RuntimeError(
            'MediaPipe is required. Install it with: .venv/bin/python -m pip install "mediapipe>=0.10.14,<0.11"'
        ) from exception

    device = torch.device(
        "cuda" if device_name == "cuda" or (device_name == "auto" and torch.cuda.is_available()) else "cpu"
    )
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    model, id_to_label, target_frames = _load_model(checkpoint_path, device)
    coordinates: deque[np.ndarray] = deque(maxlen=target_frames)
    masks: deque[np.ndarray] = deque(maxlen=target_frames)
    recent_labels: deque[str] = deque(maxlen=3)
    prediction: Prediction | None = None
    last_logged_state: str | None = None

    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        raise RuntimeError(f"cannot open camera index {camera_index}")
    capture.set(cv2.CAP_PROP_FPS, requested_fps)
    actual_fps = capture.get(cv2.CAP_PROP_FPS) or requested_fps
    holistic_api = getattr(getattr(mp, "solutions", None), "holistic", None)
    if holistic_api is None:
        capture.release()
        raise RuntimeError(
            "installed MediaPipe does not provide mp.solutions.holistic; install a 0.10.x build that includes Solutions"
        )

    print(json.dumps({
        "checkpoint": str(checkpoint_path), "camera": camera_index,
        "target_frames": target_frames, "camera_fps": actual_fps,
        "window_seconds": target_frames / max(actual_fps, 1.0),
        "threshold": threshold, "device": str(device),
    }, ensure_ascii=False))
    print("Press q or ESC to quit; press r to clear the temporal window.")

    frame_number = 0
    last_inference_ms = 0.0
    try:
        with holistic_api.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            refine_face_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as holistic:
            while True:
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("camera stopped returning frames")
                height, width = frame.shape[:2]
                # Do not mirror model input: handedness must remain anatomical.
                result = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                xy, landmark_mask = assemble_74(
                    _landmarks_to_pixels(result.left_hand_landmarks, width, height),
                    _landmarks_to_pixels(result.right_hand_landmarks, width, height),
                    _landmarks_to_pixels(result.face_landmarks, width, height),
                    _landmarks_to_pixels(result.pose_landmarks, width, height),
                )
                coordinates.append(xy)
                masks.append(landmark_mask)
                frame_number += 1
                if len(coordinates) == target_frames and frame_number % hop_frames == 0:
                    started = time.perf_counter()
                    raw_prediction = _predict(model, coordinates, masks, id_to_label, device)
                    last_inference_ms = (time.perf_counter() - started) * 1000.0
                    recent_labels.append(raw_prediction.label)
                    stable_label = Counter(recent_labels).most_common(1)[0][0]
                    prediction = Prediction(
                        stable_label,
                        raw_prediction.confidence if stable_label == raw_prediction.label else 0.0,
                        raw_prediction.top3,
                    )
                    logged_state = prediction.label if prediction.confidence >= threshold else "UNCERTAIN"
                    if logged_state != last_logged_state:
                        print(json.dumps({
                            "prediction": logged_state,
                            "confidence": prediction.confidence,
                            "top3": prediction.top3,
                        }, ensure_ascii=False), flush=True)
                        last_logged_state = logged_state

                # Mirroring is display-only, so left/right input semantics stay unchanged.
                display = cv2.flip(frame, 1)
                status = _status_text(prediction, threshold)
                cv2.rectangle(display, (0, 0), (display.shape[1], 112), (0, 0, 0), -1)
                cv2.putText(display, status, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (30, 220, 30), 2, cv2.LINE_AA)
                progress = min(len(coordinates) / target_frames, 1.0)
                cv2.putText(
                    display,
                    f"window {len(coordinates)}/{target_frames}  infer {last_inference_ms:.1f}ms",
                    (18, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (220, 220, 220), 1, cv2.LINE_AA,
                )
                cv2.rectangle(display, (18, 78), (318, 91), (80, 80, 80), 1)
                cv2.rectangle(display, (19, 79), (19 + int(298 * progress), 90), (50, 180, 250), -1)
                if prediction is not None:
                    top3_text = " | ".join(f"{label}:{confidence:.2f}" for label, confidence in prediction.top3)
                    # Korean glyphs may not render in OpenCV's built-in font; keep terminal output authoritative.
                    cv2.putText(display, top3_text, (18, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)
                cv2.imshow("SMS BiLSTM webcam demo", display)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    coordinates.clear()
                    masks.clear()
                    recent_labels.clear()
                    prediction = None
                    last_logged_state = None
    finally:
        capture.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Quick MediaPipe webcam demo for a trained BiLSTM checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.80)
    parser.add_argument("--hop-frames", type=int, default=5)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    arguments = parser.parse_args()
    if not 0.0 <= arguments.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1")
    if arguments.hop_frames < 1 or arguments.fps <= 0:
        parser.error("--hop-frames and --fps must be positive")
    run(
        arguments.checkpoint, arguments.camera, arguments.threshold,
        arguments.hop_frames, arguments.fps, arguments.device,
    )


if __name__ == "__main__":
    main()
