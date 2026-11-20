#!/usr/bin/env python
"""Explain why a video is (not) rejected as invalid input by the native15 model.

Runs the extractor(s) over a video sampled at 15 fps and evaluates the same
gates as sign_recognition.inference.NativeSession.predict_features:
  1. >= 80% of frames have at least one observed landmark
  2. a hand is observed in at least one frame
  3. both shoulders are observed in at least one frame

Usage (from ai/):
  python scripts/diagnose_input_quality.py VIDEO [--extractor dwpose|mediapipe|both]
      [--provider cuda|cpu] [--threshold 0.3] [--save-debug DIR]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

AI_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI_ROOT / "src"))
sys.path.insert(0, str(AI_ROOT))

from cv_pipeline.canonical_schema import BODY_NAMES  # noqa: E402

GROUPS = {"left_hand": slice(0, 21), "right_hand": slice(21, 42),
          "face": slice(42, 62), "body": slice(62, 74)}


def read_frames(path: Path, fps: float = 15.0):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise SystemExit(f"cannot open video: {path}")
    source_fps = capture.get(cv2.CAP_PROP_FPS) or fps
    frames = []
    index = 0
    next_pick = 0.0
    step = source_fps / fps
    while True:
        ok, image = capture.read()
        if not ok:
            break
        if index >= next_pick - 1e-6:
            frames.append(image)
            next_pick += step
        index += 1
    capture.release()
    return frames, source_fps


def make_extractor(name: str, provider: str, threshold: float):
    if name == "dwpose":
        from cv_pipeline.dwpose_extractor import DwPoseRuntime, DwPoseStreamExtractor
        models = AI_ROOT / "sign_recognition" / "dwpose_models"
        runtime = DwPoseRuntime(models / "yolox_l.onnx", models / "dw-ll_ucoco_384.onnx",
                                provider=provider)
        return DwPoseStreamExtractor(runtime, confidence_threshold=threshold)
    from cv_pipeline.stream_extractor import StreamExtractor
    return StreamExtractor()


def diagnose(name: str, frames: list, provider: str, threshold: float, debug_dir: Path | None):
    extractor = make_extractor(name, provider, threshold)
    masks = []
    for number, image in enumerate(frames):
        xy, mask = extractor.process(image)
        masks.append(mask)
        if debug_dir is not None and mask.sum() == 0:
            debug_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(debug_dir / f"{name}_empty_{number:04d}.jpg"), image)
    extractor.close()
    observed = np.stack(masks) > 0.5
    hands = observed[:, :42].any(1)
    valid = observed.any(1)
    shoulders = observed[:, 62] & observed[:, 63]

    print(f"\n=== {name} ({len(frames)} frames @15fps) ===")
    print(f"frames with any landmark : {valid.mean():6.1%}   (gate 1: must be >= 80%)")
    print(f"frames with a hand       : {hands.mean():6.1%}   (gate 2: must be > 0%)")
    print(f"frames with both shoulders: {shoulders.mean():6.1%}   (gate 3: must be > 0%)")
    for group, part in GROUPS.items():
        print(f"  {group:<10} mean observed ratio {observed[:, part].mean():6.1%}")
    body = observed[:, 62:74].mean(0)
    print("  body detail: " + ", ".join(f"{n}={v:.0%}" for n, v in zip(BODY_NAMES, body)))
    reasons = []
    if valid.mean() < 0.8:
        reasons.append("gate 1 (too many frames with no landmarks at all - person not detected?)")
    if not hands.any():
        reasons.append("gate 2 (no hand ever observed)")
    if not shoulders.any():
        reasons.append("gate 3 (shoulders never observed)")
    print("VERDICT: " + ("REJECTED -> " + "; ".join(reasons) if reasons else "passes quality gates"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--extractor", choices=("dwpose", "mediapipe", "both"), default="both")
    parser.add_argument("--provider", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--threshold", type=float, default=0.3, help="DWPose keypoint confidence threshold")
    parser.add_argument("--save-debug", type=Path, help="save frames where nothing was detected")
    args = parser.parse_args()

    frames, source_fps = read_frames(args.video)
    if not frames:
        raise SystemExit("video has no frames")
    height, width = frames[0].shape[:2]
    print(f"{args.video}: {width}x{height}, source fps {source_fps:.1f}, sampled {len(frames)} frames")
    names = ("dwpose", "mediapipe") if args.extractor == "both" else (args.extractor,)
    for name in names:
        diagnose(name, frames, args.provider, args.threshold, args.save_debug)


if __name__ == "__main__":
    main()
