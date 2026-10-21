"""Build full-length sentence features; observed time remains present during detector gaps."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .aihub_openpose_adapter import list_frame_files, frame_index, load_aihub_keypoint_dir
from .canonical_schema import FEATURE_VERSION, SCHEMA_VERSION
from .preprocess import preprocess_sequence
from .sequence import file_sha256, read_sentence_manifest


def sentence_features(xy: np.ndarray, landmark_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(xy) < 1 or not np.any(landmark_mask):
        raise ValueError("sentence has no observed landmarks")
    processed = preprocess_sequence(xy, landmark_mask, target_frames=len(xy))
    return processed.features, np.ones(len(xy), dtype=bool)


def build_features(manifest: Path, *, splits: tuple[str, ...] = ("train", "val")) -> dict:
    records = read_sentence_manifest(manifest)
    pending = [r for r in records if r["split"] in splits]
    # Fail before producing partial artifacts when source data has not been supplied.
    missing = [r["sample_id"] for r in pending if not r.get("source_path") or not Path(r["source_path"]).exists()]
    if missing:
        raise ValueError(f"missing sentence sources ({len(missing)}), e.g. {missing[:3]}")
    for record in pending:
        destination = manifest.parent / record["features_path"]
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite features: {destination}")
    for record in pending:
        source = Path(record["source_path"])
        if record["source_type"] == "aihub_keypoint_dir":
            files = list_frame_files(source)
            indices = [frame_index(p) for p in files]
            if indices != list(range(indices[0], indices[0] + len(indices))):
                raise ValueError(f"{source}: missing frame indices; restore the timeline before feature extraction")
            sequence = load_aihub_keypoint_dir(source, duration_sec=record["duration_sec"])
            xy, mask, timestamps = sequence.xy, sequence.landmark_mask, sequence.timestamp_sec
        elif record["source_type"] == "video":
            from .extract_mediapipe import extract_video
            xy, mask = extract_video(source, target_fps=30)
            timestamps = np.arange(len(xy), dtype=np.float32) / 30.0
        else:
            raise ValueError(f"unsupported sentence source: {record['source_type']}")
        features, time_mask = sentence_features(xy, mask)
        destination = manifest.parent / record["features_path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination, features=features, frame_mask=time_mask,
                            landmark_mask=mask, timestamp_sec=timestamps,
                            schema_version=SCHEMA_VERSION, feature_version=FEATURE_VERSION)
        record["feature_sha256"] = file_sha256(destination)
        record["feature_source"] = "aihub_openpose" if record["source_type"] == "aihub_keypoint_dir" else "mediapipe"
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    return {"built": len(pending), "splits": splits, "manifest_sha256": file_sha256(manifest)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=["train", "val"])
    args = parser.parse_args()
    print(json.dumps(build_features(args.manifest, splits=tuple(args.splits))))


if __name__ == "__main__":
    main()
