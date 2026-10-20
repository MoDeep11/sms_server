from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .aihub_openpose_adapter import load_aihub_keypoint_dir
from .canonical_json import load_canonical_json
from .canonical_schema import FEATURE_VERSION, SCHEMA_VERSION
from .extract_mediapipe import extract_video
from .preprocess import preprocess_sequence


REQUIRED_COLUMNS = {
    "keypoint_dir", "label", "word_id", "signer_id", "angle", "split", "source_type",
    "sample_id", "utterance_group", "feature_source", "start_sec", "end_sec", "fps", "schema_version",
}


def _load(row: dict[str, str], context_frames: int) -> tuple[np.ndarray, np.ndarray, int]:
    if row["source_type"] == "aihub_keypoint_dir":
        sequence = load_aihub_keypoint_dir(
            row["keypoint_dir"],
            start_sec=float(row["start_sec"]),
            end_sec=float(row["end_sec"]),
            fps=float(row.get("fps") or 30),
            duration_sec=float(row["duration_sec"]),
            context_frames=context_frames,
        )
        return sequence.xy, sequence.landmark_mask, len(sequence.xy)
    path = row.get("path") or row.get("keypoint_dir")
    if row["source_type"] == "canonical_json":
        values, mask = load_canonical_json(path)
        return values, mask, len(values)
    if row["source_type"] == "video":
        values, mask = extract_video(path)
        return values, mask, len(values)
    if row["source_type"] == "landmarks_npz":
        with np.load(path) as data:
            values, mask = data["xy" if "xy" in data else "xyz"], data["landmark_mask"]
        return values, mask, len(values)
    raise ValueError(f"unsupported source_type={row['source_type']}")


def _write_shard(output_dir: Path, split: str, index: int, records: list[dict[str, object]], metadata: dict[str, object]) -> None:
    if not records:
        return
    target = output_dir / split
    target.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target / f"part-shard-{index:05d}.npz",
        features=np.stack([record["features"] for record in records]),
        frame_mask=np.stack([record["frame_mask"] for record in records]),
        labels=np.asarray([record["label"] for record in records], dtype=np.int64),
        signer_ids=np.asarray([record["signer_id"] for record in records]),
        sample_ids=np.asarray([record["sample_id"] for record in records]),
        utterance_groups=np.asarray([record["utterance_group"] for record in records]),
        word_ids=np.asarray([record["word_id"] for record in records]),
        angles=np.asarray([record["angle"] for record in records]),
        feature_sources=np.asarray([record["feature_source"] for record in records]),
        original_frame_counts=np.asarray([record["original_frame_count"] for record in records], dtype=np.int32),
        cropped_frame_counts=np.asarray([record["cropped_frame_count"] for record in records], dtype=np.int32),
        valid_frame_ratios=np.asarray([record["valid_frame_ratio"] for record in records], dtype=np.float32),
        left_hand_valid_ratios=np.asarray([record["left_hand_valid_ratio"] for record in records], dtype=np.float32),
        right_hand_valid_ratios=np.asarray([record["right_hand_valid_ratio"] for record in records], dtype=np.float32),
        schema_version=np.asarray(metadata["schema_version"]),
        feature_version=np.asarray(metadata["feature_version"]),
        target_frames=np.asarray(metadata["target_frames"], dtype=np.int32),
        feature_dim=np.asarray(metadata["feature_dim"], dtype=np.int32),
        split_version=np.asarray(metadata["split_version"]),
    )


def build(
    manifest: Path,
    output_dir: Path,
    samples_per_shard: int,
    label_list: Path,
    target_frames: int = 45,
    schema_version: str = SCHEMA_VERSION,
    context_frames: int = 4,
    allowed_angles: set[str] | None = None,
    split_version: str | None = None,
) -> dict[str, object]:
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not REQUIRED_COLUMNS.issubset(rows[0]):
        raise ValueError(f"manifest needs columns: {sorted(REQUIRED_COLUMNS)}")
    manifest_versions = {row.get("split_version", "").strip() for row in rows} - {""}
    if split_version and manifest_versions and manifest_versions != {split_version}:
        raise ValueError(f"requested split version {split_version!r} != manifest {sorted(manifest_versions)}")
    if not split_version:
        if len(manifest_versions) != 1:
            raise ValueError("manifest must contain one split_version or --split-version must be provided")
        split_version = next(iter(manifest_versions))
    if schema_version != SCHEMA_VERSION or any(row["schema_version"] != schema_version for row in rows):
        raise ValueError("manifest/requested canonical schema mismatch")
    labels = [line.strip() for line in label_list.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(labels) != len(set(labels)):
        raise ValueError("label list contains duplicates")
    label_to_id = {label: index for index, label in enumerate(labels)}
    rows = [row for row in rows if row["label"] in label_to_id and (not allowed_angles or row["angle"] in allowed_angles)]
    if not rows:
        raise ValueError("no manifest rows remain after label/angle filtering")
    unknown = sorted({row["label"] for row in rows} - set(label_to_id))
    if unknown:
        raise ValueError(f"manifest labels absent from label map: {unknown}")

    output_dir.mkdir(parents=True, exist_ok=True)
    existing = list(output_dir.glob("*/*-shard-*.npz"))
    if existing:
        raise ValueError(f"output directory already contains shards: {output_dir}")
    buffers: dict[str, list[dict[str, object]]] = {"train": [], "val": [], "test": []}
    shard_indices = {key: 0 for key in buffers}
    failures: list[dict[str, str]] = []
    accepted = Counter()
    label_split_counts: dict[str, Counter[str]] = defaultdict(Counter)
    signer_counts = Counter()
    angle_counts = Counter()
    word_counts = Counter()
    hand_ratios: list[tuple[float, float]] = []
    frame_count_differences: list[float] = []
    effective_fps_values: list[float] = []
    feature_dim: int | None = None
    metadata: dict[str, object] | None = None

    for number, row in enumerate(rows, start=1):
        split = row["split"]
        if split not in buffers:
            raise ValueError(f"row {number}: split must be train/val/test")
        try:
            coordinates, mask, cropped_count = _load(row, context_frames)
            processed = preprocess_sequence(coordinates, mask, target_frames=target_frames)
            if processed.valid_frame_count < 5:
                raise ValueError("fewer than 5 usable frames")
            if not np.isfinite(processed.features).all():
                raise ValueError("processed features contain NaN/Inf")
            if feature_dim is None:
                feature_dim = int(processed.features.shape[1])
                metadata = {
                    "schema_version": schema_version,
                    "feature_version": FEATURE_VERSION,
                    "target_frames": target_frames,
                    "feature_dim": feature_dim,
                    "source_fps": 30,
                    "split_version": split_version,
                    "context_frames": context_frames,
                    "label_to_id": label_to_id,
                }
                (output_dir / "metadata.json").write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                (output_dir / "labels.json").write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            elif processed.features.shape[1] != feature_dim:
                raise ValueError("feature dimension changed within build")
            original_count = len(list(Path(row["keypoint_dir"]).glob("*_keypoints.json")))
            frame_valid = processed.landmark_mask.sum(axis=1) > 0
            valid_ratio = float(frame_valid.mean())
            left_ratio = float(processed.landmark_mask[:, :21].mean())
            right_ratio = float(processed.landmark_mask[:, 21:42].mean())
            record: dict[str, object] = {
                "features": processed.features,
                "frame_mask": processed.frame_mask,
                "label": label_to_id[row["label"]],
                "signer_id": row["signer_id"],
                "sample_id": row["sample_id"],
                "utterance_group": row["utterance_group"],
                "word_id": row["word_id"],
                "angle": row["angle"],
                "feature_source": row["feature_source"],
                "original_frame_count": original_count,
                "cropped_frame_count": cropped_count,
                "valid_frame_ratio": valid_ratio,
                "left_hand_valid_ratio": left_ratio,
                "right_hand_valid_ratio": right_ratio,
            }
            buffers[split].append(record)
            accepted[split] += 1
            label_split_counts[split][row["label"]] += 1
            signer_counts[row["signer_id"]] += 1
            angle_counts[row["angle"]] += 1
            word_counts[row["word_id"]] += 1
            hand_ratios.append((left_ratio, right_ratio))
            frame_count_differences.append(original_count - float(row["duration_sec"]) * 30.0)
            effective_fps_values.append(original_count / float(row["duration_sec"]))
        except Exception as exception:
            failures.append({"sample_id": row.get("sample_id", ""), "path": row.get("keypoint_dir", ""), "error": repr(exception)})
        if len(buffers[split]) >= samples_per_shard:
            assert metadata is not None
            _write_shard(output_dir, split, shard_indices[split], buffers[split], metadata)
            shard_indices[split] += 1
            buffers[split].clear()
    assert metadata is not None
    for split, records in buffers.items():
        _write_shard(output_dir, split, shard_indices[split], records, metadata)

    expected_labels = set(label_to_id)
    missing = {split: sorted(expected_labels - set(counts)) for split, counts in label_split_counts.items()}
    missing.update({split: sorted(expected_labels) for split in buffers if split not in label_split_counts})
    report: dict[str, object] = {
        "input_samples": len(rows),
        "accepted_samples": sum(accepted.values()),
        "excluded_samples": len(failures),
        "accepted_by_split": dict(sorted(accepted.items())),
        "label_counts": {split: dict(sorted(counts.items())) for split, counts in sorted(label_split_counts.items())},
        "signer_counts": dict(sorted(signer_counts.items())),
        "angle_counts": dict(sorted(angle_counts.items())),
        "word_id_counts": dict(sorted(word_counts.items())),
        "missing_labels_by_split": missing,
        "left_hand_valid_ratio_mean": float(np.mean([item[0] for item in hand_ratios])),
        "right_hand_valid_ratio_mean": float(np.mean([item[1] for item in hand_ratios])),
        "frame_count_minus_duration_x30": {
            "min": float(np.min(frame_count_differences)),
            "median": float(np.median(frame_count_differences)),
            "max": float(np.max(frame_count_differences)),
        },
        "effective_fps": {
            "min": float(np.min(effective_fps_values)),
            "median": float(np.median(effective_fps_values)),
            "max": float(np.max(effective_fps_values)),
            "below_20_count": int(sum(value < 20 for value in effective_fps_values)),
            "outside_27_to_33_count": int(sum(not 27 <= value <= 33 for value in effective_fps_values)),
        },
        "nan_or_inf": 0,
        "split_version": split_version,
        "failures": failures,
    }
    (output_dir / "preprocessing_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if failures or any(missing.values()):
        raise RuntimeError(f"shard QA failed: failures={len(failures)}, missing_labels={missing}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build audited common2d NPZ shards")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--samples-per-shard", type=int, default=512)
    parser.add_argument("--label-list", type=Path, required=True)
    parser.add_argument("--target-frames", type=int, choices=(15, 30, 45, 60), default=45)
    parser.add_argument("--schema-version", default=SCHEMA_VERSION)
    parser.add_argument("--context-frames", type=int, default=4)
    parser.add_argument("--angles", nargs="*", choices=("D", "F", "L", "R", "U"))
    parser.add_argument("--workers", type=int, default=1, help="reserved; parsing is streaming and bounded")
    parser.add_argument("--split-version", help="required only for legacy manifests without a split_version column")
    arguments = parser.parse_args()
    report = build(
        arguments.manifest, arguments.output_dir, arguments.samples_per_shard,
        arguments.label_list, arguments.target_frames, arguments.schema_version,
        arguments.context_frames, set(arguments.angles) if arguments.angles else None,
        arguments.split_version,
    )
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
