from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from .canonical_schema import SCHEMA_VERSION


SAMPLE_RE = re.compile(r"^NIA_SL_(WORD\d+)_(REAL\d+)(?:_[^_]+)*_([DFLRU])$")
KEYPOINT_RE = re.compile(r"^NIA_SL_(WORD\d+)_(REAL\d+)_([DFLRU])$")
FIELDS = (
    "keypoint_dir",
    "morpheme_path",
    "label",
    "word_id",
    "signer_id",
    "angle",
    "split",
    "sample_id",
    "utterance_group",
    "source_type",
    "feature_source",
    "dataset_partition",
    "start_sec",
    "end_sec",
    "duration_sec",
    "fps",
    "schema_version",
)


def dataset_partition(path: Path) -> str:
    """Return the AI Hub source partition encoded in a metadata path."""
    parts = {part.lower() for part in path.parts}
    matches = [name for name in ("train", "validation") if name in parts]
    if len(matches) != 1:
        raise ValueError(f"cannot determine train/validation partition from {path}")
    return matches[0]


def canonical_sample_id(name: str) -> str:
    stem = Path(name).stem.removesuffix("_morpheme")
    match = SAMPLE_RE.fullmatch(stem)
    if not match:
        raise ValueError(f"cannot derive sample ID from {name!r}")
    word_id, signer_id, angle = match.groups()
    return f"NIA_SL_{word_id}_{signer_id}_{angle}"


def _annotation(path: Path) -> tuple[str, float, float, float, str]:
    document = json.loads(path.read_text(encoding="utf-8"))
    metadata = document.get("metaData") or {}
    entries = document.get("data") or []
    if len(entries) != 1:
        raise ValueError(f"{path}: expected exactly one morpheme entry")
    entry = entries[0]
    attributes = entry.get("attributes") or []
    labels = [item.get("name") for item in attributes if isinstance(item, dict) and item.get("name")]
    if len(labels) != 1:
        raise ValueError(f"{path}: expected exactly one gloss label")
    return (
        labels[0],
        float(entry["start"]),
        float(entry["end"]),
        float(metadata["duration"]),
        canonical_sample_id(metadata.get("name") or path.name),
    )


def build_manifest(
    morpheme_root: Path,
    keypoint_root: Path,
    label_list: Path,
    output: Path,
) -> dict[str, object]:
    labels = [line.strip() for line in label_list.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(labels) != 50 or len(labels) != len(set(labels)):
        raise ValueError(f"expected 50 unique target labels, got {len(labels)}")
    target_labels = set(labels)

    keypoints: dict[str, Path] = {}
    for directory in keypoint_root.rglob("NIA_SL_WORD*_REAL??_?"):
        if not directory.is_dir() or not KEYPOINT_RE.fullmatch(directory.name):
            continue
        if directory.name in keypoints:
            raise ValueError(f"duplicate keypoint sample: {directory.name}")
        keypoints[directory.name] = directory
    if not keypoints:
        raise ValueError(f"no keypoint directories found under {keypoint_root}")
    selected_word_ids = {sample.split("_")[2] for sample in keypoints}

    annotations: dict[str, tuple[Path, str, float, float, float]] = {}
    for path in morpheme_root.rglob("*_morpheme.json"):
        parts = path.stem.split("_")
        if len(parts) < 4 or parts[2] not in selected_word_ids:
            continue
        label, start, end, duration, sample_id = _annotation(path)
        if label not in target_labels:
            continue
        if sample_id in annotations:
            raise ValueError(f"duplicate normalized morpheme sample: {sample_id}")
        annotations[sample_id] = (path, label, start, end, duration)

    missing_keypoints = sorted(set(annotations) - set(keypoints))
    missing_annotations = sorted(set(keypoints) - set(annotations))
    if missing_keypoints or missing_annotations:
        raise ValueError(
            f"sample set mismatch: metadata-keypoint={missing_keypoints[:10]}, "
            f"keypoint-metadata={missing_annotations[:10]}"
        )

    rows: list[dict[str, str]] = []
    for sample_id in sorted(keypoints):
        match = KEYPOINT_RE.fullmatch(sample_id)
        assert match is not None
        word_id, signer_id, angle = match.groups()
        path, label, start, end, duration = annotations[sample_id]
        if not (0 <= start < end <= duration + 1e-3):
            raise ValueError(f"{path}: annotation lies outside duration")
        rows.append(
            {
                "keypoint_dir": str(keypoints[sample_id].resolve()),
                "morpheme_path": str(path.resolve()),
                "label": label,
                "word_id": word_id,
                "signer_id": signer_id,
                "angle": angle,
                "split": "",
                "sample_id": sample_id,
                "utterance_group": f"{word_id}_{signer_id}",
                "source_type": "aihub_keypoint_dir",
                "feature_source": "aihub_openpose",
                "dataset_partition": dataset_partition(path),
                "start_sec": f"{start:.6f}",
                "end_sec": f"{end:.6f}",
                "duration_sec": f"{duration:.6f}",
                "fps": "30",
                "schema_version": SCHEMA_VERSION,
            }
        )

    observed_labels = {row["label"] for row in rows}
    if observed_labels != target_labels:
        raise ValueError(f"target label mismatch: missing={sorted(target_labels-observed_labels)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    summary: dict[str, object] = {
        "samples": len(rows),
        "labels": len(observed_labels),
        "word_ids": len({row["word_id"] for row in rows}),
        "signers": len({row["signer_id"] for row in rows}),
        "by_signer": dict(sorted(Counter(row["signer_id"] for row in rows).items())),
        "by_angle": dict(sorted(Counter(row["angle"] for row in rows).items())),
        "by_partition": dict(sorted(Counter(row["dataset_partition"] for row in rows).items())),
        "signers_by_partition": {
            partition: sorted({row["signer_id"] for row in rows if row["dataset_partition"] == partition})
            for partition in ("train", "validation")
        },
        "metadata_minus_keypoints": 0,
        "keypoints_minus_metadata": 0,
    }
    output.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the audited AI Hub REAL50 manifest")
    parser.add_argument("--morpheme-root", type=Path, required=True)
    parser.add_argument("--keypoint-root", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(build_manifest(arguments.morpheme_root, arguments.keypoint_root, arguments.labels, arguments.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
