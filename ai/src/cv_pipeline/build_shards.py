from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .canonical_json import load_canonical_json
from .extract_mediapipe import extract_video
from .preprocess import FEATURE_VERSION, preprocess_sequence


REQUIRED_COLUMNS = {"path", "label", "signer_id", "split", "source_type"}


def _load(row: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
    if row["source_type"] == "canonical_json":
        return load_canonical_json(row["path"])
    if row["source_type"] == "video":
        return extract_video(row["path"])
    if row["source_type"] == "landmarks_npz":
        data = np.load(row["path"])
        return data["xyz"], data["landmark_mask"]
    raise ValueError(f"unsupported source_type={row['source_type']}")


def _write_shard(output_dir: Path, split: str, job_id: str, index: int, records: list[dict]) -> None:
    if not records:
        return
    target = output_dir / split
    target.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target / f"{job_id}-shard-{index:05d}.npz",
        features=np.stack([r["features"] for r in records]),
        frame_mask=np.stack([r["frame_mask"] for r in records]),
        labels=np.asarray([r["label"] for r in records], dtype=np.int64),
        signer_ids=np.asarray([r["signer_id"] for r in records]),
        sample_ids=np.asarray([r["sample_id"] for r in records]),
        feature_version=FEATURE_VERSION,
    )


def build(
    manifest: Path,
    output_dir: Path,
    samples_per_shard: int,
    job_id: str,
    label_list: Path | None = None,
) -> None:
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not REQUIRED_COLUMNS.issubset(rows[0]):
        raise ValueError(f"manifest needs columns: {sorted(REQUIRED_COLUMNS)}")
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "labels.json"
    if label_list:
        labels = [line.strip() for line in label_list.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        label_to_id = {label: index for index, label in enumerate(labels)}
    elif metadata_path.exists():
        label_to_id = json.loads(metadata_path.read_text(encoding="utf-8"))["label_to_id"]
    else:
        labels = sorted({row["label"] for row in rows})
        label_to_id = {label: index for index, label in enumerate(labels)}
    unknown = sorted({row["label"] for row in rows} - set(label_to_id))
    if unknown:
        raise ValueError(f"manifest contains labels absent from the fixed label map: {unknown}")
    metadata = {"feature_version": FEATURE_VERSION, "label_to_id": label_to_id}
    if metadata_path.exists() and json.loads(metadata_path.read_text(encoding="utf-8")) != metadata:
        raise ValueError("output directory already uses a different label map or feature version")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    buffers: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    shard_indices = {key: 0 for key in buffers}
    failures: list[dict[str, str]] = []
    for number, row in enumerate(rows, start=1):
        split = row["split"]
        if split not in buffers:
            raise ValueError(f"row {number}: split must be train/val/test")
        try:
            xyz, mask = _load(row)
            processed = preprocess_sequence(xyz, mask)
            if processed.frame_mask.sum() < 5:
                raise ValueError("fewer than 5 usable frames")
            buffers[split].append(
                {
                    "features": processed.features,
                    "frame_mask": processed.frame_mask,
                    "label": label_to_id[row["label"]],
                    "signer_id": row["signer_id"],
                    "sample_id": row.get("sample_id") or Path(row["path"]).stem,
                }
            )
        except Exception as exc:  # keep a multi-hour preprocessing job resumable/auditable
            failures.append({"path": row["path"], "error": repr(exc)})
        if len(buffers[split]) >= samples_per_shard:
            _write_shard(output_dir, split, job_id, shard_indices[split], buffers[split])
            shard_indices[split] += 1
            buffers[split].clear()
    for split, records in buffers.items():
        _write_shard(output_dir, split, job_id, shard_indices[split], records)
    (output_dir / f"failures-{job_id}.json").write_text(
        json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compress selected videos/keypoints into Colab-friendly shards")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--samples-per-shard", type=int, default=2048)
    parser.add_argument("--job-id", default="00000", help="unique prefix for resumable manifest chunks")
    parser.add_argument("--label-list", type=Path, help="fixed one-label-per-line vocabulary for chunked jobs")
    args = parser.parse_args()
    build(args.manifest, args.output_dir, args.samples_per_shard, args.job_id, args.label_list)


if __name__ == "__main__":
    main()
