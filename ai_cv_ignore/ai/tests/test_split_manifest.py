from __future__ import annotations

import csv
from pathlib import Path

import pytest

from cv_pipeline.split_manifest import SPLIT_VERSION_V2, split_manifest
from cv_pipeline.build_manifest import dataset_partition


FIELDS = (
    "sample_id", "utterance_group", "label", "word_id", "signer_id", "angle",
    "feature_source", "keypoint_dir", "morpheme_path", "dataset_partition",
)


def _manifest(tmp_path: Path, bad_partition: bool = False) -> Path:
    rows = []
    placeholder = tmp_path / "exists"
    placeholder.touch()
    for signer_number in range(1, 19):
        signer = f"REAL{signer_number:02d}"
        partition = "validation" if signer_number >= 17 else "train"
        if bad_partition and signer == "REAL17":
            partition = "train"
        for label in ("구급차", "병원"):
            for angle in "DFLRU":
                sample_id = f"{signer}-{label}-{angle}"
                rows.append({
                    "sample_id": sample_id, "utterance_group": sample_id,
                    "label": label, "word_id": f"WORD-{label}", "signer_id": signer,
                    "angle": angle, "feature_source": "aihub_openpose",
                    "keypoint_dir": str(placeholder), "morpheme_path": str(placeholder),
                    "dataset_partition": partition,
                })
    path = tmp_path / "manifest.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_official_v2_split_is_partition_safe(tmp_path: Path) -> None:
    summary = split_manifest(
        _manifest(tmp_path), tmp_path / "split.csv", tmp_path / "split.json",
        protocol="official-validation-test-v2",
    )
    assert summary["split_version"] == SPLIT_VERSION_V2
    assert summary["sample_counts"] == {"test": 20, "train": 140, "val": 20}
    assert summary["test"] == ["REAL17", "REAL18"]
    assert summary["val"] == ["REAL06", "REAL08"]
    assert summary["missing_angles"] == {"train": [], "val": [], "test": []}


def test_official_v2_rejects_partition_leakage(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must come from validation"):
        split_manifest(
            _manifest(tmp_path, bad_partition=True), tmp_path / "split.csv", tmp_path / "split.json",
            protocol="official-validation-test-v2",
        )


def test_dataset_partition_is_derived_from_metadata_path() -> None:
    assert dataset_partition(Path("/data/train/morpheme/01/sample.json")) == "train"
    assert dataset_partition(Path("/data/validation/morpheme/17/sample.json")) == "validation"
    with pytest.raises(ValueError, match="cannot determine"):
        dataset_partition(Path("/data/morpheme/sample.json"))
