from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


SPLIT_VERSION_V1 = "real18-signer-12-3-3-v1"
SPLIT_VERSION_V2 = "aihub-official-validation-test-v2"
# Backwards-compatible name for callers that still import the original protocol.
SPLIT_VERSION = SPLIT_VERSION_V1
FIXED_SPLIT_V1 = {
    "test": ("REAL05", "REAL13", "REAL14"),
    "val": ("REAL06", "REAL08", "REAL10"),
    "train": (
        "REAL01", "REAL02", "REAL03", "REAL04", "REAL07", "REAL09",
        "REAL11", "REAL12", "REAL15", "REAL16", "REAL17", "REAL18",
    ),
}
FIXED_SPLIT_V2 = {
    "val": ("REAL06", "REAL08"),
    "test": ("REAL17", "REAL18"),
    "train": tuple(
        f"REAL{index:02d}" for index in range(1, 17) if index not in (6, 8)
    ),
}


def _assignment(signers: list[str], train_count: int, val_count: int, test_count: int, seed: int) -> dict[str, str]:
    if (train_count, val_count, test_count) == (12, 3, 3) and set(signers) == {
        f"REAL{index:02d}" for index in range(1, 19)
    }:
        return {signer: split for split, members in FIXED_SPLIT_V1.items() for signer in members}
    if len(signers) != train_count + val_count + test_count:
        raise ValueError("signer counts do not cover the manifest")
    shuffled = signers.copy()
    random.Random(seed).shuffle(shuffled)
    assignment = {signer: "test" for signer in shuffled[:test_count]}
    assignment.update({signer: "val" for signer in shuffled[test_count : test_count + val_count]})
    assignment.update({signer: "train" for signer in shuffled[test_count + val_count :]})
    return assignment


def split_manifest(
    input_path: Path,
    output_path: Path,
    split_output: Path,
    train_signers: int = 12,
    val_signers: int = 3,
    test_signers: int = 3,
    seed: int = 42,
    protocol: str = "legacy-v1",
) -> dict[str, object]:
    with input_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("manifest is empty")
    required = {"sample_id", "utterance_group", "label", "word_id", "signer_id", "angle", "feature_source", "keypoint_dir", "morpheme_path"}
    if protocol == "official-validation-test-v2":
        required.add("dataset_partition")
    if not required.issubset(rows[0]):
        raise ValueError(f"manifest missing columns: {sorted(required-set(rows[0]))}")
    signers = sorted({row["signer_id"] for row in rows})
    if protocol == "official-validation-test-v2":
        expected = {f"REAL{index:02d}" for index in range(1, 19)}
        if set(signers) != expected:
            raise ValueError(f"v2 requires REAL01..REAL18, got {signers}")
        assignment = {signer: split for split, members in FIXED_SPLIT_V2.items() for signer in members}
        split_version = SPLIT_VERSION_V2
    elif protocol == "legacy-v1":
        assignment = _assignment(signers, train_signers, val_signers, test_signers, seed)
        split_version = SPLIT_VERSION_V1
    else:
        raise ValueError(f"unsupported split protocol: {protocol}")
    for row in rows:
        row["split"] = assignment[row["signer_id"]]
        row["split_version"] = split_version

    if protocol == "official-validation-test-v2":
        invalid_partitions = sorted({row["dataset_partition"] for row in rows} - {"train", "validation"})
        if invalid_partitions:
            raise ValueError(f"unsupported dataset partitions: {invalid_partitions}")
        for row in rows:
            expected_partition = "validation" if row["split"] == "test" else "train"
            if row["dataset_partition"] != expected_partition:
                raise ValueError(
                    f"{row['sample_id']}: {row['split']} must come from {expected_partition}, "
                    f"got {row['dataset_partition']}"
                )

    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate sample_id")
    for row in rows:
        for field in ("word_id", "angle", "feature_source"):
            if not row[field]:
                raise ValueError(f"{row['sample_id']}: missing {field}")
        for field in ("keypoint_dir", "morpheme_path"):
            if not Path(row[field]).exists():
                raise ValueError(f"{row['sample_id']}: missing path {row[field]}")

    signer_sets = {split: {row["signer_id"] for row in rows if row["split"] == split} for split in ("train", "val", "test")}
    group_sets = {split: {row["utterance_group"] for row in rows if row["split"] == split} for split in ("train", "val", "test")}
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        if signer_sets[first] & signer_sets[second]:
            raise ValueError(f"signer leakage between {first} and {second}")
        if group_sets[first] & group_sets[second]:
            raise ValueError(f"utterance_group leakage between {first} and {second}")
    all_labels = {row["label"] for row in rows}
    missing_by_split = {
        split: sorted(all_labels - {row["label"] for row in rows if row["split"] == split})
        for split in ("train", "val", "test")
    }
    if any(missing_by_split.values()):
        raise ValueError(f"class coverage failure: {missing_by_split}")
    all_angles = {row["angle"] for row in rows}
    missing_angles = {
        split: sorted(all_angles - {row["angle"] for row in rows if row["split"] == split})
        for split in ("train", "val", "test")
    }
    if any(missing_angles.values()):
        raise ValueError(f"angle coverage failure: {missing_angles}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    split_document = {
        "split_version": split_version,
        "protocol": protocol,
        "seed": seed,
        "train": sorted(signer_sets["train"]),
        "val": sorted(signer_sets["val"]),
        "test": sorted(signer_sets["test"]),
    }
    split_output.parent.mkdir(parents=True, exist_ok=True)
    split_output.write_text(json.dumps(split_document, ensure_ascii=False, indent=2), encoding="utf-8")
    summary: dict[str, object] = {
        **split_document,
        "sample_counts": dict(sorted(Counter(row["split"] for row in rows).items())),
        "label_counts": {
            split: dict(sorted(Counter(row["label"] for row in rows if row["split"] == split).items()))
            for split in ("train", "val", "test")
        },
        "signer_overlap": 0,
        "utterance_group_overlap": 0,
        "missing_classes": missing_by_split,
        "missing_angles": missing_angles,
        "partition_counts": dict(sorted(Counter(row.get("dataset_partition", "") for row in rows).items())),
    }
    output_path.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Create signer/group-disjoint train/val/test splits")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train-signers", type=int, default=12)
    parser.add_argument("--val-signers", type=int, default=3)
    parser.add_argument("--test-signers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-output", type=Path, required=True)
    parser.add_argument(
        "--protocol", choices=("legacy-v1", "official-validation-test-v2"), default="legacy-v1"
    )
    arguments = parser.parse_args()
    summary = split_manifest(
        arguments.input, arguments.output, arguments.split_output,
        arguments.train_signers, arguments.val_signers, arguments.test_signers, arguments.seed,
        arguments.protocol,
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
