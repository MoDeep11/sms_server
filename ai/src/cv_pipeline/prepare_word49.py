"""Prepare the audited 49-gloss baseline from deterministic, cached per-clip features."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .dataset import NPZShardDataset
from .split_manifest import split_manifest

EXCLUSIONS = {
    "WORD0005": "눈: 내리는 눈(雪)",
    "WORD1599": "다리: 건너는 다리(橋)",
    "WORD2553": "찔리다: 양심에 찔리다 계열",
    "WORD2639": "팔: 숫자 8",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(manifest: Path, cached_features: Path, labels: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite baseline data: {output}")
    original_labels = [s.strip() for s in labels.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    if len(original_labels) != 50 or len(set(original_labels)) != 50:
        raise ValueError("expected original 50-label vocabulary")
    vocabulary = [label for label in original_labels if label != "다리"]
    if len(vocabulary) != 49:
        raise ValueError("expected exactly one unsupported 다리 label")
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        original = list(csv.DictReader(handle))
    rows = [r for r in original if r["word_id"] not in EXCLUSIONS]
    if {r["label"] for r in rows} != set(vocabulary):
        raise ValueError("semantic manifest/vocabulary coverage mismatch")
    if len({r["sample_id"] for r in original}) != len(original):
        raise ValueError("duplicate source sample IDs")
    output.mkdir(parents=True)
    label_path = output / "word49-labels.txt"
    label_path.write_text("\n".join(vocabulary) + "\n", encoding="utf-8")
    exclusions = output / "semantic-exclusions.json"
    exclusions.write_text(json.dumps(EXCLUSIONS, ensure_ascii=False, indent=2), encoding="utf-8")
    filtered = output / "real49.semantic.csv"
    with filtered.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(original[0]))
        writer.writeheader()
        writer.writerows(rows)
    split_path = output / "real49.official-test-v2.csv"
    split_report = split_manifest(filtered, split_path, output / "split.json", protocol="official-validation-test-v2")
    with split_path.open(encoding="utf-8-sig", newline="") as handle:
        assigned = {r["sample_id"]: r for r in csv.DictReader(handle)}
    old_metadata = json.loads((cached_features / "metadata.json").read_text())
    if old_metadata["label_to_id"] != {label: i for i, label in enumerate(original_labels)}:
        raise ValueError("cached features have a different label map")
    old_ids = {i: label for label, i in old_metadata["label_to_id"].items()}
    label_to_id = {label: i for i, label in enumerate(vocabulary)}
    parts: dict[str, list[np.ndarray]] = {}
    seen = set()
    source_hashes = {}
    scalar_fields = {"schema_version", "feature_version", "target_frames", "feature_dim", "split_version"}
    for split in ("train", "val", "test"):
        NPZShardDataset(cached_features, split)
        for path in sorted((cached_features / split).glob("*-shard-*.npz")):
            source_hashes[str(path.resolve())] = sha256(path)
            with np.load(path, allow_pickle=False) as archive:
                data = {key: archive[key] for key in archive.files if key not in scalar_fields}
            for i, sample in enumerate(data["sample_ids"]):
                sample = str(sample)
                if sample in seen:
                    raise ValueError(f"duplicate cached sample: {sample}")
                seen.add(sample)
                if sample not in assigned:
                    if str(data["word_ids"][i]) not in EXCLUSIONS:
                        raise ValueError(f"unexpected cached sample: {sample}")
                    continue
                row = assigned[sample]
                for field, key in (("word_id", "word_ids"), ("signer_id", "signer_ids"), ("angle", "angles")):
                    if str(data[key][i]) != row[field]:
                        raise ValueError(f"cached {field} differs: {sample}")
                if old_ids[int(data["labels"][i])] != row["label"]:
                    raise ValueError(f"cached label differs: {sample}")
                for key, values in data.items():
                    value = np.asarray(label_to_id[row["label"]], dtype=np.int64) if key == "labels" else values[i]
                    parts.setdefault(key, []).append(value)
    missing = set(assigned) - seen
    if missing:
        raise ValueError(f"missing cached features: {sorted(missing)[:5]}")
    arrays = {key: np.stack(values) for key, values in parts.items()}
    if not np.isfinite(arrays["features"]).all():
        raise ValueError("non-finite cached features")
    metadata = {
        **old_metadata, "label_to_id": label_to_id, "split_version": "aihub-official-validation-test-v2",
        "semantic_version": "word49-semantic-v1", "manifest_sha256": sha256(split_path),
        "semantic_exclusions_sha256": sha256(exclusions), "label_file_sha256": sha256(label_path),
        "train_signers": split_report["train"],
        "validation_signers": split_report["val"],
        "test_signers": split_report["test"],
        "feature_origin": "unchanged per-clip deterministic features; semantic filtering and signer reassignment only",
        "cached_source_metadata_sha256": sha256(cached_features / "metadata.json"),
    }
    feature_root = output / "features"
    feature_root.mkdir()
    for filename in ("metadata.json", "labels.json"):
        (feature_root / filename).write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    counts = {}
    for split in ("train", "val", "test"):
        indices = np.asarray([i for i, sample in enumerate(arrays["sample_ids"]) if assigned[str(sample)]["split"] == split])
        target = feature_root / split
        target.mkdir()
        for part, start in enumerate(range(0, len(indices), 512)):
            selected = indices[start:start + 512]
            values = {key: value[selected] for key, value in arrays.items()}
            values.update({key: np.asarray(metadata[key]) for key in scalar_fields})
            np.savez_compressed(target / f"part-shard-{part:05d}.npz", **values)
        dataset = NPZShardDataset(feature_root, split)
        if len(dataset.class_counts) != 49:
            raise ValueError(f"class coverage failure: {split}")
        counts[split] = dataset.sample_count
    report = {
        "original_samples": len(original), "semantic_samples": len(rows),
        "excluded_samples": len(original) - len(rows), "labels": len(vocabulary),
        "split_counts": counts, "source_shard_sha256": source_hashes,
        "manifest_sha256": metadata["manifest_sha256"], "excluded_word_ids": EXCLUSIONS,
        "feature_dim": metadata["feature_dim"], "target_frames": metadata["target_frames"],
        "nan_or_inf": 0, "initialization": "new random weights required; no legacy checkpoint transfer",
    }
    (output / "preparation-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cached-features", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.manifest, args.cached_features, args.labels, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
