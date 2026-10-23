"""Join REAL/SEN annotations to whole-sentence sources without removing OOV tokens."""
from __future__ import annotations

import argparse
import json
import math
import re
import os
import unicodedata
from collections import Counter
from pathlib import Path

from .canonical_schema import FEATURE_VERSION, SCHEMA_VERSION
from .sequence import (SENTENCE_PIPELINE_VERSION, TIME_POLICY, file_sha256,
                       read_gloss_vocabulary, vocabulary_digest)

SAMPLE_RE = re.compile(r"(SEN\d+)_(REAL\d+)_(?:[DFLRU]_)*([DFLRU])(?:_|\.|$)")
SPLIT_VERSION = "aihub-sentence-official-test-v1"


def sample_identity(name: str) -> tuple[str, str, str]:
    match = SAMPLE_RE.search(name)
    if not match:
        raise ValueError(f"invalid sentence identity: {name}")
    return match.groups()


def official_split(signer: str, path: Path) -> str:
    partition = "validation" if "validation" in path.parts else "train" if "train" in path.parts else None
    if signer in ("REAL17", "REAL18") and partition == "validation":
        return "test"
    if signer in {f"REAL{i:02}" for i in range(1, 17)} and partition == "train":
        return "val" if signer in ("REAL06", "REAL08") else "train"
    raise ValueError(f"sentence signer/partition mismatch: {signer}, {path}")


def index_sources(root: Path | None, *, videos: bool = False) -> dict[str, Path]:
    result = {}
    if root is None:
        return result
    if not root.is_dir():
        raise FileNotFoundError(root)
    def candidates():
        if videos:
            yield from root.rglob("NIA_SL_SEN*.mp4")
            return
        for directory, children, _ in os.walk(root):
            matches = [name for name in children if name.startswith("NIA_SL_SEN")]
            for name in matches:
                yield Path(directory) / name
            # Matching clip directories contain millions of frame JSONs; their
            # names suffice for this index. Do not traverse the frame files.
            children[:] = [name for name in children if name not in matches]

    for path in candidates():
        if (videos and not path.is_file()) or (not videos and not path.is_dir()):
            continue
        sen, signer, angle = sample_identity(path.name)
        key = f"NIA_SL_{sen}_{signer}_{angle}"
        if key in result:
            raise ValueError(f"duplicate sentence source: {key}")
        result[key] = path.resolve()
    return result


def build_manifest(metadata_root: Path, vocabulary: Path, output: Path, *,
                   keypoint_root: Path | None = None, video_root: Path | None = None,
                   archive_root: Path | None = None, extraction_reports: Path | None = None,
                   angles: tuple[str, ...] = ("F",), available_only: bool = False) -> dict:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite sentence manifest: {output}")
    gloss_to_id, _ = read_gloss_vocabulary(vocabulary)
    if not metadata_root.is_dir():
        raise FileNotFoundError(metadata_root)
    keypoints = index_sources(keypoint_root)
    videos = index_sources(video_root, videos=True)
    archives = {}
    if archive_root:
        if not extraction_reports:
            raise ValueError("--archive-root requires --extraction-reports")
        for receipt_path in sorted(archive_root.glob("REAL*.verified.json")):
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            signer = receipt["signer"]
            archive = archive_root / f"{signer}.tar.zst"
            report = extraction_reports / f"sentence-{signer.lower()}-all-angles-extraction.json"
            if not receipt.get("verified") or not archive.is_file() or file_sha256(report) != receipt["extraction_report_sha256"]:
                raise ValueError(f"invalid archive/extraction receipt: {receipt_path}")
            selection = json.loads(report.read_text(encoding="utf-8"))
            if not selection.get("extraction_complete"):
                raise ValueError(f"incomplete extraction report: {report}")
            for sample in selection["samples"]:
                if sample in archives:
                    raise ValueError(f"duplicate archive sample: {sample}")
                archives[sample] = (archive.resolve(), receipt["archive_sha256"])
    records, rejected, seen = [], [], set()
    for path in sorted(metadata_root.rglob("*_morpheme.json")):
        try:
            sen, signer, angle = sample_identity(path.name)
            if angle not in angles:
                continue
            split = official_split(signer, path)
            sample_id = f"NIA_SL_{sen}_{signer}_{angle}"
            if sample_id in seen:
                raise RuntimeError(f"duplicate normalized sentence sample: {sample_id}")
            seen.add(sample_id)
            doc = json.loads(path.read_text(encoding="utf-8"))
            duration = float(doc["metaData"]["duration"])
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError("invalid duration")
            glosses = []
            for entry in sorted(doc["data"], key=lambda e: float(e["start"])):
                start, end = float(entry["start"]), float(entry["end"])
                if not (0 <= start < end <= duration + 0.001):
                    raise ValueError("annotation timestamp outside duration")
                attrs = entry["attributes"]
                if len(attrs) != 1 or not isinstance(attrs[0].get("name"), str):
                    raise ValueError("expected one gloss per annotation interval")
                gloss = unicodedata.normalize("NFC", attrs[0]["name"].strip())
                if not gloss:
                    raise ValueError("empty gloss token")
                glosses.append(gloss)
            if not glosses:
                raise ValueError("empty sentence target")
            source = keypoints.get(sample_id) or (archives[sample_id][0] if sample_id in archives else None) or videos.get(sample_id)
            oov = sorted(set(glosses) - set(gloss_to_id))
            records.append({
                "sample_id": sample_id, "sentence_id": sen, "signer_id": signer,
                "split": split, "angle": angle, "utterance_group": f"{sen}_{signer}",
                "features_path": f"features/{sample_id}.npz", "glosses": glosses,
                "in_vocabulary": not oov, "oov_glosses": oov,
                "source_path": str(source) if source else None,
                "source_type": "aihub_keypoint_dir" if sample_id in keypoints else "aihub_tar_zst" if sample_id in archives else "video" if source else None,
                "source_archive_sha256": archives[sample_id][1] if sample_id in archives and sample_id not in keypoints else None,
                "morpheme_path": str(path.resolve()), "annotation_sha256": file_sha256(path),
                "duration_sec": duration, "split_version": SPLIT_VERSION,
                "schema_version": SCHEMA_VERSION, "feature_version": FEATURE_VERSION,
                "vocabulary_sha256": vocabulary_digest(gloss_to_id),
                "pipeline_version": SENTENCE_PIPELINE_VERSION, "time_policy": TIME_POLICY,
            })
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            rejected.append({"path": str(path), "reason": str(exc)})
    if not records:
        raise ValueError("no valid sentence annotations")
    groups = {}
    for record in records:
        target = groups.setdefault(record["utterance_group"], record["glosses"])
        if target != record["glosses"]:
            raise ValueError(f"different gloss targets across camera angles: {record['utterance_group']}")
    missing_records = [r for r in records if r["source_path"] is None]
    if available_only:
        records = [r for r in records if r["source_path"] is not None]
    if not records:
        raise ValueError("no source-backed annotations; finish downloads and supply matching source paths")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    report = {
        "samples": len(records), "vocabulary_size": len(gloss_to_id),
        "vocabulary_file_sha256": file_sha256(vocabulary), "manifest_sha256": file_sha256(output),
        "split_counts": dict(Counter(r["split"] for r in records)),
        "in_vocabulary_counts": dict(Counter(r["split"] for r in records if r["in_vocabulary"])),
        "missing_sources": len(missing_records), "available_only": available_only,
        "missing_source_samples": [r["sample_id"] for r in missing_records],
        "rejected_count": len(rejected), "rejected": rejected,
    }
    output.with_suffix(".report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-root", type=Path, required=True)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--keypoint-root", type=Path)
    parser.add_argument("--video-root", type=Path)
    parser.add_argument("--archive-root", type=Path, help="verified REALxx.tar.zst archive directory")
    parser.add_argument("--extraction-reports", type=Path, help="directory of sentence-realxx-all-angles-extraction.json")
    parser.add_argument("--available-only", action="store_true", help="explicitly restrict to source-backed samples; coverage loss is reported")
    parser.add_argument("--angles", nargs="+", choices=tuple("DFLRU"), default=["F"])
    args = parser.parse_args()
    report = build_manifest(args.metadata_root, args.vocabulary, args.output, keypoint_root=args.keypoint_root,
                            video_root=args.video_root, archive_root=args.archive_root,
                            extraction_reports=args.extraction_reports, angles=tuple(args.angles), available_only=args.available_only)
    print(json.dumps({k: v for k, v in report.items() if k not in ("rejected", "missing_source_samples")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
