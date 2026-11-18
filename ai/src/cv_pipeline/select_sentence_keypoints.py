"""Select complete sentences and requested camera views directly from a ZIP.

Uses only the standard library. The default is a dry run; --extract writes JSONs.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import unicodedata
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import BadZipFile, ZipFile

IDENTITY = r"NIA_SL_(SEN\d+)_(REAL\d+)_(?:[DFLRU]_)*([DFLRU])"
ANNOTATION = re.compile(IDENTITY + r"_morpheme\.json$")
FRAME = re.compile(IDENTITY + r"_(\d+)_keypoints\.json$")
AMBIGUOUS = {"눈", "팔", "찔리다"}
EXCLUDED = {"다리"}


def read_labels(paths: list[Path]) -> set[str]:
    labels = {
        unicodedata.normalize("NFC", line.strip())
        for path in paths
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    }
    if not labels:
        raise ValueError("empty vocabulary")
    return labels - EXCLUDED


def select_annotations(root: Path, labels: set[str], signers: set[str],
                       reviewed: set[str], angles: tuple[str, ...] = ("F",)) -> tuple[dict, dict]:
    if not root.is_dir():
        raise FileNotFoundError(root)
    selected, rejected, seen = {}, {}, set()
    for path in sorted(root.rglob("*_morpheme.json")):
        match = ANNOTATION.fullmatch(path.name)
        if not match or match[2] not in signers or match[3] not in angles:
            continue
        sen, signer, angle = match.groups()
        sample_id = f"NIA_SL_{sen}_{signer}_{angle}"
        if sample_id in seen:
            raise ValueError(f"duplicate normalized annotation: {sample_id}")
        seen.add(sample_id)
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            duration = float(doc["metaData"]["duration"])
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError("invalid duration")
            glosses = []
            for item in sorted(doc["data"], key=lambda x: float(x["start"])):
                if not 0 <= float(item["start"]) < float(item["end"]) <= duration + .001:
                    raise ValueError("invalid annotation times")
                if len(item["attributes"]) != 1:
                    raise ValueError("expected one gloss per interval")
                label = item["attributes"][0]["name"]
                if not isinstance(label, str) or not label.strip():
                    raise ValueError("empty/non-string gloss")
                glosses.append(unicodedata.normalize("NFC", label.strip()))
            if not glosses:
                raise ValueError("empty sentence")
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            rejected[sample_id] = {"reason": "invalid_annotation", "detail": str(exc)}
            continue
        tokens = set(glosses)
        if tokens & EXCLUDED:
            rejected[sample_id] = {"reason": "excluded_label", "labels": sorted(tokens & EXCLUDED)}
        elif tokens - labels:
            rejected[sample_id] = {"reason": "oov", "labels": sorted(tokens - labels)}
        elif tokens & AMBIGUOUS and sample_id not in reviewed:
            rejected[sample_id] = {"reason": "semantic_review_required", "labels": sorted(tokens & AMBIGUOUS)}
        else:
            selected[sample_id] = {"glosses": glosses, "duration_sec": duration,
                                   "morpheme_path": str(path.resolve())}
    if not seen:
        raise ValueError(f"no requested-view annotations for ZIP signers {sorted(signers)}")
    return selected, rejected


def crc32(path: Path) -> int:
    value = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value = zlib.crc32(chunk, value)
    return value


def run(zip_path: Path, metadata_root: Path, label_paths: list[Path], output_root: Path,
        *, extract: bool = False, reviewed: set[str] | None = None,
        reserve_gb: float = 10, angles: tuple[str, ...] = ("F",)) -> dict:
    if not math.isfinite(reserve_gb) or reserve_gb < 0:
        raise ValueError("reserve-gb must be finite and nonnegative")
    if not angles or set(angles) - set("DFLRU") or len(set(angles)) != len(angles):
        raise ValueError("angles must be distinct D/F/L/R/U values")
    labels = read_labels(label_paths)
    with ZipFile(zip_path) as archive:
        # A single central-directory scan; no decompression during dry run.
        frames = defaultdict(dict)
        for info in archive.infolist():
            match = FRAME.fullmatch(info.filename.rsplit("/", 1)[-1])
            if not match or match[3] not in angles or info.is_dir():
                continue
            sen, signer, angle, index = match.groups()
            sample_id = f"NIA_SL_{sen}_{signer}_{angle}"
            number = int(index)
            if number in frames[sample_id]:
                raise ValueError(f"duplicate frame: {sample_id}/{index}")
            frames[sample_id][number] = info
        if not frames:
            raise ValueError("ZIP contains no REAL/SEN keypoint frames for requested views")
        signers = {sample.split("_")[3] for sample in frames}
        available_angles = {sample.split("_")[-1] for sample in frames}
        selected, rejected = select_annotations(metadata_root, labels, signers, reviewed or set(), angles)
        missing = sorted(set(selected) - frames.keys())
        incomplete = []
        for sample_id in selected.keys() & frames.keys():
            indices = frames[sample_id]
            if min(indices) != 0 or max(indices) + 1 != len(indices):
                incomplete.append(sample_id)
        # Keep raw source anomalies out of the initial training subset. Do not
        # collapse gaps, fabricate frames, or silently shorten a sentence.
        for sample_id in missing:
            rejected[sample_id] = {"reason": "missing_keypoint_clip"}
            del selected[sample_id]
        for sample_id in incomplete:
            indices = frames[sample_id]
            rejected[sample_id] = {
                "reason": "frame_index_gap", "first_index": min(indices),
                "last_index": max(indices), "available_frames": len(indices),
            }
            del selected[sample_id]
        members = [(sample_id, number, info) for sample_id in sorted(selected)
                   for number, info in sorted(frames.get(sample_id, {}).items())]
        allocated = sum((info.file_size + 4095) // 4096 * 4096 for _, _, info in members)
        probe = output_root.resolve()
        while not probe.exists():
            probe = probe.parent
        free = shutil.disk_usage(probe).free
        required = allocated + int(reserve_gb * 1e9)
        report = {
            "mode": "extract" if extract else "dry-run",
            "zip": str(zip_path.resolve()), "output_root": str(output_root.resolve()),
            "allowed_labels": sorted(labels), "allowed_label_count": len(labels),
            "excluded_labels": sorted(EXCLUDED), "review_required_labels": sorted(AMBIGUOUS),
            "zip_signers": sorted(signers), "angles": list(angles),
            "angle": angles[0] if len(angles) == 1 else "multiple",
            "missing_requested_angles": sorted(set(angles) - available_angles),
            "selected_angle_counts": dict(Counter(sample.split("_")[-1] for sample in selected)),
            "selected_clips": len(selected),
            "selected_utterance_groups": len({sample.rsplit("_", 1)[0] for sample in selected}),
            "selected_multi_gloss_clips": sum(len(r["glosses"]) >= 2 for r in selected.values()),
            "selected_frames": len(members),
            "selected_bytes": sum(info.file_size for _, _, info in members),
            "selected_allocated_bytes": allocated,
            "free_bytes": free, "reserved_free_bytes": int(reserve_gb * 1e9),
            "space_ok": free >= required,
            "missing_clips": missing, "incomplete_clips": sorted(incomplete),
            "rejection_counts": dict(Counter(r["reason"] for r in rejected.values())),
            "rejected": rejected, "samples": selected,
            "written_frames": 0, "verified_existing_frames": 0,
            "note": "Missing clips and noncontinuous frame indices are excluded and logged. Dry-run checks ZIP index only. Extraction reads selected members and verifies ZIP CRC. No ZIP is deleted.",
        }
        report["ready"] = bool(selected) and report["space_ok"] and not report["missing_requested_angles"]
        if not extract or not report["ready"]:
            return report
        output_root.mkdir(parents=True, exist_ok=True)
        root = output_root.resolve()
        for sample_id, number, info in members:
            directory = root / sample_id.split("_")[3] / sample_id
            if not directory.resolve().is_relative_to(root):
                raise ValueError(f"output directory escapes root: {directory}")
            directory.mkdir(parents=True, exist_ok=True)
            destination = directory / f"{sample_id}_{number:012d}_keypoints.json"
            if destination.is_symlink():
                raise ValueError(f"refusing symlink: {destination}")
            if destination.exists():
                if destination.stat().st_size != info.file_size or crc32(destination) != info.CRC:
                    raise ValueError(f"existing frame differs; refusing overwrite: {destination}")
                report["verified_existing_frames"] += 1
                continue
            partial = destination.with_suffix(".json.partial")
            created = False
            try:
                with partial.open("xb") as dst:
                    created = True
                    with archive.open(info) as src:
                        shutil.copyfileobj(src, dst)
                # Reading through EOF verifies the ZIP member CRC.
                partial.rename(destination)
            except BaseException:
                if created and partial.is_file() and not partial.is_symlink():
                    partial.unlink()
                raise
            report["written_frames"] += 1
        report["extraction_complete"] = True
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--metadata-root", type=Path, required=True)
    parser.add_argument("--labels", type=Path, nargs="+", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--reviewed-samples", type=Path, help="One canonical sample ID per line; confirms all ambiguous glosses in that sample")
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument("--angles", nargs="+", choices=tuple("DFLRU"), default=["F"])
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()
    reviewed = {s.strip() for s in args.reviewed_samples.read_text().splitlines() if s.strip()} if args.reviewed_samples else set()
    try:
        report = run(args.zip, args.metadata_root, args.labels, args.output_root,
                     extract=args.extract, reviewed=reviewed, reserve_gb=args.reserve_gb, angles=tuple(args.angles))
    except (BadZipFile, OSError) as exc:
        raise SystemExit(
            f'Extraction failed: {exc}\nZIP retained. Check disk space and archive integrity before retrying.'
        ) from None
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("samples", "rejected", "allowed_labels")}, ensure_ascii=False, indent=2))
    if not report["ready"]:
        raise SystemExit("Selection is empty, incomplete, or exceeds available disk space; inspect report.")


if __name__ == "__main__":
    main()
