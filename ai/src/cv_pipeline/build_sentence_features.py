"""Build immutable full-length sentence NPZs from raw JSON, verified tar.zst, or MP4.

Only explicitly requested splits are read. The annotation manifest is never edited.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tarfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np

from .aihub_openpose_adapter import frame_index, list_frame_files, parse_frame_document
from .build_sentence_manifest import sample_identity
from .canonical_schema import FEATURE_VERSION, SCHEMA_VERSION
from .preprocess import preprocess_sequence
from .sequence import (
    SENTENCE_PIPELINE_VERSION, TIME_POLICY, feature_path_for,
    feature_receipt, file_sha256, read_sentence_manifest,
)
from .sentence_runtime import write_json


def sentence_features(xy: np.ndarray, landmark_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(xy) < 1 or not np.any(landmark_mask):
        raise ValueError("sentence has no observed landmarks")
    processed = preprocess_sequence(xy, landmark_mask, target_frames=len(xy))
    return processed.features, np.ones(len(xy), dtype=bool)


def longest_missing_run(mask: np.ndarray) -> int:
    longest = current = 0
    for missing in ~mask.any(axis=1):
        current = current + 1 if missing else 0
        longest = max(longest, current)
    return longest


def parse_frames(frames: dict[int, bytes], duration: float) -> tuple:
    indices = sorted(frames)
    if indices != list(range(len(indices))) or not indices:
        raise ValueError("keypoint frame indices must be continuous from zero")
    fps = len(indices) / duration
    if not 8 <= fps <= 65:
        raise ValueError(f"abnormal effective fps={fps:.3f}; inspect annotation/frame timeline")
    xy, masks, digest = [], [], hashlib.sha256()
    for index in indices:
        raw = frames[index]
        digest.update(index.to_bytes(8, "big"))
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
        coords, _, mask = parse_frame_document(json.loads(raw))
        xy.append(coords)
        masks.append(mask)
    return np.stack(xy), np.stack(masks), np.arange(len(indices), dtype=np.float32) / fps, digest.hexdigest()


def save_feature(manifest: Path, record: dict, xy: np.ndarray, mask: np.ndarray, timestamps: np.ndarray,
                 source_sha256: str, settings: dict) -> None:
    if len(xy) > settings["max_frames"]:
        raise ValueError(f"{record['sample_id']}: exceeds --max-frames; inspect before changing the limit")
    # Target alignment is a train/loss preflight concern. Inference references
    # that cannot align must still be scored, not removed from final evaluation.
    observed = float(mask.any(axis=1).mean())
    missing_run = longest_missing_run(mask)
    if observed < settings["min_observed_fraction"] or missing_run > settings["max_missing_run"]:
        raise ValueError(f"{record['sample_id']}: detector gaps require QA (observed={observed}, gap={missing_run})")
    if len(timestamps) != len(xy) or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
        raise ValueError(f"{record['sample_id']}: invalid timestamps")
    features, time_mask = sentence_features(xy, mask)
    if features.dtype != np.float32 or not np.isfinite(features).all():
        raise ValueError("invalid sentence features")
    path = feature_path_for(manifest, record)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Final NPZ is published before its receipt. An interrupted half-pair is
    # rejected on resume rather than mistaken for a completed feature.
    partial = path.with_suffix(".npz.partial")
    with partial.open("xb") as handle:
        np.savez_compressed(handle, features=features, frame_mask=time_mask, landmark_mask=mask,
                            timestamp_sec=timestamps, schema_version=SCHEMA_VERSION, feature_version=FEATURE_VERSION)
    partial.replace(path)
    write_json(path.with_suffix(".meta.json"), {
        "sample_id": record["sample_id"], "frames": len(features), "feature_dim": 465,
        "feature_sha256": file_sha256(path), "source_sha256": source_sha256,
        "source_archive_sha256": record.get("source_archive_sha256"),
        "annotation_sha256": record["annotation_sha256"], "vocabulary_sha256": record["vocabulary_sha256"],
        "pipeline_version": SENTENCE_PIPELINE_VERSION, "time_policy": TIME_POLICY,
        "feature_source": "mediapipe" if record["source_type"] == "video" else "aihub_openpose",
        "schema_version": SCHEMA_VERSION, "feature_version": FEATURE_VERSION,
        "observed_frame_fraction": observed, "longest_missing_frame_run": missing_run,
        "effective_fps": len(features) / record["duration_sec"], "settings": settings,
    })


def archive_samples(path: Path, wanted: set[str], max_frames: int):
    """Stream one clip at a time; no JSON is extracted to the filesystem.

    GNU tar archives made by archive_sentence_keypoints.py group each clip's
    members together. Reappearing/non-contiguous clips are rejected explicitly.
    """
    process = subprocess.Popen(["zstd", "-dc", "--", str(path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    completed, current, frames = set(), None, {}
    try:
        with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
            for member in archive:
                name = PurePosixPath(member.name)
                if name.is_absolute() or ".." in name.parts or member.issym() or member.islnk():
                    raise ValueError(f"unsafe archive member: {name}")
                if member.isdir():
                    continue
                if not member.isfile() or not name.name.endswith("_keypoints.json"):
                    raise ValueError(f"unexpected archive member: {name}")
                sen, signer, angle = sample_identity(name.name)
                sample = f"NIA_SL_{sen}_{signer}_{angle}"
                if sample not in wanted:
                    continue
                if current != sample:
                    if current is not None:
                        completed.add(current)
                        yield current, frames
                    if sample in completed:
                        raise ValueError(f"archive clip is not contiguous: {sample}")
                    current, frames = sample, {}
                index = frame_index(Path(name.name))
                if index in frames or len(frames) >= max_frames or member.size > 10_000_000:
                    raise ValueError(f"duplicate/oversized keypoint data: {name}")
                handle = archive.extractfile(member)
                if handle is None:
                    raise ValueError(f"unreadable member: {name}")
                frames[index] = handle.read()
        # Drain the zstd stream so its final checksum/exit status is observed.
        while process.stdout.read(1024 * 1024):
            pass
        error = process.stderr.read().decode(errors="replace")
        if process.wait() != 0:
            raise ValueError(f"zstd decompression failed: {error}")
        if current is not None:
            completed.add(current)
            yield current, frames
        if wanted - completed:
            raise ValueError(f"archive is missing samples: {sorted(wanted - completed)[:5]}")
    finally:
        if process.poll() is None:
            process.terminate()
        process.wait()
        process.stdout.close()
        process.stderr.close()


def build_features(manifest: Path, *, splits: tuple[str, ...] = ("train", "val"), resume: bool = False,
                   max_frames: int = 18000, min_observed_fraction: float = 0.5, max_missing_run: int = 30,
                   include_oov: bool = False) -> dict:
    if max_frames < 1 or not 0 <= min_observed_fraction <= 1 or max_missing_run < 0:
        raise ValueError("invalid feature QA settings")
    settings = {"max_frames": max_frames, "min_observed_fraction": min_observed_fraction, "max_missing_run": max_missing_run}
    records = read_sentence_manifest(manifest)
    # Train/val OOV sentences cannot be used for loss. Test retains every raw
    # reference, including OOVs, for honest full-domain scoring.
    pending = [r for r in records if r["split"] in splits and (include_oov or r["split"] == "test" or r["in_vocabulary"])]
    missing = [r["sample_id"] for r in pending if not r.get("source_path") or not Path(r["source_path"]).exists()]
    if not pending or missing:
        raise ValueError(f"empty selection or missing sentence sources ({len(missing)}), e.g. {missing[:5]}; finish downloads/coverage audit")
    remaining, reused = [], 0
    for record in pending:
        path = feature_path_for(manifest, record)
        if path.exists() or path.with_suffix(".meta.json").exists():
            if not resume:
                raise FileExistsError(f"refusing overwrite: {path}; --resume verifies completed pairs")
            receipt = feature_receipt(manifest, record)
            if file_sha256(path) != receipt["feature_sha256"] or receipt["settings"] != settings:
                raise ValueError(f"existing feature content/settings differ: {path}")
            reused += 1
        else:
            remaining.append(record)
    archives = defaultdict(list)
    built = 0
    for record in remaining:
        source = Path(record["source_path"])
        if record["source_type"] == "aihub_tar_zst":
            archives[source].append(record)
            continue
        if record["source_type"] == "aihub_keypoint_dir":
            files = list_frame_files(source)
            if len(files) > max_frames:
                raise ValueError(f"{source}: too many frames")
            xy, mask, timestamps, source_hash = parse_frames({frame_index(p): p.read_bytes() for p in files}, record["duration_sec"])
        elif record["source_type"] == "video":
            from .extract_mediapipe import extract_video_timed
            xy, mask, timestamps = extract_video_timed(source, target_fps=30)
            if abs(float(timestamps[-1]) - record["duration_sec"]) > max(0.25, record["duration_sec"] * 0.1):
                raise ValueError(f"{source}: video/annotation duration mismatch")
            source_hash = file_sha256(source)
        else:
            raise ValueError(f"unsupported sentence source: {record['source_type']}")
        save_feature(manifest, record, xy, mask, timestamps, source_hash, settings)
        built += 1
    for archive, group in sorted(archives.items()):
        archive_hash = file_sha256(archive)
        if any(r.get("source_archive_sha256") != archive_hash for r in group):
            raise ValueError(f"archive differs from verified receipt: {archive}")
        by_id = {r["sample_id"]: r for r in group}
        for sample_id, frames in archive_samples(archive, set(by_id), max_frames):
            record = by_id[sample_id]
            xy, mask, timestamps, source_hash = parse_frames(frames, record["duration_sec"])
            save_feature(manifest, record, xy, mask, timestamps, source_hash, settings)
            built += 1
        print(json.dumps({"archive_complete": str(archive), "built": built}), flush=True)
    return {"built": built, "reused": reused, "splits": splits, "manifest_sha256": file_sha256(manifest),
            "manifest_unchanged": True, "settings": settings}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=["train", "val"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-frames", type=int, default=18000)
    parser.add_argument("--min-observed-fraction", type=float, default=0.5)
    parser.add_argument("--max-missing-run", type=int, default=30)
    parser.add_argument("--include-oov", action="store_true", help="also prepare full-domain val features; train loss still excludes OOV sentences")
    args = parser.parse_args()
    print(json.dumps(build_features(args.manifest, splits=tuple(args.splits), resume=args.resume,
                                   max_frames=args.max_frames, min_observed_fraction=args.min_observed_fraction,
                                   max_missing_run=args.max_missing_run, include_oov=args.include_oov)))


if __name__ == "__main__":
    main()
