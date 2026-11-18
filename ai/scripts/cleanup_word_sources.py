"""Remove authorized WORD sources after a verified 49-label run; retain REAL01/F and all SEN data.

The default is a dry run. The plan records content hashes of every retained file.
Deletion is restricted to explicit WORD directories, WORD archives and old WORD shards.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path

WORD_SAMPLE = re.compile(r"NIA_SL_WORD\d+_(REAL\d+)_(?:[DFLRU]_)*([DFLRU])(?:_|\.|$)")


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def keep_front(path: Path) -> bool:
    match = WORD_SAMPLE.search(path.name)
    return bool(match and match.groups() == ("REAL01", "F"))


def inventory(root: Path) -> tuple[list[Path], list[dict], Counter]:
    targets: list[Path] = []
    retained: list[dict] = []
    counts = Counter()
    for category, relative in (("keypoint_clips", "raw/keypoints-selected"),
                               ("videos", "raw/mp4-selected"), ("metadata", "raw/metadata")):
        base = root / relative
        if not base.is_dir():
            continue
        candidates = sorted(p for p in base.rglob("NIA_SL_WORD*")
                            if (p.is_dir() if category == "keypoint_clips" else p.is_file()))
        for path in candidates:
            if path.is_symlink() or not WORD_SAMPLE.search(path.name):
                raise ValueError(f"unexpected WORD source identity or symlink: {path}")
            if keep_front(path):
                counts[f"retained_{category}"] += 1
                files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
                for file in files:
                    if file.is_symlink():
                        raise ValueError(f"retained symlink: {file}")
                    retained.append({"path": str(file), "bytes": file.stat().st_size, "sha256": digest(file)})
            else:
                targets.append(path)
                counts[f"delete_{category}"] += 1
    # Explicit archive identity prevents sentence and CROWD archives from matching.
    for base in (root / "staging", root / "raw/d0-d1"):
        for path in sorted(base.rglob("*")):
            if path.is_file() and not path.is_symlink() and re.search(r"_real_word_(keypoint|morpheme|video)\.zip(?:\..*)?$", path.name):
                if "WORD" not in path.parts:
                    raise ValueError(f"WORD archive outside expected WORD path: {path}")
                targets.append(path)
                counts["delete_archives"] += 1
    for name in ("common2d-e0-t30", "common2d-e0-t30-v2", "common2d-t45-v2"):
        path = root / "derived" / name
        if path.is_dir():
            targets.append(path)
            counts["delete_old_shard_sets"] += 1
    return targets, retained, counts


def verify_model(artifact: Path) -> None:
    import torch
    checkpoint = torch.load(artifact / "runs/bilstm-t45-seed42/best.pt", map_location="cpu", weights_only=False)
    if (len(checkpoint["labels"]["label_to_id"]) != 49
            or checkpoint["labels"]["split_version"] != "aihub-official-validation-test-v2"
            or checkpoint["fine_tuning"]["init_checkpoint"] is not None):
        raise ValueError("expected a fresh, official-split 49-label checkpoint")
    metadata = json.loads((artifact / "features/metadata.json").read_text())
    if any(checkpoint["labels"].get(key) != metadata.get(key) for key in (
            "label_to_id", "manifest_sha256", "semantic_exclusions_sha256")):
        raise ValueError("checkpoint differs from the preserved semantic-49 data")
    checkpoint_hash = digest(artifact / "runs/bilstm-t45-seed42/best.pt")
    for split in ("val", "test"):
        metrics = json.loads((artifact / "runs/bilstm-t45-seed42" / split / "metrics.json").read_text())
        if (metrics["samples"] != 630 or not 0 <= metrics["macro_f1"] <= 1
                or metrics.get("checkpoint_sha256") != checkpoint_hash):
            raise ValueError(f"invalid final {split} evaluation")
    for split in ("train", "val", "test"):
        if not list((artifact / "features" / split).glob("*-shard-*.npz")):
            raise ValueError(f"49-class reproduction shards missing: {split}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    root = args.data_root.resolve()
    if root != Path('/home/modeep/aaa/sms-data'):
        raise ValueError("this task authorizes only /home/modeep/aaa/sms-data")
    artifact = args.artifact.resolve()
    targets, retained, counts = inventory(root)
    for target in targets:
        if not target.is_relative_to(root) or target.is_symlink() or "sentence" in str(target).lower() or "SEN" in target.parts:
            raise ValueError(f"unsafe deletion target: {target}")
    total = allocated = files_count = 0
    for target in targets:
        files = (p for p in target.rglob("*") if p.is_file()) if target.is_dir() else [target]
        for path in files:
            stat = path.stat()
            total += stat.st_size
            allocated += stat.st_blocks * 512
            files_count += 1
    artifact.mkdir(parents=True, exist_ok=True)
    plan = {"mode": "execute" if args.execute else "dry-run", "counts": dict(counts),
            "delete_files": files_count, "delete_logical_bytes": total, "delete_allocated_bytes": allocated,
            "targets": [str(p) for p in targets], "retained_files": len(retained)}
    plan_path = artifact / ("cleanup-execution.json" if args.execute else "cleanup-plan.json")
    if plan_path.exists():
        raise FileExistsError(plan_path)
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    keep_path = artifact / ("retained-files.execution.csv" if args.execute else "retained-files.csv")
    with keep_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader(); writer.writerows(retained)
    print(json.dumps({k: v for k, v in plan.items() if k != "targets"}, ensure_ascii=False), flush=True)
    if not args.execute:
        return
    verify_model(artifact)
    before_free = shutil.disk_usage(root).free
    removed = 0
    journal = artifact / "cleanup-journal.jsonl"
    with journal.open("a", encoding="utf-8") as log:
        for target in targets:
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
            removed += 1
            log.write(json.dumps({"removed": str(target)}, ensure_ascii=False) + "\n")
            if removed % 5000 == 0:
                log.flush()
    for record in retained:
        path = Path(record["path"])
        if not path.is_file() or path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
            raise RuntimeError(f"retained file changed: {path}")
    result = {**plan, "completed": True, "removed_targets": removed,
              "retained_hashes_verified": len(retained), "free_before_bytes": before_free,
              "free_after_bytes": shutil.disk_usage(root).free}
    plan_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "targets"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
