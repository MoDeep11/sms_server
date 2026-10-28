"""Plan exact training videos and extract only matching MP4s from AI Hub ZIPs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import stat
import zlib
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

SAMPLE = re.compile(r"NIA_SL_SEN\d{4}_REAL01_F")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise FileExistsError(f"기존 기록은 덮어쓰지 않습니다: {path}")
    if not path.exists():
        with path.open("x", encoding="utf-8") as handle:
            handle.write(text)


def make_selection(manifest: Path) -> dict:
    values = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = [row for row in values if row["split"] == "train" and row["signer_id"] == "REAL01" and row["angle"] == "F"]
    if not selected or len({row["sample_id"] for row in selected}) != len(selected):
        raise ValueError("학습 목록이 비어 있거나 sample ID가 중복됩니다.")
    if not all(SAMPLE.fullmatch(row["sample_id"]) for row in selected):
        raise ValueError("REAL01 정면 문장 sample ID 형식이 다릅니다.")
    return {"version": "real01-training-front-v1", "source_manifest": str(manifest.resolve()),
            "source_manifest_sha256": sha(manifest), "signer": "REAL01", "split": "train", "angle": "F",
            "count": len(selected), "samples": [{"sample_id": row["sample_id"],
                "filename": row["sample_id"] + ".mp4", "sentence_id": row["sentence_id"],
                "glosses": row["glosses"], "annotation_duration_sec": row["duration_sec"]}
                for row in sorted(selected, key=lambda row: row["sample_id"])]}


def crc(path: Path) -> int:
    value = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value = zlib.crc32(chunk, value)
    return value & 0xffffffff


def extract(selection: dict, archives: list[Path], output: Path) -> dict:
    samples = {row["sample_id"]: row for row in selection["samples"]}
    if len(samples) != selection["count"] or not all(SAMPLE.fullmatch(x) for x in samples):
        raise ValueError("선택 목록의 개수 또는 sample ID가 다릅니다.")
    candidates = {}
    fingerprints = []
    # Validate central directories, names, symlinks and duplicate contents before writing MP4s.
    for archive in archives:
        fingerprints.append({"path": str(archive.resolve()), "bytes": archive.stat().st_size})
        with ZipFile(archive) as handle:
            for info in handle.infolist():
                if info.is_dir():
                    continue
                member = PurePosixPath(info.filename.replace("\\", "/"))
                if member.suffix.lower() != ".mp4" or member.stem not in samples:
                    continue
                if member.is_absolute() or ".." in member.parts or stat.S_ISLNK(info.external_attr >> 16):
                    raise ValueError("안전하지 않은 ZIP member: " + info.filename)
                if info.flag_bits & 1 or info.file_size <= 0:
                    raise ValueError("암호화되었거나 비어 있는 MP4: " + info.filename)
                old = candidates.get(member.stem)
                if old and (old[1].CRC != info.CRC or old[1].file_size != info.file_size):
                    raise ValueError("중복 sample ID의 내용이 다릅니다: " + member.stem)
                candidates.setdefault(member.stem, (archive, info))
    needed = sum(info.file_size for _, info in candidates.values())
    output.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output).free < needed + 1024**3:
        raise OSError("선택 MP4 추출 공간과 1GiB 여유 공간이 부족합니다.")
    rows = []
    for sample_id in sorted(candidates):
        archive, info = candidates[sample_id]
        destination = output / (sample_id + ".mp4")
        if destination.exists():
            if destination.stat().st_size != info.file_size or crc(destination) != info.CRC:
                raise FileExistsError("기존 파일이 원천 ZIP과 다릅니다: " + str(destination))
        else:
            partial = destination.with_suffix(".mp4.partial")
            if partial.exists():
                raise FileExistsError("이전 불완전 추출 파일을 먼저 확인하세요: " + str(partial))
            try:
                with ZipFile(archive) as handle, handle.open(info) as source, partial.open("xb") as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
                # zipfile verifies CRC during the full member read.
                if partial.stat().st_size != info.file_size:
                    raise OSError("MP4 추출 크기가 원본과 다릅니다.")
                partial.replace(destination)
            except BaseException:
                partial.unlink(missing_ok=True)
                raise
        rows.append({**samples[sample_id], "source_archive": str(archive.resolve()),
                     "source_member": info.filename, "bytes": info.file_size,
                     "zip_crc32": f"{info.CRC:08x}", "sha256": sha(destination)})
    missing = sorted(samples.keys() - candidates.keys())
    result = {"status": "completed" if not missing else "missing_source_videos",
              "source_manifest_sha256": selection["source_manifest_sha256"], "expected": len(samples),
              "extracted": len(rows), "missing_sample_ids": missing, "source_archives": fingerprints,
              "total_extracted_bytes": sum(row["bytes"] for row in rows), "files": rows}
    # A distinct archive set gets a distinct receipt, so adding a second partition never overwrites evidence.
    batch = hashlib.sha256(json.dumps(fingerprints, sort_keys=True).encode()).hexdigest()[:12]
    write_json(output.parent / f"extraction-{batch}.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path)
    source.add_argument("--selection", type=Path)
    parser.add_argument("--plan-output", type=Path)
    parser.add_argument("--zip", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    selection = make_selection(args.manifest) if args.manifest else json.loads(args.selection.read_text(encoding="utf-8"))
    if args.plan_output:
        directory = args.plan_output
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "selection.json", selection)
        names = directory / "wanted-filenames.txt"
        text = "\n".join(row["filename"] for row in selection["samples"]) + "\n"
        if names.exists() and names.read_text(encoding="utf-8") != text:
            raise FileExistsError(names)
        names.write_text(text, encoding="utf-8")
        csv_path = directory / "sentences.csv"
        if not csv_path.exists():
            with csv_path.open("x", newline="", encoding="utf-8-sig") as handle:
                writer = csv.writer(handle)
                writer.writerow(["filename", "sentence_id", "glosses", "annotation_duration_sec"])
                for row in selection["samples"]:
                    writer.writerow([row["filename"], row["sentence_id"], " / ".join(row["glosses"]), row["annotation_duration_sec"]])
    if args.zip:
        if not args.output:
            parser.error("--zip에는 --output이 필요합니다.")
        result = extract(selection, args.zip, args.output)
        print(json.dumps({k: v for k, v in result.items() if k != "files"}, ensure_ascii=False, indent=2))
        return 0 if result["status"] == "completed" else 2
    print(json.dumps({"selection_count": selection["count"], "plan_output": str(args.plan_output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
