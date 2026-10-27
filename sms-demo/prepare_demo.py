"""Create a standalone sms-demo folder, including local model assets (no download)."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS = {
    "bilstm": "sentence-benchmark-v1",
    "tcn": "sentence-tcn-benchmark-v1",
    "stgcn": "sentence-stgcn-benchmark-v2",
}


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def prepare(server: Path, output: Path) -> dict:
    server, output = server.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"출력 폴더가 이미 존재합니다: {output}. 새 경로를 지정하세요.")
    runtime = server / "ai" / "src" / "cv_pipeline"
    if not runtime.is_dir():
        raise FileNotFoundError(f"CV 소스가 없습니다: {runtime}")
    assets = []
    for model, experiment in EXPERIMENTS.items():
        root = server / "ai" / "artifacts" / experiment
        checkpoint = root / "runs" / model / "seed-42" / "best.pt"
        status = "trained"
        if model == "stgcn" and not checkpoint.is_file():
            checkpoint = root / "runs" / "diagnostic-overfit20-v2" / "best.pt"
            status = "diagnostic_only"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"모델 파일이 없습니다: {checkpoint}. 이 파일은 Git에 포함되지 않습니다.")
        assets.append((model, checkpoint, status))
    manifest = server / "ai" / "artifacts" / "sentence-benchmark-v1" / "data" / "sentences.jsonl"
    sample = None
    with manifest.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record["split"] == "val" and len(record["glosses"]) > 1:
                candidate = Path(record["features_path"])
                candidate = candidate if candidate.is_absolute() else manifest.parent / candidate
                if candidate.is_file():
                    sample = record, candidate
                    break
    if sample is None:
        raise FileNotFoundError("데모용 validation 문장 NPZ를 찾을 수 없습니다.")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".sms-demo-", dir=output.parent))
    try:
        for source in HERE.iterdir():
            if source.is_file() and (source.suffix == ".py" or source.name in {
                "requirements.txt", "requirements-camera.txt", "README.md", ".gitignore"
            }):
                shutil.copy2(source, staging / source.name)
        shutil.copytree(runtime, staging / "runtime" / "cv_pipeline",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        inventory = {"default_model": "tcn", "default_seed": 42, "models": {}}
        for model, checkpoint, status in assets:
            destination = staging / "models" / model / "best.pt"
            destination.parent.mkdir(parents=True)
            shutil.copy2(checkpoint, destination)
            checksum = digest(checkpoint)
            if digest(destination) != checksum:
                raise OSError(f"모델 복사 hash 불일치: {model}")
            inventory["models"][model] = {
                "path": str(destination.relative_to(staging)), "status": status,
                "source": str(checkpoint.relative_to(server)),
                "bytes": destination.stat().st_size, "sha256": checksum,
            }
        record, feature = sample
        destination = staging / "samples" / "sentence.npz"
        destination.parent.mkdir()
        shutil.copy2(feature, destination)
        inventory["sample"] = {
            "path": "samples/sentence.npz", "sample_id": record["sample_id"],
            "split": "val", "reference_glosses": record["glosses"], "sha256": digest(destination),
            "note": "예제의 reference는 추론 입력으로 전달되지 않습니다.",
        }
        (staging / "model-manifest.json").write_text(
            json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
        return inventory
    except BaseException:
        shutil.rmtree(staging)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-root", type=Path, default=HERE.parent)
    parser.add_argument("--output", type=Path, default=HERE.parent.parent / "sms-demo")
    args = parser.parse_args()
    inventory = prepare(args.server_root, args.output)
    print(json.dumps({"output": str(args.output.resolve()), **inventory}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
