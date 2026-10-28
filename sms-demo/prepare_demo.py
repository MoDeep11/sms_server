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
    "bilstm": "sentence-bilstm-gpu-benchmark-v1",
    "tcn": "sentence-tcn-gpu-benchmark-v1",
    "stgcn": "sentence-stgcn-gpu-seed42-v1",
}


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def prepare(server: Path, output: Path, experiment: Path | None = None) -> dict:
    server, output = server.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"출력 폴더가 이미 존재합니다: {output}. 새 경로를 지정하세요.")
    runtime = server / "ai" / "src" / "cv_pipeline"
    if not runtime.is_dir():
        raise FileNotFoundError(f"CV 소스가 없습니다: {runtime}")
    experiment_root = experiment.resolve() if experiment is not None else server / 'ai/artifacts/cv15-final-v2'
    summary = json.loads((experiment_root/'reports/summary.json').read_text())
    if not summary['status'].startswith('completed'):
        raise ValueError('15fps 평가와 auxiliary 학습이 완료된 뒤 패키지를 준비하세요.')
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
        profile = experiment_root/'profiles'/f'{model}-seed-42.json'
        if json.loads(profile.read_text())['checkpoint_sha256'] != digest(checkpoint):
            raise ValueError(f'보정 파일과 checkpoint가 다릅니다: {model}')
        assets.append((model, checkpoint, status, profile))
    manifest = experiment_root/'data/manifest.jsonl'
    samples = {}
    with manifest.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record['signer_id']=='REAL08' and record['input_status']=='ok':
                name = 'question' if record['is_question'] else 'sentence' if len(record['glosses'])>1 else None
                if name is None or name in samples:
                    continue
                candidate = Path(record["features_path"])
                candidate = candidate if candidate.is_absolute() else experiment_root / candidate
                if candidate.is_file():
                    samples[name] = record, candidate
    if len(samples)!=2:
        raise FileNotFoundError("데모용 validation 문장 NPZ를 찾을 수 없습니다.")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".sms-demo-", dir=output.parent))
    try:
        for source in HERE.iterdir():
            if source.is_file() and (source.suffix == ".py" or source.name in {
                "requirements.txt", "requirements-camera.txt", "README.md", ".gitignore"
            }):
                shutil.copy2(source, staging / source.name)
        runtime_target = staging/'runtime/cv_pipeline'
        runtime_target.mkdir(parents=True)
        for name in ['__init__.py','canonical_schema.py','preprocess.py','model.py','sequence.py',
                     'sentence_tcn.py','sentence_stgcn.py','sentence_runtime.py','sentence_session.py',
                     'cv_result.py','build_sentence_features.py','build_sentence_manifest.py',
                     'aihub_openpose_adapter.py','extract_mediapipe.py','webcam_demo.py']:
            shutil.copy2(runtime/name,runtime_target/name)
        deployment_path = server/'ai/config/cv-deployment.json'
        deployment = json.loads(deployment_path.read_text()) if deployment_path.is_file() else None
        default_model = deployment['default_model'] if deployment else summary['selection']['default_model']
        if default_model not in EXPERIMENTS or (deployment and deployment['default_seed'] != 42):
            raise ValueError('Unsupported deployment model/seed')
        inventory = {"default_model": default_model, "default_seed": 42, "models": {},'input_fps':15,
                     'source':'aihub_openpose','cv_result_schema':'cv-result-v2',
                     'benchmark_summary_sha256':digest(experiment_root/'reports/summary.json')}
        inventory['benchmark_selected_model'] = summary['selection']['default_model']
        if deployment:
            shutil.copy2(deployment_path, staging/'cv-deployment.json')
            inventory['deployment_config_sha256'] = digest(staging/'cv-deployment.json')
        for model, checkpoint, status, profile in assets:
            destination = staging / "models" / model / "best.pt"
            destination.parent.mkdir(parents=True)
            shutil.copy2(checkpoint, destination)
            shutil.copy2(profile,destination.parent/'inference-profile.json')
            checksum = digest(checkpoint)
            if digest(destination) != checksum:
                raise OSError(f"모델 복사 hash 불일치: {model}")
            inventory["models"][model] = {
                "path": str(destination.relative_to(staging)), "status": status,
                "source": str(checkpoint.relative_to(server)),
                "bytes": destination.stat().st_size, "sha256": checksum,
                'profile_sha256':digest(destination.parent/'inference-profile.json'),
            }
        inventory['samples']={}
        for name,(record,feature) in samples.items():
            destination=staging/'samples'/f'{name}.npz';destination.parent.mkdir(exist_ok=True)
            shutil.copy2(feature,destination)
            inventory['samples'][name]={'path':f'samples/{name}.npz','sample_id':record['sample_id'],
                                       'split':'val','reference_glosses':record['glosses'],
                                       'reference_is_question':record['is_question'],'sha256':digest(destination),
                                       'note':'정답은 추론 입력으로 전달하지 않으며 사람이 비교할 때만 사용합니다.'}
        inventory['sample']=inventory['samples']['sentence']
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
    parser.add_argument('--experiment-root',type=Path,help='완료된15fps 실험 경로')
    args = parser.parse_args()
    inventory = prepare(args.server_root, args.output,args.experiment_root)
    print(json.dumps({"output": str(args.output.resolve()), **inventory}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
