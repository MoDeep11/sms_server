"""Ten-minute, single-instance ST-GCN monitor and resumable handover finalizer."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

from handover_report import ROOTS, choose, compact, render_benchmark, render_handover, sha

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = Path(__file__).with_name("watch-config.json")
SEEDS = (42, 123, 2026)
FINAL_EVIDENCE = "ai/config/benchmark-evidence-final.json"
ARCHIVES = {
    "ai/config/benchmark-evidence-20261025.json": "ai_cv_ignore/ai/config/benchmark-evidence-20261025.json",
    "ai/config/stgcn-resume-evidence-20261025.json": "ai_cv_ignore/ai/config/stgcn-resume-evidence-20261025.json",
    "ai/reports/ST-GCN_training_benchmark_v2.md": "ai_cv_ignore/ai/reports/ST-GCN_training_benchmark_v2.md",
}
GUARDED = ("ai_cv.md", "bench_mark.md", FINAL_EVIDENCE,
           "sms-demo/demo_common.py", "sms-demo/prepare_demo.py", "sms-demo/README.md",
           "ai_cv_ignore/handover/ai_cv-before-stgcn-final.md",
           "ai_cv_ignore/handover/bench_mark-before-stgcn-final.md",
           *[p for pair in ARCHIVES.items() for p in pair if not p.startswith("ai/reports/")])
DEMO_README = '''# 노트북에서 SMS 정식 문장 모델 테스트

BiLSTM·TCN·ST-GCN의 3-seed 학습·벤치마크 완료 후 정식 seed42를 사용하는 데모다. 새 기본 모델 선택 근거는 저장소의 bench_mark.md를 확인한다. 출력은 predicted_glosses 배열이며 자유 한국어 문장 생성이 아니다.

## 준비와 예제

서버 sms_server 루트에서 `python sms-demo/prepare_demo.py --output /새/폴더`로 모델·runtime·validation NPZ가 포함된 폴더를 만든다. GitHub clone만으로 가중치가 생기지 않으므로 원래 ai/artifacts 자료가 필요하다. 기존 출력 폴더는 덮어쓰지 않는다. 준비된 폴더 전체를 노트북으로 복사한다. Python3.10~3.12를 사용한다.

```bash
python3 -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
python test_bilstm.py --sample
python test_tcn.py --sample
python test_stgcn.py --sample
```

Windows에서 python3가 없으면 py -3.11 또는 설치된 python을 사용한다. sample ID·reference·모델 SHA-256은 model-manifest.json에 있다. reference는 추론 입력으로 전달하지 않는다. 정식 ST-GCN에는 --allow-diagnostic이 필요하지 않다. 과거 진단 checkpoint를 직접 지정할 때만 해당 플래그를 명시해야 한다.

## 노트북 카메라·동영상

```bash
python -m pip install -r requirements-camera.txt
python test_stgcn.py --camera 0
python test_tcn.py --video /path/to/sentence.mp4 --output result.json
python test_bilstm.py --features /path/to/sentence.npz
```

카메라 창에서 Space로 문장 시작/종료, r로 초기화, q/ESC로 종료한다. 종료 후 한 번 인식하고 한글 gloss는 터미널에 출력한다. 다음 문장은 명령을 다시 실행한다. 카메라가 없으면 --camera 1 등을 시도하고 운영체제 카메라 권한을 허용한다. 얼굴·양손·어깨를 정면에서 보이게 촬영한다. 미리보기만 좌우 반전하며 모델 입력은 반전하지 않는다.

카메라는 새 가상환경의 GUI OpenCV/MediaPipe Holistic을 사용한다. opencv-python-headless와 GUI OpenCV를 혼합하지 않는다. 서버에서는 --sample/--features로 확인한다. NPZ는 float32[T,465], prefix frame_mask, canonical74-common2d-v1/common2d74-v1 버전 계약을 사용한다. 한 영상은 한 문장이다.

기본 CPU/thread4/max1,800프레임이며 --device auto|cpu|cuda, --threads, --max-frames, --checkpoint를 지원한다. --list-labels로 50gloss를 본다. 기존 --output 파일은 덮어쓰지 않는다. 모델은 OpenPose로 학습했으므로 실제 MediaPipe domain과 신규 사용자 일반화는 별도 검증해야 한다. elapsed_seconds는 입력 처리도 포함해 공식 recognition latency와 비교할 수 없다. 출처를 모르는 checkpoint는 로드하지 않는다.
'''


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def atomic_text(path: Path, value: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".handover-partial")
    partial.write_text(value, encoding="utf-8")
    partial.replace(path)


def stamp():
    return datetime.now(timezone(timedelta(hours=9))).isoformat(timespec="seconds")


def run(command, *, root=ROOT, env=None, timeout=120):
    result = subprocess.run(list(map(str, command)), cwd=root, env=env,
                            capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"{command[0]} failed ({result.returncode}): {result.stderr[-3000:]}")
    return result.stdout.strip()


def active(service: str) -> bool:
    return subprocess.run(["systemctl", "--user", "is-active", "--quiet", service],
                          capture_output=True).returncode == 0


def fingerprint(path: Path):
    return sha(path) if path.is_file() else None


def validate_ready(root: Path, campaign: Path) -> dict:
    """Accept only the full campaign, not a completed epoch or diagnostic run."""
    status = read(campaign / "protocol/status.json")
    if status["status"] not in ("completed", "completed_with_input_failure") or status["step"] != "summary":
        raise ValueError("training and benchmarking are not fully complete")
    summary = read(campaign / "reports/summary.json")
    if summary["status"] != status["status"] or sorted(row["seed"] for row in summary["rows"]) != list(SEEDS):
        raise ValueError("summary status or seed set differs")
    frozen = read(campaign / "protocol/frozen-campaign.json")
    if not frozen.get("frozen") or sorted(x["seed"] for x in frozen["candidates"]) != list(SEEDS):
        raise ValueError("missing frozen campaign")
    if summary["contract_sha256"] != sha(campaign / "protocol/common-contract.json"):
        raise ValueError("common contract hash differs")
    if summary["campaign_sha256"] != sha(campaign / "protocol/frozen-campaign.json"):
        raise ValueError("frozen campaign hash differs")
    steps = ["summary"]
    for row in summary["rows"]:
        seed = row["seed"]
        steps += [f"{name}-{seed}" for name in ("train", "val", "size", "freeze", "test", "deployment-quality")]
        steps += [f"latency-{seed}-process-{i}" for i in range(3)]
        expected = sha(campaign / f"runs/stgcn/seed-{seed}/best.pt")
        if expected != row["checkpoint_sha256"]:
            raise ValueError("checkpoint hash differs")
        config = read(campaign / f"runs/stgcn/seed-{seed}/config.json")
        if config["diagnostic_samples"] != 0 or config.get("init_isolated_checkpoint"):
            raise ValueError("formal run is a diagnostic or transferred model")
        if config["dropout"] != .3 or config["weight_decay"] != .0001:
            raise ValueError("formal regularization changed")
        for split in ("val", "test"):
            metrics = read(campaign / f"predictions/stgcn/seed-{seed}/{split}/metrics.json")
            if metrics["checkpoint_sha256"] != expected:
                raise ValueError("metric checkpoint differs")
        size = read(campaign / f"exports/stgcn/seed-{seed}/size.json")
        if size["checkpoint_sha256"] != expected or size["deployment_package_bytes"] <= 0:
            raise ValueError("deployment size is missing or differs")
        export = campaign / f"exports/stgcn/seed-{seed}/model-scripted.pt"
        candidate = next(x for x in frozen["candidates"] if x["seed"] == seed)
        if candidate["checkpoint_sha256"] != expected or candidate["export_sha256"] != sha(export):
            raise ValueError("serialized export differs from frozen package")
        deployment = read(campaign / f"metrics/deployment-seed-{seed}.json")
        if set(deployment["splits"]) != {"val", "test"} or not all(
                value["identical_gloss_arrays"] for value in deployment["splits"].values()):
            raise ValueError("export/validation/test equality was not verified")
        if row["coverage"]["evaluated_sentences"] != 1187 or row["coverage"]["qa_rejected_sentences"] != 1:
            raise ValueError("test population or input failure policy changed")
        if row["test"]["closed_multi"]["sentences"] != 1099:
            raise ValueError("multi-gloss test population differs")
        for split in ("validation", "test"):
            for q in row[split].values():
                computed = (q["substitutions"] + q["deletions"] + q["insertions"]) / q["reference_tokens"]
                if not math.isclose(computed, q["wer"], rel_tol=0, abs_tol=1e-12):
                    raise ValueError("WER does not match S/D/I")
        for i in range(3):
            latency = read(campaign / f"latency/seed-{seed}/process-{i}/latency.json")
            if latency["checkpoint_sha256"] != expected or latency["panel_sha256"] != frozen["panel_sha256"]:
                raise ValueError("latency checkpoint or panel differs")
    for step in steps:
        if read(campaign / f"protocol/{step}.done.json")["status"] != "completed":
            raise ValueError("campaign stage is incomplete: " + step)
    # The campaign's own reporter also verifies baseline references, settings and model preservation.
    return summary


def observe(root: Path, config: dict) -> dict:
    campaign = root / config["campaign"]
    status = read(campaign / "protocol/status.json")
    progress = {}
    for seed in SEEDS:
        history = campaign / f"runs/stgcn/seed-{seed}/history.json"
        progress[str(seed)] = len(read(history)) if history.exists() else 0
    log = campaign / "reports" / (status.get("step", "") + ".log")
    tail = None
    if log.is_file():
        with log.open("rb") as handle:
            handle.seek(max(0, log.stat().st_size - 4096))
            lines = handle.read().decode("utf-8", errors="replace").splitlines()
            tail = lines[-1] if lines else None
    return {"checked_kst": stamp(), "campaign": status, "completed_epochs": progress, "latest_log": tail,
            "training_service_active": active(config["training_service"])}


def notify(title: str, body: str):
    # A local desktop notification to the user, never email/Slack or another person.
    try:
        subprocess.run(["notify-send", title, body], capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        pass


def plan(root: Path, config: dict, state: dict, completed: str) -> dict:
    for relative, expected in state["guarded_files"].items():
        if fingerprint(root / relative) != expected:
            raise ValueError("점검 설정 후 수정된 파일이 있어 자동 덮어쓰기를 중단합니다: " + relative)
    summaries = {model: read(root / "ai/artifacts" / experiment / "reports/summary.json")
                 for model, experiment in ROOTS.items()}
    decision = choose(summaries, config["selection_policy"])
    evidence = {"completed_kst": completed, "decision": decision,
                "models": {name: compact(value, root / "ai/artifacts" / ROOTS[name] / "reports/summary.json", root)
                           for name, value in summaries.items()}}
    contents = {
        "ai_cv.md": render_handover(decision, completed),
        "bench_mark.md": render_benchmark(summaries, decision, completed),
        FINAL_EVIDENCE: json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        "ai_cv_ignore/handover/ai_cv-before-stgcn-final.md": (root / "ai_cv.md").read_text(),
        "ai_cv_ignore/handover/bench_mark-before-stgcn-final.md": (root / "bench_mark.md").read_text(),
        "sms-demo/README.md": DEMO_README,
    }
    for name in ("demo_common.py", "prepare_demo.py"):
        path = root / "sms-demo" / name
        text = path.read_text()
        target = '"stgcn": "sentence-stgcn-benchmark-v1"'
        if target not in text:
            raise ValueError("demo source changed; inspect its ST-GCN root before updating")
        text = text.replace(target, '"stgcn": "sentence-stgcn-benchmark-v2"')
        if name == "prepare_demo.py":
            text = text.replace('"default_model": "tcn"', f'"default_model": "{decision["model"]}"')
        contents[str(path.relative_to(root))] = text
    for source, destination in ARCHIVES.items():
        if (root / destination).exists():
            raise FileExistsError("archive target already exists: " + destination)
        contents[destination] = (root / source).read_text()
        contents[source] = None
    return {"decision": decision, "files": {
        relative: {"original_sha256": fingerprint(root / relative), "content": content}
        for relative, content in contents.items()}}


def apply_plan(root: Path, transaction: dict):
    import hashlib
    # Preflight every path before touching any file. On retry either original or desired bytes are accepted.
    for relative, operation in transaction["files"].items():
        text = operation["content"]
        wanted = hashlib.sha256(text.encode()).hexdigest() if text is not None else None
        if fingerprint(root / relative) not in (operation["original_sha256"], wanted):
            raise ValueError("Concurrent edit during handover: " + relative)
    for relative, operation in transaction["files"].items():
        if operation["content"] is not None:
            atomic_text(root / relative, operation["content"])
    for relative, operation in transaction["files"].items():
        if operation["content"] is None:
            (root / relative).unlink(missing_ok=True)


def laptop_files(folder: Path) -> dict:
    files = [folder / "model-manifest.json", folder / "models/stgcn/best.pt"]
    files += list(folder.glob("*.py")) + [folder / "README.md"]
    files += list((folder / "runtime/cv_pipeline").glob("*.py"))
    return {str(path.relative_to(folder)): fingerprint(path) for path in files}


def update_laptop(root: Path, config: dict, state: dict, transaction: dict):
    folder = Path(config["laptop_demo"])
    receipt = root / "ai/artifacts/stgcn-handover-watch/laptop-updated.json"
    if receipt.exists():
        return
    # Capture the expected next state before writing, so interrupted upgrades can safely retry.
    upgrade = root / "ai/artifacts/stgcn-handover-watch/laptop-plan.json"
    if not upgrade.exists():
        for relative, expected in state["laptop_files"].items():
            if fingerprint(folder / relative) != expected:
                raise ValueError("Laptop demo was edited; refusing overwrite: " + relative)
        manifest = read(folder / "model-manifest.json")
        source = root / config["campaign"] / "runs/stgcn/seed-42/best.pt"
        manifest["models"]["stgcn"] = {"path": "models/stgcn/best.pt", "status": "trained",
            "source": str(source.relative_to(root)), "sha256": sha(source), "bytes": source.stat().st_size}
        manifest["default_model"] = transaction["decision"]["model"]
        sources = {p.name: str(p) for p in (root / "sms-demo").iterdir()
                   if p.is_file() and (p.suffix == ".py" or p.name == "README.md")}
        sources.update({str(Path("runtime/cv_pipeline") / p.name): str(p)
                        for p in (root / "ai/src/cv_pipeline").glob("*.py")})
        sources["models/stgcn/best.pt"] = str(source)
        write(upgrade, {"sources": sources, "manifest": manifest,
                        "new_sha256": {rel: sha(Path(src)) for rel, src in sources.items()}})
    changes = read(upgrade)
    for relative, source_name in changes["sources"].items():
        source, destination = Path(source_name), folder / relative
        if sha(source) != changes["new_sha256"][relative]:
            raise ValueError("Upgrade source changed: " + relative)
        if fingerprint(destination) not in (state["laptop_files"].get(relative), changes["new_sha256"][relative]):
            raise ValueError("Laptop file changed during upgrade: " + relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(destination.name + ".handover-partial")
        shutil.copy2(source, partial)
        partial.replace(destination)
    manifest_path = folder / "model-manifest.json"
    wanted = json.dumps(changes["manifest"], ensure_ascii=False, indent=2) + "\n"
    if (fingerprint(manifest_path) != state["laptop_files"]["model-manifest.json"]
            and manifest_path.read_text() != wanted):
        raise ValueError("Laptop manifest was edited during upgrade")
    atomic_text(manifest_path, wanted)
    # Run the final independent package; only require schema/status, never score against the reference.
    results = {}
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    for model in ROOTS:
        output = run([root / ".venv/bin/python", folder / f"test_{model}.py", "--sample", "--threads", "1"],
                     root=folder, env=env)
        result = json.loads(output)
        if result["model_status"] != "trained" or not isinstance(result["predicted_glosses"], list):
            raise ValueError("Final laptop demo did not load a trained model")
        results[model] = result
    write(receipt, {"updated_kst": stamp(), "results": results})


def authenticated_env(config: dict) -> dict:
    return {**os.environ, "GH_CONFIG_DIR": config["gh_config"], "GIT_TERMINAL_PROMPT": "0",
            "GIT_AUTHOR_NAME": config["author_name"], "GIT_AUTHOR_EMAIL": config["author_email"],
            "GIT_COMMITTER_NAME": config["author_name"], "GIT_COMMITTER_EMAIL": config["author_email"]}


def finalize(root: Path, config: dict, state: dict, directory: Path):
    if run(["git", "branch", "--show-current"], root=root) != config["branch"]:
        raise ValueError("Current branch changed; not committing to a different branch")
    if state.get("phase") == "armed":
        validate_ready(root, root / config["campaign"])
        transaction = plan(root, config, state, stamp())
        write(directory / "transaction.json", transaction)
        state["phase"] = "planned"
        write(directory / "state.json", state)
    transaction = read(directory / "transaction.json")
    if state["phase"] == "planned":
        staged = run(["git", "diff", "--cached", "--name-only"], root=root)
        if staged:
            raise ValueError("Index has other staged changes; refusing to mix commits")
        apply_plan(root, transaction)
        update_laptop(root, config, state, transaction)
        env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        tests = run([root / ".venv/bin/python", "-m", "pytest", "ai_cv_ignore/ai/tests", "-q"],
                    root=root, env=env, timeout=900)
        atomic_text(directory / "final-tests.txt", tests + "\n")
        run(["git", "diff", "--check"], root=root)
        state["phase"] = "validated"
        write(directory / "state.json", state)
    if state["phase"] == "validated":
        paths = list(transaction["files"])
        head = run(["git", "rev-parse", "HEAD"], root=root)
        if state.get("commit_parent") and head != state["commit_parent"]:
            message = run(["git", "log", "-1", "--format=%s"], root=root)
            parent = run(["git", "rev-parse", "HEAD^"], root=root)
            if message != "docs(ai): ST-GCN 최종 벤치마크와 CV 인수인계 반영" or parent != state["commit_parent"]:
                raise ValueError("HEAD changed during final commit")
            state.update(phase="committed", commit=head)
            write(directory / "state.json", state)
    if state["phase"] == "validated":
        paths = list(transaction["files"])
        staged = set(filter(None, run(["git", "diff", "--cached", "--name-only"], root=root).splitlines()))
        if staged - set(paths):
            raise ValueError("Other files were staged; refusing to mix commits")
        run(["git", "add", "-A", "--", *paths], root=root)
        run(["git", "diff", "--cached", "--check"], root=root)
        # Persist the intended parent; recover a crash after commit without creating another commit.
        if "commit_parent" not in state:
            state["commit_parent"] = run(["git", "rev-parse", "HEAD"], root=root)
            write(directory / "state.json", state)
        if run(["git", "rev-parse", "HEAD"], root=root) != state["commit_parent"]:
            raise ValueError("HEAD changed while staging the final commit")
        run(["git", "commit", "-m", "docs(ai): ST-GCN 최종 벤치마크와 CV 인수인계 반영"],
            root=root, env=authenticated_env(config))
        state.update(phase="committed", commit=run(["git", "rev-parse", "HEAD"], root=root))
        write(directory / "state.json", state)
    if state["phase"] == "committed":
        if run(["git", "rev-parse", "HEAD"], root=root) != state["commit"]:
            raise ValueError("HEAD advanced after the handover commit; inspect before publishing")
        env = authenticated_env(config)
        git = ["git", "-c", "credential.helper=", "-c", f"credential.helper=!{config['gh_binary']} auth git-credential"]
        run([*git, "fetch", "origin", config["branch"]], root=root, env=env)
        run(["git", "merge-base", "--is-ancestor", "FETCH_HEAD", "HEAD"], root=root)
        run([*git, "push", "origin", f"HEAD:refs/heads/{config['branch']}"], root=root, env=env)
        remote = run([*git, "ls-remote", "origin", f"refs/heads/{config['branch']}"], root=root, env=env).split()[0]
        if remote != state["commit"]:
            raise ValueError("Remote branch differs from the handover commit")
        state.update(phase="complete", finished_kst=stamp(), decision=transaction["decision"])
        write(directory / "state.json", state)
        notify("ST-GCN 학습·벤치마크 및 GitHub 반영 완료", f"{config['branch']} / {state['commit'][:7]} / 작성자 {config['author_name']}")
    if state["phase"] == "complete":
        subprocess.run(["systemctl", "--user", "disable", "--now", config["timer"]], capture_output=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    config = read(CONFIG_PATH)
    directory = ROOT / "ai/artifacts/stgcn-handover-watch"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return  # Never overlap finalizers.
        observed = observe(ROOT, config)
        state_path = directory / "state.json"
        if args.status:
            print(json.dumps({"monitor": read(state_path) if state_path.exists() else None,
                              "observation": observed}, ensure_ascii=False, indent=2))
            return
        if args.arm:
            if state_path.exists():
                raise FileExistsError("Monitor is already armed; existing state is preserved")
            if (ROOT / config["campaign"] / "reports/summary.json").exists():
                raise ValueError("ST-GCN final results already exist; selection policy would not be pre-recorded")
            state = {"phase": "armed", "armed_kst": stamp(),
                     "config_sha256": sha(CONFIG_PATH),
                     "guarded_files": {path: fingerprint(ROOT / path) for path in GUARDED},
                     "laptop_files": laptop_files(Path(config["laptop_demo"]))}
            write(state_path, state)
        elif state_path.exists():
            state = read(state_path)
        else:
            raise RuntimeError("Monitor was not armed")
        with (directory / "checks.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(observed, ensure_ascii=False) + "\n")
        try:
            if state.get("config_sha256") != sha(CONFIG_PATH):
                raise ValueError("Monitor configuration changed after arming; inspect the recorded policy before continuing")
            if state["phase"] in ("planned", "validated", "committed", "complete"):
                finalize(ROOT, config, state, directory)
            elif observed["campaign"]["status"] in ("completed", "completed_with_input_failure"):
                if not observed["training_service_active"]:
                    finalize(ROOT, config, state, directory)
            elif observed["campaign"]["status"] == "failed" or not observed["training_service_active"]:
                raise RuntimeError("학습 서비스가 실패/중단 상태입니다. " + json.dumps(observed["campaign"], ensure_ascii=False))
        except Exception as error:
            message = str(error)
            if state.get("last_error") != message:
                notify("ST-GCN 점검: 조치 필요", message[:800])
            state.update(last_error=message, error_kst=stamp())
            write(state_path, state)
            print(message, file=sys.stderr)


if __name__ == "__main__":
    main()
