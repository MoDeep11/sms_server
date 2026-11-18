"""Preserve CPU seed42; use independently gated CUDA for seeds123/2026.

Imports the original campaign without editing its frozen source contract.
All quality/export/latency/test steps still use the original CPU environment.
"""
from pathlib import Path
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time

import run_sentence_stgcn_campaign as campaign

ROOT = campaign.ROOT
OUTPUT = campaign.OUTPUT
GPU_PYTHON = ROOT / "ai/.venv-gpu/bin/python"
RUNTIME = ROOT / "ai/scripts/stgcn_training_runtime.py"
GATE = OUTPUT / "protocol/gpu-compatibility.json"
TRANSITION = OUTPUT / "protocol/training-hardware-transition.json"
CPU_SEED = 42
GPU_MAP = {123: "0", 2026: "1"}
original_run_step = campaign.run_step
original_train_args = campaign.train_args
original_set_status = campaign.set_status


def training_plan(seed):
    if seed == CPU_SEED:
        return str(ROOT / ".venv/bin/python"), "cpu", None
    return str(GPU_PYTHON), "cuda", GPU_MAP[seed]


def train_args(run, seed):
    args = original_train_args(run, seed)
    args[args.index("--device") + 1] = training_plan(seed)[1]
    return args


def set_status(status, step, **details):
    original_set_status(status, step, **details)
    if not status.startswith("completed") and campaign.REPORT.exists():
        with campaign.REPORT.open("a") as handle:
            handle.write("\n## GPU 전환\n\n"
                "seed42는 CPU에서 완료하고 best/last·optimizer/RNG를 보존한다. "
                "seed123은 TITAN Xp 0, seed2026은 TITAN Xp 1에서 순차 FP32 scratch 학습한다. "
                "각 GPU의 실제 forward/CTC backward/optimizer 및 저장·재개 검증 통과가 필수다. "
                "GPU 진단 가중치는 정식 학습에 쓰지 않는다. 평가·export·latency는 기존 CPU 환경으로 유지한다.\n\n"
                "RAM feature cache만 128개로 제한한다. 데이터·batch16·학습 예산·선택 정책은 같다. "
                "GPU 전환은 training-hardware-transition.json에 별도 기록하며 원래 공통 계약을 수정하지 않는다.\n")


def verify_gate():
    gate = json.loads(GATE.read_text())
    if (not gate.get("passed") or set(gate.get("devices", {})) != {"0", "1"}
            or not all(row.get("passed") for row in gate["devices"].values())):
        raise ValueError("both GPUs must pass compatibility validation")
    if gate["runtime_sha256"] != campaign.file_sha256(RUNTIME):
        raise ValueError("training wrapper changed since GPU verification")
    if gate["source_code_sha256"] != json.loads((OUTPUT / "protocol/common-contract.json").read_text())["source_code_sha256"]:
        raise ValueError("GPU gate was run against a different source contract")
    if gate["torch"] != "2.9.1+cu126":
        raise ValueError("unexpected verified GPU runtime")
    return gate


def preserve_completed_cpu_seed():
    run = OUTPUT / "runs/stgcn/seed-42"
    history = json.loads((run / "history.json").read_text())
    if not history or not (run / "best.pt").exists() or not (run / "last.pt").exists():
        raise ValueError("CPU seed42 has no saved checkpoints")
    backup = OUTPUT / "preservation/cpu-seed42-completed"
    receipt_path = backup / "receipt.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        for item in receipt["files"]:
            if campaign.file_sha256(run / item["name"]) != item["sha256"] or campaign.file_sha256(backup / item["name"]) != item["sha256"]:
                raise ValueError("completed CPU seed42 changed")
        return
    backup.mkdir(parents=True, exist_ok=True)
    files = []
    for name in ("best.pt", "last.pt", "config.json", "history.json", "environment.json", "data-audit.json", "gloss-to-id.json"):
        digest = campaign.file_sha256(run / name)
        shutil.copy2(run / name, backup / name)
        if campaign.file_sha256(backup / name) != digest:
            raise ValueError("CPU checkpoint backup verification failed")
        files.append({"name": name, "sha256": digest})
    campaign.write_json(receipt_path, {"completed_utc": campaign.stamp(), "epochs": len(history), "files": files})


def training_step(name, module, args):
    if module != "train_sequence":
        return original_run_step(name, module, args)
    seed = int(name.removeprefix("train-"))
    python, device, visible = training_plan(seed)
    if device == "cuda":
        preserve_completed_cpu_seed()
        while not GATE.exists():
            set_status("waiting_gpu_verification", name, gate=str(GATE))
            time.sleep(15)
        verify_gate()
    command = [python, "-u", str(RUNTIME)] + list(map(str, args))
    marker = OUTPUT / "protocol" / f"{name}.done.json"
    if marker.exists():
        previous = json.loads(marker.read_text())
        def clean(values):
            values = list(values)
            if "--resume" in values:
                index = values.index("--resume")
                del values[index:index+2]
            return values
        if clean(previous["command"]) != clean(command):
            raise ValueError("completed training command changed: " + name)
        if seed == CPU_SEED:
            preserve_completed_cpu_seed()
        return
    env = dict(campaign.ENV)
    if visible is not None:
        env["CUDA_VISIBLE_DEVICES"] = visible
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""
    set_status("running", name, training_device=device, physical_gpu=visible)
    log = OUTPUT / "reports" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as handle:
        handle.write("\n" + campaign.stamp() + " " + json.dumps(command) + "\n")
        handle.flush()
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{name} failed ({result.returncode}): {log}")
    campaign.write_json(marker, {"status": "completed", "command": command, "training_device": device,
        "physical_gpu": visible, "log_sha256": campaign.file_sha256(log), "finished_utc": campaign.stamp()})
    if seed == CPU_SEED:
        preserve_completed_cpu_seed()


def main():
    lock_path = OUTPUT / "protocol/gpu-campaign.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        transition = {"version": "cpu42-cuda123-2026-v1",
            "original_contract_sha256": campaign.file_sha256(OUTPUT / "protocol/common-contract.json"),
            "runner_sha256": campaign.file_sha256(Path(__file__)), "runtime_sha256": campaign.file_sha256(RUNTIME),
            "training": {str(s): {"device": training_plan(s)[1], "physical_gpu": training_plan(s)[2],
                "python": training_plan(s)[0]} for s in campaign.SEEDS},
            "cache_max_items_per_dataset": 128, "precision": "float32", "parallel_seeds": False,
            "evaluation_export_latency_device": "cpu", "gpu_gate": str(GATE),
            "reason": "user requested CPU seed42 completion then GPU seeds; recover OOM from epoch22 with bounded identical feature cache"}
        if TRANSITION.exists() and json.loads(TRANSITION.read_text()) != transition:
            raise ValueError("hardware transition contract changed")
        if not TRANSITION.exists():
            campaign.write_json(TRANSITION, transition)
        campaign.train_args = train_args
        campaign.run_step = training_step
        campaign.set_status = set_status
        campaign.main()
        summary_path = OUTPUT / "reports/summary.json"
        summary = json.loads(summary_path.read_text())
        summary["training_hardware_transition"] = json.loads(TRANSITION.read_text())
        summary["gpu_compatibility_sha256"] = campaign.file_sha256(GATE)
        campaign.write_json(summary_path, summary)
        with campaign.REPORT.open("a") as handle:
            handle.write("\n## 학습 장치 기록\n\nseed42 CPU, seed123 TITAN Xp 0, seed2026 TITAN Xp 1에서 FP32로 순차 학습했다. "
                "CPU/GPU 수치 연산 차이가 있을 수 있으며 세 seed의 학습 시간은 동일 장치 속도 비교로 해석하지 않는다. "
                "품질 평가·모델 크기·latency는 모두 기존 CPU 환경에서 측정했다. "
                "전환/호환성 증거는 protocol/training-hardware-transition.json 및 gpu-compatibility.json에 보존했다.\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        path = OUTPUT / "protocol/status.json"
        previous = json.loads(path.read_text()) if path.exists() else {}
        set_status("failed", previous.get("step", "gpu-transition"), error=str(exc), exception=type(exc).__name__)
        raise
