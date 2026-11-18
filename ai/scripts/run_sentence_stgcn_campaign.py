"""Sequential, resumable ST-GCN training and the common quality/resource campaign.

Existing datasets, checkpoints, and BiLSTM/TCN results are read-only inputs.
The independent process finishes validation/export/latency, freezes the protocol,
then evaluates every fixed test reference and writes the final Korean report.
"""
from __future__ import annotations

from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ai/src"))
from cv_pipeline.sequence import file_sha256, read_sentence_manifest
from cv_pipeline.sentence_runtime import write_json
from cv_pipeline.sentence_stgcn import canonical_graph, graph_digest, MODEL_CONTRACT_VERSION

SOURCE = ROOT / "ai/artifacts/sentence-benchmark-v1"
OUTPUT = ROOT / "ai/artifacts/sentence-stgcn-benchmark-v2"
PRESERVATION = ROOT / "ai/config/stgcn-resume-preservation-20261025.json"
REPORT = ROOT / "ai/reports/ST-GCN_training_benchmark_v2.md"
MANIFEST = SOURCE / "data/sentences.jsonl"
VOCAB = ROOT / "ai/config/sentence-new-friendly50-v1-labels.txt"
SEEDS = (42, 123, 2026)
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "ai/src"), "OMP_NUM_THREADS": "4",
       "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1"}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def set_status(status, step, **details):
    value = {"status": status, "step": step, "updated_utc": stamp(), **details}
    write_json(OUTPUT / "protocol/status.json", value)
    if status.startswith("completed"):
        return  # report_stgcn_benchmark has just written the measured final report
    updated = datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d %H:%M:%S KST")
    gate_path = OUTPUT / "runs/diagnostic-recovery20/gate.json"
    gate = json.loads(gate_path.read_text()) if gate_path.exists() else None
    lines = ["# ST-GCN 문장 학습·테스트·벤치마크 v2 실행 기록", "",
        f"- 확인 시각: **{updated}**", f"- 현재 상태: **`{status}`**, 단계: **`{step}`**",
        "- 최종 완료 보고서가 아니다. 아래 상태와 단계는 실행기가 갱신하며 완료 후 실측 표로 대체한다.",
        "- 보존 커밋: `8893eee`. 구조 정리 후 기존 모델 56개와 v1 실패 기록을 보존했다.",
        "- 2026-10-25 인수인계의 폴더 이동을 반영했다. 원래 문서·테스트·보존 기록은 cv_ai_ignore(로컬 보관·Git 제외)에 있고 모델/데이터는 ai/artifacts에 유지한다.", ""]
    if gate:
        lines += [f"- 원래 train20 진단 gate: **WER {gate['metrics']['wer']:.6f}**, recovery {gate['recovery_epoch']}epoch, source 400epoch.",
            "- 같은 표본·feature·reference·greedy·WER≤0.05 기준을 유지하고 진단에서만 dropout/weight decay를 제거했다. 진단 가중치는 정식 모델의 초기값으로 사용하지 않는다."]
    if details.get("error"):
        lines += ["", f"**실행 실패:** {details['error']}"]
    lines += ["", "## 정식 학습과 평가", "",
        "같은 F train/val/test=8,262/1,181/1,187, 50 gloss+blank, scratch seeds42/123/2026. ST-GCN node64·4blocks·k9/dilations1,2,4,8·RF121·global128/fusion256·dropout0.3.",
        "AdamW lr3e-4/weight_decay1e-4, batch16, 최대60epoch/patience10. Multi val WER→전체 val WER→이른 epoch 선택. 기존 BiLSTM·TCN과 공통 데이터·학습/채점 계약을 유지한다.", "",
        "| Seed | 저장된 epoch | Best multi val WER |", "|---|---:|---:|"]
    for seed in SEEDS:
        path = OUTPUT / f"runs/stgcn/seed-{seed}/history.json"
        history = json.loads(path.read_text()) if path.exists() else []
        best = min((r["val_multi_wer"] for r in history), default=None)
        lines.append(f"| {seed} | {len(history)} | {best if best is not None else '미측정'} |")
    lines += ["", "1. 진단 gate → 세 seed scratch 학습·val·실제 TorchScript/모델 크기 측정.",
        "2. 학습 종료 후 독립 3process의 동일 batch1 latency panel에서 warmup20/측정100·p50/p95.",
        "3. checkpoint/decoder/seed/측정 정책 동결 → 동일 test 모집단의 Macro F1/WER·recall·confusion.",
        "4. 동일 export의 val/test gloss 배열 일치 검사와 최종 평균±표준편차 보고서.",
        "", "기존 test 원천 불량1개는 삭제·교체하지 않고 공통 빈 출력 정책으로 포함한다. Session E2E·MediaPipe·의료 도메인 성능을 측정한 결과가 아니다.",
        "", "## 상태와 재개", "", f"- 실험: `{OUTPUT}`", f"- 상태: `{OUTPUT / 'protocol/status.json'}`",
        f"- 로그: `{OUTPUT / 'reports'}`", f"- 실행기: `{Path(__file__).resolve()}`",
        "- Epoch별 최신 기록은 runs/stgcn/seed-*/history.json, epoch 내 진행은 reports/train-*.log에서 확인한다.",
        "- v1 결과·2026-10-25 기존 benchmark-evidence 스냅샷은 당시 기록으로 남기고 덮어쓰지 않는다."]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_preservation():
    record = json.loads(PRESERVATION.read_text())
    for item in record["models"]:
        if file_sha256(ROOT / item["path"]) != item["sha256"]:
            raise ValueError("pre-existing model changed: " + item["path"])
    for item in record.get("backups", []):
        if file_sha256(ROOT / item["backup"]) != item["sha256"]:
            raise ValueError("preserved backup changed: " + item["backup"])


def run_step(name, module, args):
    marker = OUTPUT / "protocol" / f"{name}.done.json"
    command = [sys.executable, "-u", "-m", "cv_pipeline." + module] + list(map(str, args))
    if marker.exists():
        previous = json.loads(marker.read_text())
        def without_resume(values):
            values = list(values)
            if "--resume" in values:
                i = values.index("--resume")
                del values[i:i+2]
            return values
        if without_resume(previous["command"]) != without_resume(command):
            raise ValueError(f"completed stage command changed: {name}")
        return
    set_status("running", name)
    log = OUTPUT / "reports" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as handle:
        handle.write("\n" + stamp() + " " + json.dumps(command) + "\n")
        handle.flush()
        result = subprocess.run(command, cwd=ROOT, env=ENV, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        set_status("failed", name, returncode=result.returncode, log=str(log))
        raise RuntimeError(f"{name} failed: {log}")
    write_json(marker, {"status": "completed", "command": command,
                       "log_sha256": file_sha256(log), "finished_utc": stamp()})


def train_args(run, seed):
    return ["--manifest", MANIFEST, "--vocabulary", VOCAB, "--output", run,
            "--model", "stgcn", "--hidden-size", 64, "--num-layers", 4, "--dropout", .3,
            "--stgcn-node-width", 64, "--stgcn-blocks", 4, "--stgcn-kernel-size", 9,
            "--stgcn-dilations", 1, 2, 4, 8, "--stgcn-global-width", 128, "--stgcn-fusion-width", 256,
            "--cache-features", "--epochs", 60, "--batch-size", 16, "--lr", .0003,
            "--weight-decay", .0001, "--early-stopping", 10, "--seed", seed, "--device", "cpu",
            "--progress-every-batches", 25]


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    verify_preservation()
    contract_path = OUTPUT / "protocol/common-contract.json"
    baseline = json.loads((SOURCE / "protocol/common-contract.json").read_text())
    if file_sha256(MANIFEST) != baseline["manifest_sha256"] or file_sha256(VOCAB) != baseline["vocabulary_bytes_sha256"]:
        raise ValueError("common data changed since the baseline campaign")
    records = read_sentence_manifest(MANIFEST)
    if {s: sum(r["split"] == s for r in records) for s in ("train", "val", "test")} != {"train": 8262, "val": 1181, "test": 1187}:
        raise ValueError("common sample population changed")
    graph_path = ROOT / "ai/config/canonical74-sms-graph-v1.json"
    if json.loads(graph_path.read_text()) != canonical_graph():
        raise ValueError("saved graph differs from the model's canonical74 graph")
    contract = {**baseline, "date": "2026-10-25", "model": "ST-GCN-CTC", "model_key": "stgcn",
        "campaign_version": "sentence-stgcn-benchmark-v2", "previous_failed_campaign": str(ROOT / "ai/artifacts/sentence-stgcn-benchmark-v1"),
        "source_dataset_root": str(SOURCE),
        "architecture": {"input": 465, "node_width": 64, "layers": 4, "kernel_size": 9,
            "dilations": [1, 2, 4, 8], "stride": 1, "global_width": 128, "fusion_width": 256,
            "mode": "noncausal", "norm": "per-node-channel-layernorm", "dropout": .3,
            "ctc_classes": 51, "receptive_field": 121, "model_contract_version": MODEL_CONTRACT_VERSION,
            "graph_sha256": graph_digest(canonical_graph()), "graph_mode": "physical",
            "graph_file_sha256": file_sha256(graph_path)},
        "architecture_resolution": "ST-GCN!!!.md SMS adaptation: alternate spatial/temporal blocks with full 74-joint and time axes; four observed group readouts and shared full465 global branch; no temporal pooling.",
        "preservation_commit": "8893eee", "preservation_record": str(PRESERVATION),
        "diagnostic_policy": {"run": "diagnostic-recovery20", "samples": 20, "epochs": 200,
            "batch_size": 4, "stop_train_wer": .05, "diagnostic_dropout": 0.0, "diagnostic_weight_decay": 0.0,
            "initializer": "previous failed diagnostic last.pt (400 epochs), all weights; diagnostic only",
            "reason": "fit exactly the same train20 with regularization removed; original greedy WER gate unchanged; all formal runs stay scratch/dropout0.3/weight_decay1e-4/60epochs/patience10"},
        "test_input_rejection_policy": "same frozen source QA failure as BiLSTM/TCN; retain all 1187 references; empty prediction for one invalid input",
        "source_code_sha256": {p.name: file_sha256(p) for p in sorted((ROOT / "ai/src/cv_pipeline").glob("*.py"))},
        "campaign_script_sha256": file_sha256(Path(__file__))}
    if contract_path.exists():
        if json.loads(contract_path.read_text()) != contract:
            raise ValueError("campaign contract or source code changed; audit before restarting")
    else:
        write_json(contract_path, contract)
    panel = OUTPUT / "latency/latency_samples.json"
    rejection = OUTPUT / "protocol/test-input-rejections.json"
    for source, dest in [(SOURCE / "latency/latency_samples.json", panel),
                         (SOURCE / "protocol/test-input-rejections.json", rejection)]:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if file_sha256(dest) != file_sha256(source):
                raise ValueError("common latency panel or input QA policy changed")
        else:
            shutil.copy2(source, dest)
    diagnostic = OUTPUT / "runs/diagnostic-recovery20"
    run_step("diagnostic-recovery20", "recover_stgcn_diagnostic", ["--source-checkpoint",
        ROOT / "ai/artifacts/sentence-stgcn-benchmark-v1/runs/diagnostic-overfit20-v2/last.pt",
        "--output", diagnostic, "--epochs", 200, "--target-wer", .05])
    gate = json.loads((diagnostic / "gate.json").read_text())
    if (not gate.get("passed") or gate["metrics"]["wer"] > .05
            or gate["checkpoint_sha256"] != file_sha256(diagnostic / "best.pt")):
        raise ValueError("original train20 greedy WER gate was not verified")
    for seed in SEEDS:
        run = OUTPUT / f"runs/stgcn/seed-{seed}"
        args = train_args(run, seed)
        if (run / "last.pt").exists():
            args += ["--resume", run / "last.pt"]
        run_step(f"train-{seed}", "train_sequence", args)
        run_step(f"val-{seed}", "evaluate_sequence", ["--manifest", MANIFEST, "--checkpoint", run / "best.pt",
            "--split", "val", "--scope", "closed", "--decoder", "greedy", "--device", "cpu",
            "--output", OUTPUT / f"predictions/stgcn/seed-{seed}/val"])
        run_step(f"size-{seed}", "benchmark_model_size", ["--checkpoint", run / "best.pt",
            "--output", OUTPUT / f"exports/stgcn/seed-{seed}"])
    # No model training overlaps latency measurement; nine independent processes.
    for process_index in range(3):
        for seed in SEEDS:
            run_step(f"latency-{seed}-process-{process_index}", "benchmark_sentence_latency", [
                "--manifest", MANIFEST, "--checkpoint", OUTPUT / f"runs/stgcn/seed-{seed}/best.pt",
                "--panel", panel, "--process-index", process_index, "--device", "cpu", "--threads", 4,
                "--output", OUTPUT / f"latency/seed-{seed}/process-{process_index}"])
    for seed in SEEDS:
        frozen = OUTPUT / f"protocol/seed-{seed}-frozen.json"
        run_step(f"freeze-{seed}", "freeze_sequence_protocol", ["--manifest", MANIFEST,
            "--checkpoint", OUTPUT / f"runs/stgcn/seed-{seed}/best.pt", "--validation-report",
            OUTPUT / f"predictions/stgcn/seed-{seed}/val/metrics.json", "--scope", "closed", "--output", frozen])
        with_qa = OUTPUT / f"protocol/seed-{seed}-frozen-input-qa.json"
        expected = {**json.loads(frozen.read_text()), "parent_protocol_sha256": file_sha256(frozen),
                    "input_rejections_sha256": file_sha256(rejection)}
        if with_qa.exists() and json.loads(with_qa.read_text()) != expected:
            raise ValueError("frozen QA protocol changed")
        if not with_qa.exists():
            write_json(with_qa, expected)
    campaign = OUTPUT / "protocol/frozen-campaign.json"
    if not campaign.exists():
        write_json(campaign, {"frozen": True, "frozen_at_utc": stamp(), "contract_sha256": file_sha256(contract_path),
            "panel_sha256": file_sha256(panel), "input_rejections_sha256": file_sha256(rejection),
            "candidates": [{"seed": s, "checkpoint_sha256": file_sha256(OUTPUT / f"runs/stgcn/seed-{s}/best.pt"),
                "validation_sha256": file_sha256(OUTPUT / f"predictions/stgcn/seed-{s}/val/metrics.json"),
                "export_sha256": file_sha256(OUTPUT / f"exports/stgcn/seed-{s}/model-scripted.pt")} for s in SEEDS]})
    for seed in SEEDS:
        run_step(f"test-{seed}", "evaluate_sequence", ["--manifest", MANIFEST,
            "--checkpoint", OUTPUT / f"runs/stgcn/seed-{seed}/best.pt", "--split", "test", "--scope", "closed",
            "--decoder", "greedy", "--device", "cpu", "--input-rejections", rejection,
            "--protocol", OUTPUT / f"protocol/seed-{seed}-frozen-input-qa.json",
            "--output", OUTPUT / f"predictions/stgcn/seed-{seed}/test"])
        run_step(f"deployment-quality-{seed}", "verify_sentence_deployment", ["--manifest", MANIFEST,
            "--package", OUTPUT / f"exports/stgcn/seed-{seed}", "--predictions-root", OUTPUT / f"predictions/stgcn/seed-{seed}",
            "--output", OUTPUT / f"metrics/deployment-seed-{seed}.json"])
    verify_preservation()
    run_step("summary", "report_stgcn_benchmark", ["--root", OUTPUT, "--report", REPORT])
    set_status("completed_with_input_failure", "summary", report=str(REPORT), input_rejections=1)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        status_path = OUTPUT / "protocol/status.json"
        previous = json.loads(status_path.read_text()) if status_path.exists() else {}
        set_status("failed", previous.get("step", "preflight"), error=str(exc), exception=type(exc).__name__)
        raise
