"""Independent scratch CUDA seed42 rerun; preserve the completed v2 campaign."""

from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

import run_sentence_stgcn_campaign as common
from run_sentence_stgcn_gpu_campaign import verify_gate

ROOT = common.ROOT
BASELINE = ROOT / "ai/artifacts/sentence-stgcn-benchmark-v2"
OUTPUT = ROOT / "ai/artifacts/sentence-stgcn-gpu-seed42-v1"
RUN = OUTPUT / "runs/stgcn/seed-42"
REPORT = ROOT / "ai/reports/ST-GCN_GPU_seed42_20261027.md"
PRESERVATION = ROOT / "ai/config/stgcn-gpu-seed42-preservation-20261027.json"
RUNTIME = ROOT / "ai/scripts/stgcn_training_runtime.py"
GPU_PYTHON = ROOT / "ai/.venv-gpu/bin/python"
CPU_PYTHON = ROOT / ".venv/bin/python"
original_step = common.run_step


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return common.file_sha256(path)


def verify_preservation():
    for item in read(PRESERVATION)["files"]:
        if sha(ROOT / item["path"]) != item["sha256"]:
            raise ValueError("preserved result changed: " + item["path"])


def set_status(status, step, **details):
    common.write_json(
        OUTPUT / "protocol/status.json",
        {"status": status, "step": step, "updated_utc": common.stamp(), **details},
    )
    if status.startswith("completed"):
        return
    history = read(RUN / "history.json") if (RUN / "history.json").exists() else []
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        "\n".join(
            [
                "# ST-GCN seed42 GPU 재학습",
                "",
                f"- 상태: `{status}`, 단계: `{step}`, UTC: {common.stamp()}",
                f"- 저장된 epoch: {len(history)} / 최대60, patience10.",
                "- GPU0 TITAN Xp, PyTorch2.9.1+cu126, FP32, seed42 scratch. CPU 가중치를 초기값으로 쓰지 않는다.",
                "- 동일 feature/label/split, batch16, lr3e-4, weight_decay1e-4, dropout0.3 및 기존 checkpoint 선택 정책.",
                "- 기존 CPU42 및 GPU123/2026의 완료 결과와 문서·데모 기본 모델은 보존한다.",
                "- 완료 후 CPU val/size/export/독립3회 latency/freeze/test/export 동등성 확인, GPU 3seed 별도 집계.",
                "- 기존 test 결과를 이미 관측한 뒤의 장치 통일 재실험이다. Test로 hyperparameter나 checkpoint를 선택하지 않는다.",
                f"- 로그: `{OUTPUT / 'reports'}`",
                f"- 오류: {details.get('error', '없음')}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def training_args(run=RUN):
    args = common.train_args(run, 42)
    args[args.index("--device") + 1] = "cuda"
    return list(map(str, args))


def verify_learning_settings(config):
    baseline = read(BASELINE / "runs/stgcn/seed-42/config.json")
    ignored = {"output", "device", "device_resolved", "resume"}
    if {k: v for k, v in config.items() if k not in ignored} != {
        k: v for k, v in baseline.items() if k not in ignored
    }:
        raise ValueError("CPU/GPU seed42 learning settings changed")
    if (
        config["device_resolved"] != "cuda"
        or config.get("init_isolated_checkpoint")
        or config.get("transfer")
    ):
        raise ValueError("GPU rerun must use CUDA and scratch initialization")


def train():
    args = training_args()
    if (RUN / "last.pt").exists():
        args += ["--resume", str(RUN / "last.pt")]
    command = [str(GPU_PYTHON), "-u", str(RUNTIME), *args]
    marker = OUTPUT / "protocol/train-42.done.json"
    if marker.exists():
        previous = read(marker)["command"]

        def clean(cmd):
            cmd = list(cmd)
            if "--resume" in cmd:
                i = cmd.index("--resume")
                del cmd[i : i + 2]
            return cmd

        if clean(previous) != clean(command):
            raise ValueError("completed training command changed")
        verify_learning_settings(read(RUN / "config.json"))
        return
    set_status("running", "train-42", training_device="cuda", physical_gpu="0")
    env = {**common.ENV, "CUDA_VISIBLE_DEVICES": "0"}
    log = OUTPUT / "reports/train-42.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as handle:
        handle.write("\n" + common.stamp() + " " + json.dumps(command) + "\n")
        handle.flush()
        subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=True,
        )
    verify_learning_settings(read(RUN / "config.json"))
    common.write_json(
        marker,
        {
            "status": "completed",
            "command": command,
            "checkpoint_sha256": sha(RUN / "best.pt"),
            "finished_utc": common.stamp(),
        },
    )


def resources(latencies):
    result = {}
    for scope in ("model_only_ms", "recognition_ms"):
        p95 = [
            x["groups"]["actual_val_distribution"][scope]["all"]["p95_ms"]
            for x in latencies
        ]
        p50 = [
            x["groups"]["actual_val_distribution"][scope]["all"]["p50_ms"]
            for x in latencies
        ]
        result[scope] = {
            "p95_process_median_ms": statistics.median(p95),
            "p50_process_median_ms": statistics.median(p50),
            "process_p95_ms": p95,
            "p95_process_range_ms": [min(p95), max(p95)],
        }
    return result


def summarize():
    verify_preservation()
    cfg = read(RUN / "config.json")
    verify_learning_settings(cfg)
    history = read(RUN / "history.json")
    best = min(history, key=lambda r: (r["val_multi_wer"], r["val_wer"], r["epoch"]))
    val = read(OUTPUT / "predictions/stgcn/seed-42/val/metrics.json")
    test = read(OUTPUT / "predictions/stgcn/seed-42/test/metrics.json")
    size = read(OUTPUT / "exports/stgcn/seed-42/size.json")
    latencies = [
        read(OUTPUT / f"latency/seed-42/process-{i}/latency.json") for i in range(3)
    ]
    if {x["checkpoint_sha256"] for x in [val, test, size, *latencies]} != {
        sha(RUN / "best.pt")
    }:
        raise ValueError("evaluation/resource checkpoint differs")
    if (
        abs(best["val_multi_wer"] - val["quality_scopes"]["closed_multi"]["wer"])
        > 1e-10
    ):
        raise ValueError(
            "GPU selection and CPU validation differ; audit before reporting"
        )
    deployment = read(OUTPUT / "metrics/deployment-seed-42.json")
    if not all(x["identical_gloss_arrays"] for x in deployment["splits"].values()):
        raise ValueError("deployment predictions differ")
    previous = read(BASELINE / "reports/summary.json")
    # Existing GPU123/2026 are reused verbatim; no new training or overwriting.
    new_row = {
        "seed": 42,
        "training_device": "cuda",
        "physical_gpu": "0",
        "best_epoch": best["epoch"],
        "actual_epochs": len(history),
        "training_seconds": sum(x["epoch_seconds"] for x in history),
        "checkpoint_sha256": sha(RUN / "best.pt"),
        "validation": val["quality_scopes"],
        "test": test["quality_scopes"],
        "coverage": test["coverage"],
        "latency": resources(latencies),
        "size": size,
        "source_root": str(OUTPUT),
    }
    rows = [
        new_row,
        *[
            {**row, "source_root": str(BASELINE), "training_device": "cuda"}
            for row in previous["rows"]
            if row["seed"] in (123, 2026)
        ],
    ]
    for row in rows:
        source = Path(row["source_root"])
        other = read(source / f"runs/stgcn/seed-{row['seed']}/config.json")
        if other["device_resolved"] != "cuda":
            raise ValueError("all-GPU aggregate contains CPU training")
        for field in (
            "provenance",
            "feature_sets",
            "model_args",
            "epochs",
            "batch_size",
            "lr",
            "weight_decay",
            "early_stopping",
            "selection_policy",
            "decoder",
            "deterministic",
        ):
            if other[field] != cfg[field]:
                raise ValueError("GPU seed learning contract differs: " + field)
    metrics = ("aligned_token_macro_f1_ref_supported", "wer", "sentence_exact_match")
    aggregate = {
        split: {
            scope: {
                metric: {
                    "n": 3,
                    "mean": statistics.mean(row[split][scope][metric] for row in rows),
                    "sample_std": statistics.stdev(
                        row[split][scope][metric] for row in rows
                    ),
                }
                for metric in metrics
            }
            for scope in ("closed_all", "closed_multi", "closed_single")
        }
        for split in ("validation", "test")
    }
    value = {
        "status": "completed_with_input_failure",
        "rows": rows,
        "aggregate": aggregate,
        "old_mixed_device_summary_sha256": sha(BASELINE / "reports/summary.json"),
        "contract_sha256": sha(OUTPUT / "protocol/contract.json"),
        "preserved_results_verified": True,
    }
    common.write_json(OUTPUT / "reports/summary.json", value)
    q = aggregate["test"]["closed_multi"]
    lines = [
        "# ST-GCN seed42 GPU 재학습 및 GPU 3seed 비교",
        "",
        f"- 완료 UTC: {common.stamp()}. 기존 결과는 모두 hash 일치, 변경 없음.",
        "- seed42 GPU0 scratch, 나머지 두 GPU seed의 기존 결과를 그대로 재사용했다. CPU42를 이어 학습하지 않았다.",
        "- 장치 통일 재실험이며 기존 test 관측 이력이 있다. 데이터·학습 조건·검증 선택 기준은 유지했다.",
        f"- GPU 3seed test multi F1: {q['aligned_token_macro_f1_ref_supported']['mean']:.6f} ± {q['aligned_token_macro_f1_ref_supported']['sample_std']:.6f}.",
        f"- GPU 3seed test multi WER: {q['wer']['mean']:.6f} ± {q['wer']['sample_std']:.6f}.",
        "",
        "| 학습 | Best/실행 epoch | Test multi F1 | Test multi WER | CPU recognition p95 ms |",
        "|---|---:|---:|---:|---:|",
    ]
    cpu = next(row for row in previous["rows"] if row["seed"] == 42)
    for label, row in [
        ("기존 CPU42", cpu),
        *[(f"GPU{row['seed']}", row) for row in rows],
    ]:
        quality = row["test"]["closed_multi"]
        lines.append(
            f"| {label} | {row['best_epoch']}/{row['actual_epochs']} | {quality['aligned_token_macro_f1_ref_supported']:.6f} | {quality['wer']:.6f} | {row['latency']['recognition_ms']['p95_process_median_ms']:.3f} |"
        )
    lines += [
        "",
        "추론 latency는 동일 CPU·FP32·batch1·4threads·독립3process다. 학습 속도와 구분한다.",
        "기존 불량 test 입력 1개는 원래 빈 예측 정책으로 포함했다. Test 전체 1,187개, multi 1,099개.",
        "이 결과는 별도 보고서이며 기존 benchmark/기본 배포 모델을 자동 변경하지 않는다.",
        f"원본 결과: `{OUTPUT / 'reports/summary.json'}`",
        "",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    set_status("completed_with_input_failure", "summary", report=str(REPORT))


def main():
    if Path(sys.executable).absolute() != CPU_PYTHON.absolute():
        raise ValueError(
            "start the supervisor with the preserved CPU Python environment"
        )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_preservation()
        gate = verify_gate()
        source_hashes = {
            p.name: sha(p) for p in sorted((ROOT / "ai/src/cv_pipeline").glob("*.py"))
        }
        if source_hashes != gate["source_code_sha256"]:
            raise ValueError("source changed since GPU acceptance")
        policy = read(BASELINE / "protocol/test-input-rejections.json")
        records = {
            r["sample_id"]: r for r in common.read_sentence_manifest(common.MANIFEST)
        }
        for failure in policy["rejections"]:
            source = Path(records[failure["sample_id"]]["source_path"])
            if {p.name: sha(p) for p in source.glob("*_keypoints.json")} != failure[
                "source_file_sha256"
            ]:
                raise ValueError(
                    "original rejected-input source audit must pass before starting the rerun"
                )
        contract = {
            "seed": 42,
            "initialization": "scratch",
            "physical_gpu": "0",
            "precision": "float32",
            "manifest_sha256": sha(common.MANIFEST),
            "vocabulary_sha256": sha(common.VOCAB),
            "gate_sha256": sha(BASELINE / "protocol/gpu-compatibility.json"),
            "preservation_sha256": sha(PRESERVATION),
            "runtime_sha256": sha(RUNTIME),
            "runner_sha256": sha(Path(__file__)),
            "source_code_sha256": source_hashes,
            "training_arguments": training_args(),
            "test_already_observed": True,
            "baseline_summary_sha256": sha(BASELINE / "reports/summary.json"),
        }
        path = OUTPUT / "protocol/contract.json"
        if path.exists() and read(path) != contract:
            raise ValueError("GPU seed42 experiment contract changed")
        if not path.exists():
            common.write_json(path, contract)
        common.OUTPUT, common.REPORT, common.set_status = OUTPUT, REPORT, set_status
        panel = OUTPUT / "latency/latency_samples.json"
        rejection = OUTPUT / "protocol/test-input-rejections.json"
        for relative, destination in [
            ("latency/latency_samples.json", panel),
            ("protocol/test-input-rejections.json", rejection),
        ]:
            destination.parent.mkdir(parents=True, exist_ok=True)
            source = BASELINE / relative
            if destination.exists() and sha(source) != sha(destination):
                raise ValueError("fixed measurement/QA policy changed")
            if not destination.exists():
                shutil.copy2(source, destination)
        train()
        export = OUTPUT / "exports/stgcn/seed-42"
        predictions = OUTPUT / "predictions/stgcn/seed-42"
        original_step(
            "val-42",
            "evaluate_sequence",
            [
                "--manifest",
                common.MANIFEST,
                "--checkpoint",
                RUN / "best.pt",
                "--split",
                "val",
                "--scope",
                "closed",
                "--decoder",
                "greedy",
                "--device",
                "cpu",
                "--output",
                predictions / "val",
            ],
        )
        original_step(
            "size-42",
            "benchmark_model_size",
            ["--checkpoint", RUN / "best.pt", "--output", export],
        )
        for index in range(3):
            original_step(
                f"latency-42-process-{index}",
                "benchmark_sentence_latency",
                [
                    "--manifest",
                    common.MANIFEST,
                    "--checkpoint",
                    RUN / "best.pt",
                    "--panel",
                    panel,
                    "--process-index",
                    index,
                    "--device",
                    "cpu",
                    "--threads",
                    4,
                    "--output",
                    OUTPUT / f"latency/seed-42/process-{index}",
                ],
            )
        frozen = OUTPUT / "protocol/seed-42-frozen.json"
        original_step(
            "freeze-42",
            "freeze_sequence_protocol",
            [
                "--manifest",
                common.MANIFEST,
                "--checkpoint",
                RUN / "best.pt",
                "--validation-report",
                predictions / "val/metrics.json",
                "--scope",
                "closed",
                "--output",
                frozen,
            ],
        )
        qa = OUTPUT / "protocol/seed-42-frozen-input-qa.json"
        expected = {
            **read(frozen),
            "parent_protocol_sha256": sha(frozen),
            "input_rejections_sha256": sha(rejection),
        }
        if qa.exists() and read(qa) != expected:
            raise ValueError("frozen test QA contract changed")
        if not qa.exists():
            common.write_json(qa, expected)
        original_step(
            "test-42",
            "evaluate_sequence",
            [
                "--manifest",
                common.MANIFEST,
                "--checkpoint",
                RUN / "best.pt",
                "--split",
                "test",
                "--scope",
                "closed",
                "--decoder",
                "greedy",
                "--device",
                "cpu",
                "--input-rejections",
                rejection,
                "--protocol",
                qa,
                "--output",
                predictions / "test",
            ],
        )
        original_step(
            "deployment-quality-42",
            "verify_sentence_deployment",
            [
                "--manifest",
                common.MANIFEST,
                "--package",
                export,
                "--predictions-root",
                predictions,
                "--output",
                OUTPUT / "metrics/deployment-seed-42.json",
            ],
        )
        summarize()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        path = OUTPUT / "protocol/status.json"
        previous = read(path) if path.exists() else {}
        set_status(
            "failed",
            previous.get("step", "preflight"),
            error=str(exc),
            exception=type(exc).__name__,
        )
        raise
