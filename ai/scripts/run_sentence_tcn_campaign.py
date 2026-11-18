"""Run the authorized TCN campaign without modifying the existing BiLSTM artifacts.

Each subprocess is sequential. Completed stages are immutable and unfinished
training resumes at a saved epoch boundary. The fixed common dataset is reused.
"""
from __future__ import annotations

from datetime import datetime, timezone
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

SOURCE = ROOT / "ai/artifacts/sentence-benchmark-v1"
OUTPUT = ROOT / "ai/artifacts/sentence-tcn-benchmark-v1"
MANIFEST = SOURCE / "data/sentences.jsonl"
VOCAB = ROOT / "ai/config/sentence-new-friendly50-v1-labels.txt"
SEEDS = (42, 123, 2026)
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "ai/src"), "OMP_NUM_THREADS": "4",
       "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1"}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def run_step(name, module, args):
    marker = OUTPUT / "protocol" / f"{name}.done.json"
    command = [sys.executable, "-u", "-m", "cv_pipeline." + module] + list(map(str, args))
    if marker.exists():
        previous = json.loads(marker.read_text())
        # A completed training command may contain --resume from recovery.
        old = previous["command"]
        def without_resume(values):
            values = list(values)
            if "--resume" in values:
                i = values.index("--resume")
                del values[i:i+2]
            return values
        if without_resume(old) != without_resume(command):
            raise ValueError(f"completed stage command changed: {name}")
        return
    write_json(OUTPUT / "protocol/status.json", {"status": "running", "step": name, "updated_utc": stamp()})
    log = OUTPUT / "reports" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as handle:
        handle.write("\n" + stamp() + " " + json.dumps(command) + "\n")
        handle.flush()
        result = subprocess.run(command, cwd=ROOT, env=ENV, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        write_json(OUTPUT / "protocol/status.json", {"status": "failed", "step": name,
            "returncode": result.returncode, "log": str(log), "updated_utc": stamp()})
        raise RuntimeError(f"{name} failed: {log}")
    write_json(marker, {"status": "completed", "command": command,
                       "log_sha256": file_sha256(log), "finished_utc": stamp()})


def train_args(run, seed):
    args = ["--manifest", MANIFEST, "--vocabulary", VOCAB, "--output", run,
            "--model", "tcn", "--hidden-size", 256, "--num-layers", 6, "--dropout", .3,
            "--tcn-kernel-size", 3, "--tcn-dilations", 1, 2, 4, 8, 16, 32,
            "--tcn-mode", "noncausal", "--cache-features", "--epochs", 60,
            "--batch-size", 16, "--lr", .0003, "--weight-decay", .0001,
            "--early-stopping", 10, "--seed", seed, "--device", "cpu"]
    return args


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    contract_path = OUTPUT / "protocol/common-contract.json"
    baseline = json.loads((SOURCE / "protocol/common-contract.json").read_text())
    if file_sha256(MANIFEST) != baseline["manifest_sha256"] or file_sha256(VOCAB) != baseline["vocabulary_bytes_sha256"]:
        raise ValueError("common data changed since the baseline campaign")
    records = read_sentence_manifest(MANIFEST)
    if {s: sum(r["split"] == s for r in records) for s in ("train", "val", "test")} != {"train": 8262, "val": 1181, "test": 1187}:
        raise ValueError("common sample population changed")
    contract = {**baseline, "model": "TCN-CTC", "model_key": "tcn", "source_dataset_root": str(SOURCE),
        "architecture": {"input": 465, "hidden": 256, "layers": 6, "kernel_size": 3,
                         "dilations": [1, 2, 4, 8, 16, 32], "mode": "noncausal", "norm": "layernorm",
                         "dropout": .3, "ctc_classes": 51, "receptive_field": 253,
                         "model_contract_version": "sentence-tcn-ctc-v1"},
        "architecture_resolution": "Use the actual TCN!!!.md 6/k3/RF253 specification. The benchmark document's 4/k9 is a proposal, not the architecture in that source document. Training/selection/scoring budgets follow the common benchmark.",
        "preservation_commit": "e7d0cdb", "test_input_rejection_policy": "same frozen source QA failure as BiLSTM; keep all 1187 references, empty response for one invalid input",
        "source_code_sha256": {p.name: file_sha256(p) for p in sorted((ROOT / "ai/src/cv_pipeline").glob("*.py"))}}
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
                raise ValueError("common panel or QA input policy changed")
        else:
            shutil.copy2(source, dest)
    diagnostic = OUTPUT / "runs/diagnostic-overfit20"
    args = train_args(diagnostic, 42)
    args[args.index("--epochs")+1] = 200
    args[args.index("--early-stopping")+1] = 40
    args[args.index("--batch-size")+1] = 4
    args += ["--diagnostic-samples", 20]
    if (diagnostic / "last.pt").exists():
        args += ["--resume", diagnostic / "last.pt"]
    run_step("diagnostic-overfit20", "train_sequence", args)
    history = json.loads((diagnostic / "history.json").read_text())
    if min(r["val_wer"] for r in history) > .05:
        raise ValueError("actual sentence overfit gate did not meet WER <= .05")
    for seed in SEEDS:
        run = OUTPUT / f"runs/tcn/seed-{seed}"
        args = train_args(run, seed)
        if (run / "last.pt").exists():
            args += ["--resume", run / "last.pt"]
        run_step(f"train-{seed}", "train_sequence", args)
        run_step(f"val-{seed}", "evaluate_sequence", ["--manifest", MANIFEST, "--checkpoint", run / "best.pt",
            "--split", "val", "--scope", "closed", "--decoder", "greedy", "--device", "cpu",
            "--output", OUTPUT / f"predictions/tcn/seed-{seed}/val"])
        run_step(f"size-{seed}", "benchmark_model_size", ["--checkpoint", run / "best.pt",
            "--output", OUTPUT / f"exports/tcn/seed-{seed}"])
    # No training is running while measuring latency. Every invocation is a new process.
    for process_index in range(3):
        for seed in SEEDS:
            run_step(f"latency-{seed}-process-{process_index}", "benchmark_sentence_latency", [
                "--manifest", MANIFEST, "--checkpoint", OUTPUT / f"runs/tcn/seed-{seed}/best.pt",
                "--panel", panel, "--process-index", process_index, "--device", "cpu", "--threads", 4,
                "--output", OUTPUT / f"latency/seed-{seed}/process-{process_index}"])
    for seed in SEEDS:
        frozen = OUTPUT / f"protocol/seed-{seed}-frozen.json"
        run_step(f"freeze-{seed}", "freeze_sequence_protocol", ["--manifest", MANIFEST,
            "--checkpoint", OUTPUT / f"runs/tcn/seed-{seed}/best.pt", "--validation-report",
            OUTPUT / f"predictions/tcn/seed-{seed}/val/metrics.json", "--scope", "closed", "--output", frozen])
        with_qa = OUTPUT / f"protocol/seed-{seed}-frozen-input-qa.json"
        if not with_qa.exists():
            write_json(with_qa, {**json.loads(frozen.read_text()),
                "parent_protocol_sha256": file_sha256(frozen), "input_rejections_sha256": file_sha256(rejection)})
    campaign = OUTPUT / "protocol/frozen-campaign.json"
    if not campaign.exists():
        write_json(campaign, {"frozen": True, "frozen_at_utc": stamp(), "contract_sha256": file_sha256(contract_path),
            "panel_sha256": file_sha256(panel), "input_rejections_sha256": file_sha256(rejection),
            "candidates": [{"seed": s, "checkpoint_sha256": file_sha256(OUTPUT / f"runs/tcn/seed-{s}/best.pt"),
                "validation_sha256": file_sha256(OUTPUT / f"predictions/tcn/seed-{s}/val/metrics.json"),
                "export_sha256": file_sha256(OUTPUT / f"exports/tcn/seed-{s}/model-scripted.pt")} for s in SEEDS]})
    for seed in SEEDS:
        run_step(f"test-{seed}", "evaluate_sequence", ["--manifest", MANIFEST,
            "--checkpoint", OUTPUT / f"runs/tcn/seed-{seed}/best.pt", "--split", "test", "--scope", "closed",
            "--decoder", "greedy", "--device", "cpu", "--input-rejections", rejection,
            "--protocol", OUTPUT / f"protocol/seed-{seed}-frozen-input-qa.json",
            "--output", OUTPUT / f"predictions/tcn/seed-{seed}/test"])
        run_step(f"deployment-quality-{seed}", "verify_sentence_deployment", ["--manifest", MANIFEST,
            "--package", OUTPUT / f"exports/tcn/seed-{seed}", "--predictions-root", OUTPUT / f"predictions/tcn/seed-{seed}",
            "--output", OUTPUT / f"metrics/deployment-seed-{seed}.json"])
    run_step("summary", "report_tcn_benchmark", ["--root", OUTPUT, "--report", ROOT / "TCN_training_benchmark.md"])
    write_json(OUTPUT / "protocol/status.json", {"status": "completed_with_input_failure", "updated_utc": stamp(),
        "report": str(ROOT / "TCN_training_benchmark.md"), "input_rejections": 1})


if __name__ == "__main__":
    main()
