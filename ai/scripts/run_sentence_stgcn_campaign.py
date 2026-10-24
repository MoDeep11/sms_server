"""Sequential, resumable ST-GCN training and the common quality/resource campaign.

Existing datasets, checkpoints, and BiLSTM/TCN results are read-only inputs.
The independent process finishes validation/export/latency, freezes the protocol,
then evaluates every fixed test reference and writes the final Korean report.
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
from cv_pipeline.sentence_stgcn import canonical_graph, graph_digest, MODEL_CONTRACT_VERSION

SOURCE = ROOT / "ai/artifacts/sentence-benchmark-v1"
OUTPUT = ROOT / "ai/artifacts/sentence-stgcn-benchmark-v1"
MANIFEST = SOURCE / "data/sentences.jsonl"
VOCAB = ROOT / "ai/config/sentence-new-friendly50-v1-labels.txt"
SEEDS = (42, 123, 2026)
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "ai/src"), "OMP_NUM_THREADS": "4",
       "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1"}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def verify_preservation():
    record = json.loads((ROOT / "ai/config/stgcn-preservation-20261024.json").read_text())
    for item in record["models"]:
        if file_sha256(ROOT / item["path"]) != item["sha256"]:
            raise ValueError("pre-existing model changed: " + item["path"])
    for item in record["backups"]:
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
    return ["--manifest", MANIFEST, "--vocabulary", VOCAB, "--output", run,
            "--model", "stgcn", "--hidden-size", 64, "--num-layers", 4, "--dropout", .3,
            "--stgcn-node-width", 64, "--stgcn-blocks", 4, "--stgcn-kernel-size", 9,
            "--stgcn-dilations", 1, 2, 4, 8, "--stgcn-global-width", 128, "--stgcn-fusion-width", 256,
            "--cache-features", "--epochs", 60, "--batch-size", 16, "--lr", .0003,
            "--weight-decay", .0001, "--early-stopping", 10, "--seed", seed, "--device", "cpu"]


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
    contract = {**baseline, "date": "2026-10-24", "model": "ST-GCN-CTC", "model_key": "stgcn",
        "source_dataset_root": str(SOURCE),
        "architecture": {"input": 465, "node_width": 64, "layers": 4, "kernel_size": 9,
            "dilations": [1, 2, 4, 8], "stride": 1, "global_width": 128, "fusion_width": 256,
            "mode": "noncausal", "norm": "per-node-channel-layernorm", "dropout": .3,
            "ctc_classes": 51, "receptive_field": 121, "model_contract_version": MODEL_CONTRACT_VERSION,
            "graph_sha256": graph_digest(canonical_graph()), "graph_mode": "physical",
            "graph_file_sha256": file_sha256(graph_path)},
        "architecture_resolution": "ST-GCN!!!.md SMS adaptation: alternate spatial/temporal blocks with full 74-joint and time axes; four observed group readouts and shared full465 global branch; no temporal pooling.",
        "preservation_commit": "5638819",
        "diagnostic_policy": {"run": "diagnostic-overfit20-v2", "samples": 20, "epochs": 400,
            "patience": 400, "batch_size": 4, "stop_train_wer": .05,
            "reason": "v1 stopped after 41 epochs with improving CTC loss but blank-only decoded paths; extend diagnostic warmup only, keeping formal 60/patience10 budget unchanged"},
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
    diagnostic = OUTPUT / "runs/diagnostic-overfit20-v2"
    args = train_args(diagnostic, 42)
    args[args.index("--epochs")+1] = 400
    args[args.index("--early-stopping")+1] = 400
    args[args.index("--batch-size")+1] = 4
    args += ["--diagnostic-samples", 20, "--diagnostic-target-wer", .05]
    if (diagnostic / "last.pt").exists():
        args += ["--resume", diagnostic / "last.pt"]
    run_step("diagnostic-overfit20-v2", "train_sequence", args)
    history = json.loads((diagnostic / "history.json").read_text())
    if min(r["val_wer"] for r in history) > .05:
        raise ValueError("actual sentence overfit gate did not meet train WER <= .05")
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
    run_step("summary", "report_stgcn_benchmark", ["--root", OUTPUT, "--report", ROOT / "ST-GCN_training_benchmark.md"])
    write_json(OUTPUT / "protocol/status.json", {"status": "completed_with_input_failure", "updated_utc": stamp(),
        "report": str(ROOT / "ST-GCN_training_benchmark.md"), "input_rejections": 1})


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        status_path = OUTPUT / "protocol/status.json"
        previous = json.loads(status_path.read_text()) if status_path.exists() else {}
        write_json(status_path, {**previous, "status": "failed", "error": str(exc),
                                "exception": type(exc).__name__, "updated_utc": stamp()})
        raise
