"""Import finished/ongoing TCN·BiLSTM GPU campaign outputs into MLflow (read-only).

The GPU campaigns (``scripts/run_tcn_gpu_campaign.py``, ``run_bilstm_gpu_campaign.py``)
train with ``cv_pipeline.train_sequence`` and verify the SHA256 of that code before
every run, so they are deliberately NOT instrumented. This importer only reads the
JSON files the campaign already wrote and never writes into the campaign directory::

    <campaign>/runs/<model>/seed-<seed>/{config.json,history.json,environment.json,best.pt}
    <campaign>/reports/summary.json        # verified per-seed validation/test/latency/size
    <campaign>/protocol/{status.json,contract.json}

Usage (same environment variables as training; torch is not needed)::

    MLFLOW_TRACKING_ENABLED=true MLFLOW_TRACKING_URI=http://127.0.0.1:5001 \\
        python -m sign_recognition.training.mlflow_campaign ai/artifacts/sentence-tcn-gpu-benchmark-v1

Re-running is idempotent: runs are found by ``sms.identity`` (hash of the trainer's
config.json without ``output``/``resume``), only missing epochs are logged, and the
summary is logged once, when ``reports/summary.json`` exists.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Mapping

from .mlflow_tracking import TrainingTracker, _text, _truthy, file_sha256

LOGGER = logging.getLogger(__name__)

# cv_pipeline.train_sequence history keys -> MLflow keys (same names as the engine
# where the meaning is the same, so both trainers can be compared in one chart).
SEQUENCE_EPOCH_METRICS = {
    "train_loss": "train_loss",
    "val_loss": "val_loss",
    "val_wer": "val_wer",
    "val_multi_wer": "val_multi_wer",
    "val_sentence_exact_match": "val_exact_match",
    "val_aligned_token_macro_f1_ref_supported": "val_token_macro_f1",
    "val_multi_aligned_token_macro_f1_ref_supported": "val_multi_token_macro_f1",
    "epoch_seconds": "epoch_wall_sec",
}
# Not part of the learning configuration (campaigns compare configs without them too).
IDENTITY_EXCLUDED = ("output", "resume")
QUALITY_KEYS = {"wer": "wer", "sentence_exact_match": "exact_match",
                "aligned_token_macro_f1_ref_supported": "token_macro_f1"}
SEED_DIR = re.compile(r"seed-(\d+)$")
COMPLETED = ("completed",)  # status.json values starting with this mean the campaign summarized


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sequence_identity(config: Mapping[str, Any]) -> str:
    stable = {key: value for key, value in config.items() if key not in IDENTITY_EXCLUDED}
    return hashlib.sha256(json.dumps(stable, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def sequence_params(config: Mapping[str, Any], environment: Mapping[str, Any] | None,
                    campaign: str) -> dict[str, str]:
    """Params from the trainer's own config.json/environment.json only."""
    params: dict[str, Any] = {}
    for key, value in config.items():
        if key in IDENTITY_EXCLUDED or value is None:
            continue
        if key == "model_args":
            params["model_args"] = value
            for name, item in value.items():
                params[f"model_args.{name}"] = item
        elif key == "feature_sets" and isinstance(value, Mapping):
            for split, digest in value.items():
                params[f"data.feature_set_sha256.{split}"] = digest
        else:
            params[key] = value
    if "model" in config:
        params["architecture"] = config["model"]
    params["data.identity"] = sequence_identity(config)
    params["campaign"] = campaign
    for key in ("torch", "numpy", "python", "cuda_build", "cuda_available"):
        if environment and key in environment:
            params[f"env.{key}"] = environment[key]
    if environment and environment.get("cuda_devices"):
        params["env.cuda_devices"] = environment["cuda_devices"]
    return {key: _text(value) for key, value in params.items()}


def _quality(prefix: str, scopes: Mapping[str, Any] | None) -> dict[str, float]:
    metrics = {}
    for scope, scores in (scopes or {}).items():
        if not isinstance(scores, Mapping):
            continue
        for source, target in QUALITY_KEYS.items():
            value = scores.get(source)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                metrics[f"{prefix}/{scope}/{target}"] = float(value)
    return metrics


def summary_metrics(row: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, float]:
    """Final metrics from one ``reports/summary.json`` row (already verified by the campaign).

    ``final/val/*`` is the validation split, ``final/test/*`` the held-out test split.
    """
    metrics: dict[str, float] = {}
    for key, name in (("best_epoch", "best_epoch"), ("epochs", "epochs_completed")):
        if isinstance(row.get(key), (int, float)):
            metrics[name] = float(row[key])
    if isinstance(config.get("parameter_count"), (int, float)):
        metrics["model_parameter_count"] = float(config["parameter_count"])
    metrics.update(_quality("final/val", row.get("validation")))
    metrics.update(_quality("final/test", row.get("test")))
    for scope, values in (row.get("latency") or {}).items():
        median = (values or {}).get("p95_process_median_ms")
        if isinstance(median, (int, float)):
            metrics[f"final/latency/{scope.removesuffix('_ms')}_p95_ms"] = float(median)
    size = row.get("size") or {}
    for key in ("active_inference_parameters", "deployment_package_bytes", "inference_weights_bytes",
                "export_artifact_bytes"):
        if isinstance(size.get(key), (int, float)):
            metrics[f"final/size/{key}"] = float(size[key])
    for name, value in (size.get("training_checkpoint_bytes") or {}).items():
        if name == "best.pt" and isinstance(value, (int, float)):
            metrics["checkpoint_bytes"] = float(value)
    return metrics


def mlflow_status(campaign_status: str | None, summarized: bool) -> str:
    if summarized:
        return "FINISHED"
    if campaign_status == "failed":
        return "FAILED"
    return "RUNNING"


def discover(campaign: Path, models: list[str] | None = None) -> list[tuple[str, int, Path]]:
    """``runs/<model>/seed-<n>`` directories (diagnostic runs are not formal results)."""
    found = []
    for model_dir in sorted((campaign / "runs").iterdir()) if (campaign / "runs").is_dir() else []:
        if not model_dir.is_dir() or model_dir.name.startswith("diagnostic") or (models and model_dir.name not in models):
            continue
        for run_dir in sorted(model_dir.iterdir()):
            match = SEED_DIR.match(run_dir.name)
            if match and (run_dir / "config.json").exists():
                found.append((model_dir.name, int(match.group(1)), run_dir))
    return found


def import_run(campaign: Path, model: str, seed: int, run_dir: Path, tracker: TrainingTracker) -> str:
    config = read_json(run_dir / "config.json")
    environment = read_json(run_dir / "environment.json") if (run_dir / "environment.json").exists() else None
    history = read_json(run_dir / "history.json") if (run_dir / "history.json").exists() else []
    status_file = campaign / "protocol/status.json"
    campaign_status = read_json(status_file).get("status") if status_file.exists() else None
    summary_file = campaign / "reports/summary.json"
    summary = read_json(summary_file) if summary_file.exists() else None
    row = next((r for r in (summary or {}).get("rows", []) if r.get("seed") == seed), None)
    summarized = bool(row) and str((summary or {}).get("status", "")).startswith(COMPLETED)

    identity = sequence_identity(config)
    tags = {"sms.trainer": "cv_pipeline.train_sequence", "sms.source": "campaign-import",
            "sms.campaign": campaign.name, "sms.model": model, "sms.seed": str(seed),
            "sms.device": str(config.get("device_resolved", ""))}
    if campaign_status:
        tags["sms.campaign_status"] = campaign_status
    contract = campaign / "protocol/contract.json"
    if contract.exists():
        tags["sms.contract_sha256"] = file_sha256(contract)
    tracker.start({"identity": identity}, params=sequence_params(config, environment, campaign.name),
                  tags=tags, run_name=f"{model}-seed{seed}@{campaign.name}")
    if tracker.run_id is None:
        return "failed"
    files = [(run_dir, ["config.json", "history.json", "environment.json"], "run")]
    if not summarized:
        tracker.log_epochs(history)
        tracker.log_files(files)
        if mlflow_status(campaign_status, False) == "FAILED":
            tracker.set_status("FAILED")
        return "partial" if tracker.enabled else "failed"
    checkpoint = run_dir / "best.pt"
    tracker.log_summary(summary_metrics(row, config), history=history,
                        tags={"sms.checkpoint_sha256": str(row.get("checkpoint_sha256", ""))},
                        files=files + [(summary_file.parent, ["summary.json"], "campaign"),
                                       (contract.parent, ["contract.json"], "campaign")],
                        checkpoint=checkpoint, checkpoint_sha256=row.get("checkpoint_sha256"))
    return "completed" if tracker.enabled else "failed"


def import_campaign(campaign: Path, *, models: list[str] | None = None, seeds: list[int] | None = None,
                    tracker_factory=TrainingTracker.from_env) -> dict[str, str]:
    campaign = Path(campaign)
    results = {}
    for model, seed, run_dir in discover(campaign, models):
        if seeds and seed not in seeds:
            continue
        tracker = tracker_factory()
        if not tracker.enabled:
            results[f"{model}/seed-{seed}"] = "disabled"
            continue
        tracker.epoch_mapping = SEQUENCE_EPOCH_METRICS
        results[f"{model}/seed-{seed}"] = import_run(campaign, model, seed, run_dir, tracker)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaigns", nargs="+", type=Path, help="campaign output directories")
    parser.add_argument("--model", action="append", help="only these model folders under runs/")
    parser.add_argument("--seed", action="append", type=int, help="only these seeds")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not _truthy(os.environ.get("MLFLOW_TRACKING_ENABLED")):
        parser.error("set MLFLOW_TRACKING_ENABLED=true (and MLFLOW_TRACKING_URI) to import")
    failed = False
    for campaign in args.campaigns:
        results = import_campaign(campaign, models=args.model, seeds=args.seed)
        if not results:
            print(f"{campaign}: no runs/<model>/seed-*/config.json found")
            failed = True
        for key, state in results.items():
            print(f"{campaign.name}/{key}: {state}")
            failed |= state in ("failed", "disabled")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
