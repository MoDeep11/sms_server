"""Optional MLflow experiment tracking for ``engine.run_training``.

Tracking is OFF unless ``MLFLOW_TRACKING_ENABLED`` is truthy. When off, nothing
here imports mlflow and training behaves exactly as before. When on, every
MLflow call is guarded: the first failure logs one warning and disables tracking
for the rest of that training run, so an unreachable server or a missing package
can never fail training or touch checkpoints.

Environment variables::

    MLFLOW_TRACKING_ENABLED=false               # true/1/yes/on to enable
    MLFLOW_TRACKING_URI=http://127.0.0.1:5001   # 127.0.0.1 is the machine running training!
    MLFLOW_EXPERIMENT_NAME=sms-sign-recognition
    SMS_MLFLOW_LOG_CHECKPOINT=false             # upload best.pt as an artifact

Run identity and idempotency:

* A run is identified by the tag ``sms.identity`` (the engine's experiment
  identity hash). Resuming from ``last.pt`` reuses the same MLflow run.
* Epoch metrics are logged only for epochs whose step is not yet recorded for
  ``train_loss`` on the server, so re-syncing the full history never duplicates.
* Params are immutable in MLflow: keys that already exist are skipped (a differing
  value is recorded as an ``sms.param_conflict.<key>`` tag instead of failing).
* Final metrics are logged once, guarded by the tag ``sms.final_logged``.

This module must stay torch-free so the backfill CLI works on any machine::

    python -m sign_recognition.training.mlflow_tracking sync <campaign>/models/<id> [...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

LOGGER = logging.getLogger(__name__)

DEFAULT_TRACKING_URI = "http://127.0.0.1:5001"
DEFAULT_EXPERIMENT_NAME = "sms-sign-recognition"
TRUE_VALUES = {"1", "true", "yes", "on"}

# Fail fast on a dead server: MLflow's own defaults (7 retries, exponential
# backoff, 120 s timeout) could stall a training epoch for minutes. Only applied
# with setdefault when tracking is enabled, so explicit settings win.
FAIL_FAST_ENV = {"MLFLOW_HTTP_REQUEST_MAX_RETRIES": "2", "MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR": "1",
                 "MLFLOW_HTTP_REQUEST_TIMEOUT": "15"}

# Epoch log key -> MLflow metric key. Validation here means the REAL08 selection
# split evaluated every epoch; held-out test metrics only appear as final/test/*.
EPOCH_METRICS = {
    "loss": "train_loss",
    "selection_wer": "val_wer",
    "selection_multi_wer": "val_multi_wer",
    "selection_exact": "val_exact_match",
    "wall_sec": "epoch_wall_sec",
    "peak_vram_bytes": "peak_vram_bytes",
    "word_loss": "word_train_loss",
}
EPOCH_MARKER = "train_loss"

IDENTITY_TAG = "sms.identity"
FINAL_TAG = "sms.final_logged"
MAX_PARAM_LENGTH = 6000
BATCH_LIMITS = {"metrics": 1000, "params": 100, "tags": 100}


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in TRUE_VALUES


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _text(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False)
    return text[:MAX_PARAM_LENGTH]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------- #
# Pure helpers (no MLflow): what gets recorded
# --------------------------------------------------------------------------- #

def run_params(run_config: Mapping[str, Any], extra: Mapping[str, Any] | None = None) -> dict[str, str]:
    """Params derived only from values the training code actually recorded.

    ``run_config`` is the content of ``config.json`` written by the engine.
    """
    configuration = run_config.get("configuration", {})
    params: dict[str, Any] = {}
    for key, value in configuration.items():
        if key == "model_args":
            continue
        if value is not None:
            params[key] = value
    model_args = run_config.get("model_args") or configuration.get("model_args")
    if model_args is not None:
        params["model_args"] = model_args
        for key, value in model_args.items():
            params[f"model_args.{key}"] = value
    for key in ("identity", "train_count", "selection_count", "word_train_count"):
        if key in run_config:
            params[f"data.{key}"] = run_config[key]
    if "vocabulary" in run_config:
        params["data.vocabulary_size"] = len(run_config["vocabulary"])
    if run_config.get("word_vocabulary"):
        params["data.word_vocabulary_size"] = len(run_config["word_vocabulary"])
    environment = run_config.get("environment") or {}
    for key in ("torch", "numpy", "python", "cuda_build", "cuda_available"):
        if key in environment:
            params[f"env.{key}"] = environment[key]
    if environment.get("cuda_devices"):
        params["env.cuda_devices"] = environment["cuda_devices"]
    params.update({key: value for key, value in (extra or {}).items() if value is not None})
    return {key: _text(value) for key, value in params.items()}


def data_params(train: Iterable[Mapping[str, Any]] | None = None,
                evaluation: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Input-source and signer identification taken from the actual rows (never raises)."""
    try:
        return _data_params(train, evaluation)
    except Exception as exc:
        LOGGER.warning("MLflow: could not derive data params (%s: %s)", type(exc).__name__, exc)
        return {}


def _data_params(train, evaluation):
    params: dict[str, Any] = {}
    if train is not None:
        rows = list(train)
        sources = {r.get("source") for r in rows} | {r["alternate"].get("source") for r in rows if r.get("alternate")}
        params["data.train_sources"] = sorted(s for s in sources if s)
        signers = sorted({r["signer_id"] for r in rows if r.get("signer_id")})
        if signers:
            params["data.train_signers"] = signers
    if evaluation is not None:
        params["data.evaluation_sources"] = sorted(evaluation)
    return params


def epoch_metrics(entry: Mapping[str, Any], mapping: Mapping[str, str] = EPOCH_METRICS) -> dict[str, float]:
    metrics = {}
    for source, target in mapping.items():
        value = _number(entry.get(source))
        if value is not None:
            metrics[target] = value
    return metrics


def _split_metrics(prefix: str, summary: Mapping[str, Any]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    if not isinstance(summary, Mapping):
        return metrics
    if _number(summary.get("n")) is not None:
        metrics[f"{prefix}/n"] = float(summary["n"])
    for name in ("accuracy", "macro_f1"):
        if _number(summary.get(name)) is not None:
            metrics[f"{prefix}/{name}"] = float(summary[name])
    for group, label in (("all", ""), ("multi", "multi_")):
        scores = summary.get(group)
        if isinstance(scores, Mapping):
            for name, key in (("wer", "wer"), ("sentence_exact_match", "exact_match"),
                              ("aligned_token_macro_f1_ref_supported", "token_macro_f1")):
                if _number(scores.get(name)) is not None:
                    metrics[f"{prefix}/{label}{key}"] = float(scores[name])
    latency = summary.get("batch1_ms")
    if isinstance(latency, Mapping):
        for name in ("p50", "p95"):
            if _number(latency.get(name)) is not None:
                metrics[f"{prefix}/batch1_{name}_ms"] = float(latency[name])
    scope = summary.get("expected_scope")
    if isinstance(scope, Mapping) and isinstance(scope.get("all"), Mapping):
        if _number(scope["all"].get("wer")) is not None:
            metrics[f"{prefix}/expected_scope_wer"] = float(scope["all"]["wer"])
    if _number(summary.get("qa_rejected")) is not None:
        metrics[f"{prefix}/qa_rejected"] = float(summary["qa_rejected"])
    return metrics


def final_metrics(result: Mapping[str, Any]) -> dict[str, float]:
    """Summary metrics from ``result.json``.

    ``final/selection/*`` re-evaluates the REAL08 selection split with the best
    checkpoint (validation); ``final/test/*`` and ``final/partial_test/*`` are the
    held-out test splits. Word-head results are prefixed ``final/word_*``.
    """
    metrics: dict[str, float] = {}
    for key, name in (("best_epoch", "best_epoch"), ("parameters", "model_parameter_count"),
                      ("checkpoint_bytes", "checkpoint_bytes"), ("train_samples", "train_samples"),
                      ("word_train_samples", "word_train_samples")):
        if _number(result.get(key)) is not None:
            metrics[name] = float(result[key])
    history = result.get("history") or []
    metrics["epochs_completed"] = float(len(history))
    best = next((h for h in history if h.get("epoch") == result.get("best_epoch")), None)
    if best:
        for source, target in EPOCH_METRICS.items():
            if source.startswith("selection") and _number(best.get(source)) is not None:
                metrics[f"best_{target}"] = float(best[source])
    # e.g. final/test/mediapipe/wer, final/word_test/mediapipe/accuracy
    for evidence, split_prefix in (("test_evidence", ""), ("word_test_evidence", "word_")):
        for source, splits in (result.get(evidence) or {}).items():
            for split, summary in (splits or {}).items():
                metrics.update(_split_metrics(f"final/{split_prefix}{split}/{source}", summary))
    return metrics


# --------------------------------------------------------------------------- #
# Tracker
# --------------------------------------------------------------------------- #

class TrainingTracker:
    """Guarded MLflow logger for one training run. Disabled trackers are no-ops."""

    def __init__(self, client: Any = None, *, experiment_name: str = DEFAULT_EXPERIMENT_NAME,
                 tracking_uri: str | None = None, log_checkpoint: bool = False, entities: Any = None,
                 epoch_mapping: Mapping[str, str] = EPOCH_METRICS):
        self.client = client
        self.epoch_mapping = epoch_mapping
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri
        self.log_checkpoint = log_checkpoint
        self.entities = entities
        self.run_id: str | None = None
        self.final_logged = False
        self._logged_epochs: set[int] = set()
        self._enabled = client is not None

    # -- construction ---------------------------------------------------------

    @classmethod
    def disabled(cls) -> "TrainingTracker":
        return cls(None)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None,
                 client_factory: Callable[[str], Any] | None = None) -> "TrainingTracker":
        env = os.environ if env is None else env
        if not _truthy(env.get("MLFLOW_TRACKING_ENABLED")):
            return cls.disabled()
        uri = env.get("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI
        experiment = env.get("MLFLOW_EXPERIMENT_NAME") or DEFAULT_EXPERIMENT_NAME
        if env is os.environ:
            for key, value in FAIL_FAST_ENV.items():
                os.environ.setdefault(key, value)
        try:
            from mlflow import entities
            if client_factory is None:
                from mlflow.tracking import MlflowClient
                client_factory = lambda value: MlflowClient(tracking_uri=value)  # noqa: E731
            client = client_factory(uri)
        except Exception as exc:  # ImportError included: mlflow is an optional dependency
            LOGGER.warning("MLflow tracking requested but unavailable (%s: %s); training continues without it",
                           type(exc).__name__, exc)
            return cls.disabled()
        return cls(client, experiment_name=experiment, tracking_uri=uri, entities=entities,
                   log_checkpoint=_truthy(env.get("SMS_MLFLOW_LOG_CHECKPOINT")))

    @property
    def enabled(self) -> bool:
        return self._enabled

    def _guard(self, action: str, function: Callable[[], Any]) -> Any:
        if not self._enabled:
            return None
        try:
            return function()
        except Exception as exc:
            self._enabled = False
            LOGGER.warning("MLflow %s failed (%s: %s); tracking disabled for this run, training continues. "
                           "Backfill later with `python -m sign_recognition.training.mlflow_tracking sync`.",
                           action, type(exc).__name__, exc)
            return None

    # -- run lifecycle --------------------------------------------------------

    def start(self, run_config: Mapping[str, Any], *, extra_params: Mapping[str, Any] | None = None,
              tags: Mapping[str, Any] | None = None, artifact_dir: Path | None = None,
              params: Mapping[str, str] | None = None, run_name: str | None = None) -> str | None:
        """Find (by identity) or create the run, then log params and tags.

        ``params`` replaces the engine-specific ``run_params(run_config)`` (other trainers).
        """
        return self._guard("run start", lambda: self._start(run_config, extra_params or {}, tags or {},
                                                            artifact_dir, params, run_name))

    def _start(self, run_config, extra_params, tags, artifact_dir, params=None, run_name=None):
        identity = run_config["identity"]
        configuration = run_config.get("configuration", {})
        experiment_id = self._experiment_id()
        found = self.client.search_runs([experiment_id], filter_string=f"tags.`{IDENTITY_TAG}` = '{identity}'",
                                        max_results=10, order_by=["attributes.start_time DESC"])
        all_tags = {IDENTITY_TAG: identity, "sms.run_type": "training", "sms.trainer": "engine.run_training",
                    **{key: str(value) for key, value in tags.items()}}
        if configuration.get("id"):
            all_tags["sms.config_id"] = str(configuration["id"])
        if found:
            run = found[0]
            self.run_id = run.info.run_id
            self.final_logged = run.data.tags.get(FINAL_TAG) == "true"
            existing = dict(run.data.params)
            self._logged_epochs = {int(m.step) for m in self.client.get_metric_history(self.run_id, EPOCH_MARKER)}
            if not self.final_logged and run.info.status != "RUNNING":
                self.client.update_run(self.run_id, status="RUNNING")
        else:
            run = self.client.create_run(experiment_id, run_name=run_name or configuration.get("id"), tags=all_tags)
            self.run_id = run.info.run_id
            existing = {}
        if params is None:
            params = run_params(run_config, extra_params)
        new_params, conflicts = {}, {}
        for key, value in params.items():
            if key not in existing:
                new_params[key] = value
            elif existing[key] != value:
                conflicts[f"sms.param_conflict.{key}"] = value[:5000]
        self._log_batch(params=new_params, tags={**all_tags, **conflicts})
        if artifact_dir is not None:
            self._log_files(Path(artifact_dir), ["config.json"], "run", overwrite=False)
        return self.run_id

    def _experiment_id(self) -> str:
        experiment = self.client.get_experiment_by_name(self.experiment_name)
        if experiment is not None:
            if getattr(experiment, "lifecycle_stage", "active") != "active":
                raise RuntimeError(f"experiment {self.experiment_name!r} is deleted; restore it in MLflow")
            return experiment.experiment_id
        try:
            return self.client.create_experiment(self.experiment_name)
        except Exception:
            experiment = self.client.get_experiment_by_name(self.experiment_name)  # concurrent creation
            if experiment is None:
                raise
            return experiment.experiment_id

    def log_epochs(self, history: Iterable[Mapping[str, Any]]) -> None:
        """Log every history entry whose epoch has not been recorded yet."""
        if self.run_id is None:
            return
        self._guard("epoch metric logging", lambda: self._log_epochs(list(history)))

    def _log_epochs(self, history):
        pending = [entry for entry in history if int(entry["epoch"]) not in self._logged_epochs]
        if not pending:
            return
        now = int(time.time() * 1000)
        metrics = [self.entities.Metric(key, value, now, int(entry["epoch"]))
                   for entry in pending for key, value in epoch_metrics(entry, self.epoch_mapping).items()]
        self._log_batch(metrics=metrics)
        self._logged_epochs.update(int(entry["epoch"]) for entry in pending)

    def log_final(self, result: Mapping[str, Any], directory: Path) -> None:
        """Final metrics, tags, artifacts and FINISHED status (idempotent)."""
        if self.run_id is None:
            return
        self._guard("final result logging", lambda: self._log_final(result, Path(directory)))

    def _log_final(self, result, directory):
        self._log_summary(final_metrics(result), history=result.get("history") or [],
                          tags={"sms.checkpoint_sha256": str(result.get("checkpoint_sha256", ""))},
                          files=[(directory, ["config.json", "history.json", "result.json"], "run")],
                          checkpoint=directory / "best.pt", checkpoint_sha256=result.get("checkpoint_sha256"))

    def log_summary(self, metrics: Mapping[str, float], *, history: Iterable[Mapping[str, Any]] = (),
                    tags: Mapping[str, str] | None = None,
                    files: Iterable[tuple[Path, list[str], str]] = (), checkpoint: Path | None = None,
                    checkpoint_sha256: str | None = None, status: str = "FINISHED") -> None:
        """Trainer-agnostic final logging: remaining epochs, summary metrics once, artifacts, status."""
        if self.run_id is None:
            return
        self._guard("final result logging", lambda: self._log_summary(
            metrics, history=list(history), tags=tags or {}, files=list(files), checkpoint=checkpoint,
            checkpoint_sha256=checkpoint_sha256, status=status))

    def _log_summary(self, metrics, *, history, tags, files, checkpoint, checkpoint_sha256, status="FINISHED"):
        self._log_epochs(history)
        if not self.final_logged:
            now = int(time.time() * 1000)
            self._log_batch(metrics=[self.entities.Metric(key, value, now, 0) for key, value in metrics.items()],
                            tags=tags)
        for directory, names, artifact_path in files:
            self._log_files(Path(directory), names, artifact_path, overwrite=not self.final_logged)
        if self.log_checkpoint and checkpoint is not None:
            self._log_checkpoint(Path(checkpoint), checkpoint_sha256)
        if not self.final_logged:
            self._log_batch(tags={FINAL_TAG: "true"})
            self.final_logged = True
        self.client.set_terminated(self.run_id, status=status)

    def log_files(self, files: Iterable[tuple[Path, list[str], str]]) -> None:
        """Upload ``(directory, names, artifact_path)`` groups (missing files are skipped)."""
        if self.run_id is None:
            return
        self._guard("artifact upload", lambda: [self._log_files(Path(d), names, path, overwrite=True)
                                                for d, names, path in files])

    def set_status(self, status: str) -> None:
        if self.run_id is None:
            return
        self._guard("status update", lambda: self.client.set_terminated(self.run_id, status=status))

    def _log_checkpoint(self, path: Path, expected_sha256: str | None) -> None:
        if not path.exists():
            LOGGER.warning("MLflow: checkpoint %s missing; not uploaded", path)
            return
        existing = {Path(item.path).name: item.file_size for item in self.client.list_artifacts(self.run_id, "checkpoints")}
        if existing.get(path.name) == path.stat().st_size:
            return
        if expected_sha256 and file_sha256(path) != expected_sha256:
            LOGGER.warning("MLflow: %s does not match the recorded checkpoint_sha256; not uploaded", path)
            return
        self.client.log_artifact(self.run_id, str(path), "checkpoints")

    def fail(self, exc: BaseException) -> None:
        """Mark the run FAILED (KILLED on interrupt). The run is reused on resume."""
        if self.run_id is None or self.final_logged:
            return
        status = "KILLED" if isinstance(exc, KeyboardInterrupt) else "FAILED"
        self._guard("failure status", lambda: (
            self._log_batch(tags={"sms.error": f"{type(exc).__name__}: {exc}"[:5000]}),
            self.client.set_terminated(self.run_id, status=status)))

    # -- low level ------------------------------------------------------------

    def _log_files(self, directory: Path, names: list[str], artifact_path: str, *, overwrite: bool) -> None:
        present = set()
        if not overwrite:
            present = {Path(item.path).name for item in self.client.list_artifacts(self.run_id, artifact_path)}
        for name in names:
            path = directory / name
            if path.exists() and name not in present:
                self.client.log_artifact(self.run_id, str(path), artifact_path)

    def _log_batch(self, *, metrics=(), params: Mapping[str, str] | None = None,
                   tags: Mapping[str, str] | None = None) -> None:
        params = [self.entities.Param(k, v) for k, v in (params or {}).items()]
        tags = [self.entities.RunTag(k, v) for k, v in (tags or {}).items()]
        metrics = list(metrics)
        while metrics or params or tags:
            self.client.log_batch(self.run_id, metrics=metrics[:BATCH_LIMITS["metrics"]],
                                  params=params[:BATCH_LIMITS["params"]], tags=tags[:BATCH_LIMITS["tags"]])
            metrics = metrics[BATCH_LIMITS["metrics"]:]
            params = params[BATCH_LIMITS["params"]:]
            tags = tags[BATCH_LIMITS["tags"]:]


# --------------------------------------------------------------------------- #
# Backfill CLI
# --------------------------------------------------------------------------- #

def sync_directory(directory: Path, tracker: TrainingTracker) -> str:
    """Replay an engine output directory (config/history/result JSON) into MLflow."""
    directory = Path(directory)
    run_config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    result_path = directory / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else None
    if result is not None and result.get("identity") != run_config.get("identity"):
        raise ValueError(f"{directory}: result.json identity differs from config.json")
    if tracker.start(run_config, tags={"sms.synced_from": "history"}, artifact_dir=directory) is None:
        return "failed"
    if result is not None:
        tracker.log_final(result, directory)
        return "completed" if tracker.enabled else "failed"
    history_path = directory / "history.json"
    if history_path.exists():
        tracker.log_epochs(json.loads(history_path.read_text(encoding="utf-8")))
    return "partial" if tracker.enabled else "failed"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backfill engine training outputs into MLflow.")
    sub = parser.add_subparsers(dest="command", required=True)
    sync = sub.add_parser("sync", help="sync <campaign>/models/<id> directories (reads JSON only)")
    sync.add_argument("directories", nargs="+", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not _truthy(os.environ.get("MLFLOW_TRACKING_ENABLED")):
        parser.error("set MLFLOW_TRACKING_ENABLED=true (and MLFLOW_TRACKING_URI) to sync")
    failures = 0
    for directory in args.directories:
        tracker = TrainingTracker.from_env()
        if not tracker.enabled:
            return 1
        state = sync_directory(directory, tracker)
        print(f"{directory}: {state} run_id={tracker.run_id}")
        failures += state == "failed"
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
