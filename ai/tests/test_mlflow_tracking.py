"""Unit tests for optional MLflow tracking (no torch, no GPU, no MLflow server)."""
import json
import logging
import subprocess
import sys
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import pytest

from sign_recognition.training import mlflow_tracking as mt
from sign_recognition.training.mlflow_tracking import TrainingTracker

AI = Path(__file__).resolve().parents[1]

Entities = SimpleNamespace(Metric=namedtuple("Metric", "key value timestamp step"),
                           Param=namedtuple("Param", "key value"),
                           RunTag=namedtuple("RunTag", "key value"))


class FakeClient:
    """In-memory stand-in for MlflowClient covering the calls the tracker makes."""

    def __init__(self):
        self.experiments = {}
        self.runs = {}
        self.calls = []
        self.fail_on = set()

    def _call(self, name):
        self.calls.append(name)
        if name in self.fail_on:
            raise ConnectionError(f"server down during {name}")

    def get_experiment_by_name(self, name):
        self._call("get_experiment_by_name")
        exp_id = self.experiments.get(name)
        return None if exp_id is None else SimpleNamespace(experiment_id=exp_id, lifecycle_stage="active")

    def create_experiment(self, name):
        self._call("create_experiment")
        self.experiments[name] = str(len(self.experiments) + 1)
        return self.experiments[name]

    def search_runs(self, experiment_ids, filter_string, max_results, order_by):
        self._call("search_runs")
        identity = filter_string.split("'")[1]
        return [SimpleNamespace(info=SimpleNamespace(run_id=run_id, status=run["status"]),
                                data=SimpleNamespace(tags=dict(run["tags"]), params=dict(run["params"])))
                for run_id, run in self.runs.items()
                if run["experiment"] in experiment_ids and run["tags"].get(mt.IDENTITY_TAG) == identity]

    def create_run(self, experiment_id, run_name, tags):
        self._call("create_run")
        run_id = f"run{len(self.runs) + 1}"
        self.runs[run_id] = {"experiment": experiment_id, "name": run_name, "status": "RUNNING",
                             "tags": dict(tags), "params": {}, "metrics": [], "artifacts": {}}
        return SimpleNamespace(info=SimpleNamespace(run_id=run_id))

    def get_metric_history(self, run_id, key):
        self._call("get_metric_history")
        return [m for m in self.runs[run_id]["metrics"] if m.key == key]

    def update_run(self, run_id, status):
        self._call("update_run")
        self.runs[run_id]["status"] = status

    def log_batch(self, run_id, metrics=(), params=(), tags=()):
        self._call("log_batch")
        run = self.runs[run_id]
        for param in params:
            if param.key in run["params"] and run["params"][param.key] != param.value:
                raise ValueError("MLflow params are immutable")
            run["params"][param.key] = param.value
        run["tags"].update({tag.key: tag.value for tag in tags})
        run["metrics"].extend(metrics)

    def list_artifacts(self, run_id, path):
        self._call("list_artifacts")
        return [SimpleNamespace(path=f"{path}/{name}", file_size=size)
                for (folder, name), size in self.runs[run_id]["artifacts"].items() if folder == path]

    def log_artifact(self, run_id, local_path, artifact_path):
        self._call("log_artifact")
        path = Path(local_path)
        self.runs[run_id]["artifacts"][(artifact_path, path.name)] = path.stat().st_size

    def set_terminated(self, run_id, status):
        self._call("set_terminated")
        self.runs[run_id]["status"] = status


def tracker(client, **kwargs):
    return TrainingTracker(client, entities=Entities, experiment_name="sms-test", **kwargs)


def run_config(identity="abc123", **configuration):
    config = {"id": "tcn-sentence-seed42", "architecture": "tcn", "task": "sentence", "ablation": "baseline",
              "seed": 42, "epochs": 3, "patience": 4, "mixture": "extracted", "fps": 15, "batch_size": 8,
              "precision": "fp32", "lr": .0003, "weight_decay": .0001, "max_signer": 17,
              "model_args": {"hidden_size": 192, "input_size": 465, "dropout": .2},
              "manifest_sha256": "f" * 64, **configuration}
    return {"identity": identity, "configuration": config, "vocabulary": {"가다": 1, "병원": 2},
            "model_args": {"hidden_size": 192, "num_layers": 4, "dilations": [1, 2, 4, 8], "input_size": 465,
                           "dropout": .2},
            "environment": {"python": "3.12.13", "torch": "2.5.1", "numpy": "1.26.4", "cuda_build": None,
                            "cuda_available": False, "cuda_devices": []},
            "train_count": 10, "selection_count": 4, "word_train_count": 0, "word_vocabulary": {}}


def epoch(n, **extra):
    return {"epoch": n, "loss": 1. / n, "selection_wer": .5 / n, "selection_multi_wer": .6 / n,
            "selection_exact": .1 * n, "wall_sec": 2.5, "source_exposure": {"mediapipe": 10},
            "peak_vram_bytes": None, **extra}


def result_for(config, history, best_epoch=2, sha="0" * 64):
    summary = {"n": 4, "oov": 0, "all": {"wer": .25, "sentence_exact_match": .5, "sentences": 4,
                                         "aligned_token_macro_f1_ref_supported": .7},
               "multi": {"wer": .3, "sentence_exact_match": .4}, "batch1_ms": {"p50": 3., "p95": 5., "samples": 4}}
    return {"identity": config["identity"], "configuration": config["configuration"], "history": history,
            "best_epoch": best_epoch, "checkpoint_sha256": sha, "checkpoint_bytes": 1234, "parameters": 5678,
            "train_samples": 10, "word_train_samples": 0, "word_test_evidence": {},
            "test_evidence": {"mediapipe": {"selection": summary, "test": summary,
                                            "partial_test": {"status": "no_evaluable_samples", "n": 0}}}}


def write_run_dir(directory, config, history, result=None, checkpoint=b"weights"):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config))
    (directory / "history.json").write_text(json.dumps(history))
    (directory / "best.pt").write_bytes(checkpoint)
    if result is not None:
        (directory / "result.json").write_text(json.dumps(result))
    return directory


def metric_steps(client, run_id, key):
    return [m.step for m in client.runs[run_id]["metrics"] if m.key == key]


# --- enablement ---------------------------------------------------------------

def test_disabled_by_default_is_a_noop_and_never_imports_mlflow():
    code = ("import sys; from sign_recognition.training.mlflow_tracking import TrainingTracker as T;"
            "t=T.from_env({}); t.start({'identity':'x'}); t.log_epochs([{'epoch':1,'loss':1.}]);"
            "t.log_final({}, '.'); t.fail(RuntimeError());"
            "print(t.enabled, t.run_id, 'mlflow' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], cwd=AI, capture_output=True, text=True, check=True,
                         env={"PYTHONPATH": str(AI), "PATH": ""})
    assert out.stdout.split() == ["False", "None", "False"]


@pytest.mark.parametrize("value", ["", "false", "0", "no", "off"])
def test_falsy_flags_disable(value):
    assert not TrainingTracker.from_env({"MLFLOW_TRACKING_ENABLED": value}).enabled


def test_missing_mlflow_disables_with_warning(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "mlflow", None)  # import mlflow -> ImportError
    with caplog.at_level(logging.WARNING):
        t = TrainingTracker.from_env({"MLFLOW_TRACKING_ENABLED": "true"})
    assert not t.enabled
    assert "unavailable" in caplog.text
    t.start(run_config())  # still a no-op
    assert t.run_id is None


def test_env_configuration_is_used(monkeypatch):
    pytest.importorskip("mlflow")
    seen = {}
    t = TrainingTracker.from_env({"MLFLOW_TRACKING_ENABLED": "TRUE", "MLFLOW_TRACKING_URI": "http://gpu-host:5001",
                                  "MLFLOW_EXPERIMENT_NAME": "custom", "SMS_MLFLOW_LOG_CHECKPOINT": "1"},
                                 client_factory=lambda uri: seen.setdefault("uri", uri) and FakeClient())
    assert t.enabled and t.experiment_name == "custom" and t.log_checkpoint
    assert seen["uri"] == "http://gpu-host:5001"
    default = TrainingTracker.from_env({"MLFLOW_TRACKING_ENABLED": "on"}, client_factory=lambda uri: FakeClient())
    assert default.tracking_uri == mt.DEFAULT_TRACKING_URI
    assert default.experiment_name == mt.DEFAULT_EXPERIMENT_NAME and not default.log_checkpoint


# --- failure handling ---------------------------------------------------------

def test_unreachable_server_on_start_disables_without_raising(caplog):
    client = FakeClient()
    client.fail_on = {"get_experiment_by_name"}
    t = tracker(client)
    with caplog.at_level(logging.WARNING):
        assert t.start(run_config()) is None
    assert not t.enabled and "tracking disabled" in caplog.text
    t.log_epochs([epoch(1)])
    t.log_final(result_for(run_config(), [epoch(1)]), Path("."))
    t.fail(RuntimeError("boom"))
    assert client.calls == ["get_experiment_by_name"]


def test_failure_mid_training_stops_tracking_but_not_training(tmp_path):
    client = FakeClient()
    t = tracker(client)
    t.start(run_config())
    client.fail_on = {"log_batch"}
    t.log_epochs([epoch(1)])  # must not raise
    assert not t.enabled
    calls = len(client.calls)
    t.log_epochs([epoch(1), epoch(2)])
    assert len(client.calls) == calls


def test_real_mlflow_unreachable_server_fails_fast(monkeypatch):
    pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "3")
    t = TrainingTracker.from_env({"MLFLOW_TRACKING_ENABLED": "true", "MLFLOW_TRACKING_URI": "http://127.0.0.1:9"})
    assert t.enabled  # client construction does not contact the server
    assert t.start(run_config()) is None
    assert not t.enabled


# --- params / metrics ---------------------------------------------------------

def test_params_come_from_recorded_values_only():
    client = FakeClient()
    t = tracker(client)
    rows = [{"source": "mediapipe", "signer_id": "REAL01", "alternate": {"source": "dwpose"}},
            {"source": "mediapipe", "signer_id": "REAL02"}]
    t.start(run_config(), extra_params={"device": "cpu", "optimizer.lr": .0003, "unset": None,
                                        **mt.data_params(rows, {"mediapipe": {}, "dwpose": {}})})
    params = client.runs[t.run_id]["params"]
    for key, value in {"architecture": "tcn", "id": "tcn-sentence-seed42", "seed": "42", "task": "sentence",
                       "epochs": "3", "lr": "0.0003", "weight_decay": "0.0001", "batch_size": "8", "fps": "15",
                       "model_args.hidden_size": "192", "model_args.dilations": "[1, 2, 4, 8]",
                       "data.identity": "abc123", "data.train_count": "10", "manifest_sha256": "f" * 64,
                       "env.torch": "2.5.1", "device": "cpu", "optimizer.lr": "0.0003",
                       "data.train_sources": '["dwpose", "mediapipe"]',
                       "data.evaluation_sources": '["dwpose", "mediapipe"]',
                       "data.train_signers": '["REAL01", "REAL02"]'}.items():
        assert params[key] == value, key
    assert json.loads(params["model_args"])["num_layers"] == 4  # effective model args, not raw config
    assert "unset" not in params and "word_manifest_sha256" not in params
    tags = client.runs[t.run_id]["tags"]
    assert tags[mt.IDENTITY_TAG] == "abc123" and tags["sms.config_id"] == "tcn-sentence-seed42"
    assert client.runs[t.run_id]["name"] == "tcn-sentence-seed42"


def test_data_params_never_raises():
    assert mt.data_params([object()], None) == {}


def test_epoch_metrics_use_epoch_as_step_and_skip_missing_values():
    client = FakeClient()
    t = tracker(client)
    t.start(run_config())
    t.log_epochs([epoch(1), epoch(2, peak_vram_bytes=2048, word_loss=.9, word_source_exposure={"a": 1})])
    metrics = {(m.key, m.step): m.value for m in client.runs[t.run_id]["metrics"]}
    assert metrics[("train_loss", 1)] == 1. and metrics[("train_loss", 2)] == .5
    assert metrics[("val_wer", 2)] == .25 and metrics[("val_multi_wer", 2)] == .3
    assert metrics[("val_exact_match", 2)] == .2 and metrics[("epoch_wall_sec", 1)] == 2.5
    assert metrics[("peak_vram_bytes", 2)] == 2048 and ("peak_vram_bytes", 1) not in metrics
    assert metrics[("word_train_loss", 2)] == .9 and ("word_train_loss", 1) not in metrics
    assert not any(key.startswith(("test", "final")) for key, _ in metrics)  # validation only per epoch


def test_epochs_are_not_logged_twice():
    client = FakeClient()
    t = tracker(client)
    t.start(run_config())
    history = [epoch(1)]
    t.log_epochs(history)
    history.append(epoch(2))
    t.log_epochs(history)
    t.log_epochs(history)
    assert metric_steps(client, t.run_id, "train_loss") == [1, 2]


# --- resume -------------------------------------------------------------------

def test_resume_reuses_run_and_backfills_only_missing_epochs():
    client = FakeClient()
    first = tracker(client)
    first.start(run_config(), extra_params={"device": "cuda"})
    first.log_epochs([epoch(1), epoch(2)])
    first.fail(RuntimeError("preempted"))
    assert client.runs[first.run_id]["status"] == "FAILED"

    resumed = tracker(client)
    resumed.start(run_config(), extra_params={"device": "cpu"})  # resumed on another device
    assert resumed.run_id == first.run_id and len(client.runs) == 1
    assert client.runs[first.run_id]["status"] == "RUNNING"
    resumed.log_epochs([epoch(1), epoch(2), epoch(3)])  # history restored from last.pt
    assert metric_steps(client, first.run_id, "train_loss") == [1, 2, 3]
    run = client.runs[first.run_id]
    assert run["params"]["device"] == "cuda" and run["tags"]["sms.param_conflict.device"] == "cpu"


def test_different_identity_creates_a_new_run():
    client = FakeClient()
    tracker(client).start(run_config("one"))
    tracker(client).start(run_config("two"))
    assert len(client.runs) == 2


def test_keyboard_interrupt_marks_killed():
    client = FakeClient()
    t = tracker(client)
    t.start(run_config())
    t.fail(KeyboardInterrupt())
    assert client.runs[t.run_id]["status"] == "KILLED"


# --- final results / artifacts ------------------------------------------------

def test_final_metrics_names_separate_validation_and_test():
    config = run_config()
    metrics = mt.final_metrics(result_for(config, [epoch(1), epoch(2)]))
    assert metrics["best_epoch"] == 2 and metrics["model_parameter_count"] == 5678
    assert metrics["checkpoint_bytes"] == 1234 and metrics["epochs_completed"] == 2
    assert metrics["best_val_wer"] == .25 and metrics["best_val_multi_wer"] == .3
    assert metrics["final/selection/mediapipe/wer"] == .25
    assert metrics["final/test/mediapipe/wer"] == .25 and metrics["final/test/mediapipe/exact_match"] == .5
    assert metrics["final/test/mediapipe/multi_wer"] == .3
    assert metrics["final/test/mediapipe/batch1_p95_ms"] == 5.
    assert metrics["final/partial_test/mediapipe/n"] == 0
    word = mt.final_metrics({**result_for(config, []),
                             "word_test_evidence": {"mediapipe": {"test": {"n": 3, "accuracy": .9, "macro_f1": .8}}}})
    assert word["final/word_test/mediapipe/accuracy"] == .9


def test_final_logging_is_idempotent_and_logs_artifacts(tmp_path):
    config = run_config()
    history = [epoch(1), epoch(2)]
    directory = write_run_dir(tmp_path / "run", config, history, result_for(config, history))
    result = json.loads((directory / "result.json").read_text())
    client = FakeClient()
    t = tracker(client)
    t.start(config, artifact_dir=directory)
    assert set(client.runs[t.run_id]["artifacts"]) == {("run", "config.json")}
    t.log_final(result, directory)
    run = client.runs[t.run_id]
    assert run["status"] == "FINISHED" and run["tags"][mt.FINAL_TAG] == "true"
    assert run["tags"]["sms.checkpoint_sha256"] == "0" * 64
    assert set(run["artifacts"]) == {("run", "config.json"), ("run", "history.json"), ("run", "result.json")}
    count = len(run["metrics"])
    uploads = client.calls.count("log_artifact")

    again = tracker(client)  # e.g. train.py rerun on a completed result.json
    again.start(config, artifact_dir=directory)
    again.log_final(result, directory)
    assert again.run_id == t.run_id and len(run["metrics"]) == count
    assert client.calls.count("log_artifact") == uploads  # nothing re-uploaded


def test_checkpoint_upload_is_opt_in_and_checksum_verified(tmp_path):
    config = run_config()
    history = [epoch(1)]
    directory = write_run_dir(tmp_path / "run", config, history)
    good = result_for(config, history, best_epoch=1, sha=mt.file_sha256(directory / "best.pt"))

    off = FakeClient()
    t = tracker(off)
    t.start(config)
    t.log_final(good, directory)
    assert ("checkpoints", "best.pt") not in off.runs[t.run_id]["artifacts"]

    on = FakeClient()
    t = tracker(on, log_checkpoint=True)
    t.start(config)
    t.log_final(good, directory)
    assert on.runs[t.run_id]["artifacts"][("checkpoints", "best.pt")] == len(b"weights")
    assert (directory / "best.pt").read_bytes() == b"weights"  # never moved or modified

    mismatch = FakeClient()
    t = tracker(mismatch, log_checkpoint=True)
    t.start(config)
    t.log_final(result_for(config, history, best_epoch=1, sha="1" * 64), directory)
    assert ("checkpoints", "best.pt") not in mismatch.runs[t.run_id]["artifacts"]


# --- backfill -----------------------------------------------------------------

def test_sync_directory_backfills_after_outage(tmp_path):
    config = run_config()
    history = [epoch(1), epoch(2)]
    partial = write_run_dir(tmp_path / "partial", config, history)
    client = FakeClient()
    assert mt.sync_directory(partial, tracker(client)) == "partial"
    run_id = next(iter(client.runs))
    assert metric_steps(client, run_id, "train_loss") == [1, 2]
    assert client.runs[run_id]["status"] == "RUNNING"

    history.append(epoch(3))
    write_run_dir(partial, config, history, result_for(config, history))
    assert mt.sync_directory(partial, tracker(client)) == "completed"
    assert metric_steps(client, run_id, "train_loss") == [1, 2, 3]
    assert client.runs[run_id]["status"] == "FINISHED" and len(client.runs) == 1


def test_sync_directory_rejects_mismatched_result(tmp_path):
    config = run_config()
    directory = write_run_dir(tmp_path / "run", config, [], result_for(run_config("other"), []))
    with pytest.raises(ValueError):
        mt.sync_directory(directory, tracker(FakeClient()))


# --- real MLflow (local sqlite store, no server) ------------------------------

def test_real_mlflow_end_to_end(tmp_path, monkeypatch):
    pytest.importorskip("mlflow")
    pytest.importorskip("sqlalchemy")  # sqlite store needs the full mlflow package
    from mlflow.tracking import MlflowClient
    monkeypatch.chdir(tmp_path)  # default artifact root ./mlruns
    env = {"MLFLOW_TRACKING_ENABLED": "true", "MLFLOW_TRACKING_URI": f"sqlite:///{tmp_path / 'mlflow.db'}",
           "MLFLOW_EXPERIMENT_NAME": "sms-test", "SMS_MLFLOW_LOG_CHECKPOINT": "true"}
    config = run_config()
    history = [epoch(1), epoch(2, peak_vram_bytes=10)]
    directory = write_run_dir(tmp_path / "models/tcn", config, history[:1])

    first = TrainingTracker.from_env(env)
    first.start(config, extra_params={"device": "cpu"}, artifact_dir=directory)
    first.log_epochs(history[:1])
    first.fail(RuntimeError("interrupted"))

    write_run_dir(directory, config, history, checkpoint=b"best-weights")
    result = result_for(config, history, sha=mt.file_sha256(directory / "best.pt"))
    (directory / "result.json").write_text(json.dumps(result))
    resumed = TrainingTracker.from_env(env)
    resumed.start(config, extra_params={"device": "cpu"}, artifact_dir=directory)
    resumed.log_epochs(history)
    resumed.log_final(result, directory)
    assert resumed.enabled and resumed.run_id == first.run_id

    client = MlflowClient(env["MLFLOW_TRACKING_URI"])
    run = client.get_run(first.run_id)
    assert run.info.status == "FINISHED" and run.data.params["architecture"] == "tcn"
    assert [m.step for m in client.get_metric_history(run.info.run_id, "train_loss")] == [1, 2]
    assert run.data.metrics["final/test/mediapipe/wer"] == .25
    names = {a.path for a in client.list_artifacts(run.info.run_id, "run")}
    assert names == {"run/config.json", "run/history.json", "run/result.json"}
    assert [a.path for a in client.list_artifacts(run.info.run_id, "checkpoints")] == ["checkpoints/best.pt"]
    experiment = client.get_experiment_by_name("sms-test")
    assert len(client.search_runs([experiment.experiment_id])) == 1
