"""CPU regression tests: engine.run_training with MLflow tracking off, on, failing and resumed.

Uses a tiny synthetic memmap cache, so no GPU and no real data are needed.
"""
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

from sign_recognition.training import engine  # noqa: E402
from sign_recognition.training import mlflow_tracking as mt  # noqa: E402

VOCABULARY = {"가다": 1, "병원": 2}
SEQUENCES = [["가다"], ["병원"], ["가다", "병원"], ["병원", "가다"]]


def make_rows(cache: Path, signer: str, split: str, frames: int = 12):
    cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(signer[4:]))
    total = frames * len(SEQUENCES)
    features = rng.random((total, 465), dtype=np.float32)
    aux = np.stack([np.full(total, -1, np.float32), np.ones(total, np.float32)], 1)
    np.save(cache / "features.npy", features)
    np.save(cache / "aux.npy", aux)
    return [{"sample_id": f"{signer}_{i}_F", "sample_uid": f"{signer}_{i}", "signer_id": signer, "angle": "F",
             "glosses": glosses, "source": "mediapipe", "question": -1, "split": split, "cache": str(cache),
             "frames": frames, "start": i * frames, "end": (i + 1) * frames}
            for i, glosses in enumerate(SEQUENCES)]


@pytest.fixture
def data(tmp_path):
    train = make_rows(tmp_path / "cache/train", "REAL01", "train")
    calibration = make_rows(tmp_path / "cache/cal", "REAL06", "calibration")
    selection = make_rows(tmp_path / "cache/sel", "REAL08", "selection")
    test = make_rows(tmp_path / "cache/test", "REAL17", "test")
    evaluation = {"mediapipe": {"calibration": calibration, "selection": selection, "test": test,
                                "partial_test": []}}
    return train, selection, evaluation


def config(epochs=2):
    return {"id": "tcn-sentence-seed42", "architecture": "tcn", "task": "sentence", "ablation": "baseline",
            "seed": 42, "epochs": epochs, "patience": 10, "mixture": "extracted", "fps": 15, "batch_size": 8,
            "precision": "fp32", "lr": .0003, "weight_decay": .0001, "max_signer": 17,
            "model_args": {"hidden_size": 16, "num_layers": 2, "dilations": [1, 2], "input_size": 465,
                           "dropout": .2}}


def run(campaign: Path, data, monkeypatch, env=None):
    for key in ("MLFLOW_TRACKING_ENABLED", "MLFLOW_TRACKING_URI", "MLFLOW_EXPERIMENT_NAME",
                "SMS_MLFLOW_LOG_CHECKPOINT"):
        monkeypatch.delenv(key, raising=False)
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(engine, "CAMPAIGN", campaign)
    torch.set_num_threads(1)
    train, validation, evaluation = data
    return engine.run_training(config(), train, validation, evaluation, VOCABULARY, "cpu")


def comparable(result):
    history = [{k: v for k, v in h.items() if k != "wall_sec"} for h in result["history"]]
    return history, result["best_epoch"], result["parameters"], result["identity"]


def best_state(campaign):
    return torch.load(campaign / "models/tcn-sentence-seed42/best.pt", map_location="cpu",
                      weights_only=False)["model"]


def sqlite_env(tmp_path):
    pytest.importorskip("mlflow")
    pytest.importorskip("sqlalchemy")
    return {"MLFLOW_TRACKING_ENABLED": "true", "MLFLOW_TRACKING_URI": f"sqlite:///{tmp_path / 'mlflow.db'}",
            "MLFLOW_EXPERIMENT_NAME": "sms-engine-test"}


def mlflow_runs(env):
    from mlflow.tracking import MlflowClient
    client = MlflowClient(env["MLFLOW_TRACKING_URI"])
    experiment = client.get_experiment_by_name(env["MLFLOW_EXPERIMENT_NAME"])
    return client, ([] if experiment is None else client.search_runs([experiment.experiment_id]))


def test_disabled_tracking_trains_and_writes_the_usual_outputs(tmp_path, data, monkeypatch):
    result = run(tmp_path / "campaign", data, monkeypatch)
    directory = tmp_path / "campaign/models/tcn-sentence-seed42"
    assert {p.name for p in directory.iterdir()} >= {"best.pt", "last.pt", "config.json", "history.json",
                                                     "result.json", "evaluation"}
    assert [h["epoch"] for h in result["history"]] == [1, 2]
    assert not list(directory.glob("*mlflow*"))


def test_tracking_does_not_change_training_results(tmp_path, data, monkeypatch):
    baseline = run(tmp_path / "off", data, monkeypatch)
    env = sqlite_env(tmp_path)
    monkeypatch.chdir(tmp_path)
    tracked = run(tmp_path / "on", data, monkeypatch, env)
    assert comparable(tracked) == comparable(baseline)
    # batch1_ms is wall-clock latency and naturally differs between runs.
    assert _strip_latency(tracked["test_evidence"]) == _strip_latency(baseline["test_evidence"])
    off, on = best_state(tmp_path / "off"), best_state(tmp_path / "on")
    assert off.keys() == on.keys() and all(torch.equal(off[k], on[k]) for k in off)

    client, runs = mlflow_runs(env)
    assert len(runs) == 1
    found = runs[0]
    assert found.info.status == "FINISHED"
    assert found.data.tags[mt.IDENTITY_TAG] == tracked["identity"]
    assert found.data.params["architecture"] == "tcn" and found.data.params["device"] == "cpu"
    assert found.data.params["optimizer"] == "AdamW" and found.data.params["train.batch_size"] == "8"
    assert found.data.params["data.train_signers"] == '["REAL01"]'
    losses = client.get_metric_history(found.info.run_id, "train_loss")
    assert [(m.step, m.value) for m in losses] == [(h["epoch"], h["loss"]) for h in tracked["history"]]
    assert found.data.metrics["best_epoch"] == tracked["best_epoch"]
    assert found.data.metrics["model_parameter_count"] == tracked["parameters"]
    assert "final/test/mediapipe/wer" in found.data.metrics


def _strip_latency(evidence):
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items() if k != "batch1_ms"}
        return value
    return clean(evidence)


def test_unreachable_server_does_not_affect_training(tmp_path, data, monkeypatch):
    baseline = run(tmp_path / "off", data, monkeypatch)
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "3")
    pytest.importorskip("mlflow")
    tracked = run(tmp_path / "down", data, monkeypatch,
                  {"MLFLOW_TRACKING_ENABLED": "true", "MLFLOW_TRACKING_URI": "http://127.0.0.1:9"})
    assert comparable(tracked) == comparable(baseline)


def test_resume_after_crash_reuses_run_without_duplicate_epochs(tmp_path, data, monkeypatch):
    env = sqlite_env(tmp_path)
    monkeypatch.chdir(tmp_path)
    campaign = tmp_path / "campaign"
    original = engine.predict
    calls = {"n": 0}

    def crash_on_second_validation(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated preemption")
        return original(*args, **kwargs)

    monkeypatch.setattr(engine, "predict", crash_on_second_validation)
    with pytest.raises(RuntimeError, match="preemption"):
        run(campaign, data, monkeypatch, env)
    client, runs = mlflow_runs(env)
    assert len(runs) == 1 and runs[0].info.status == "FAILED"
    run_id = runs[0].info.run_id
    assert [m.step for m in client.get_metric_history(run_id, "train_loss")] == [1]

    monkeypatch.setattr(engine, "predict", original)
    result = run(campaign, data, monkeypatch, env)  # resumes from last.pt
    assert [h["epoch"] for h in result["history"]] == [1, 2]
    client, runs = mlflow_runs(env)
    assert len(runs) == 1 and runs[0].info.run_id == run_id and runs[0].info.status == "FINISHED"
    assert [m.step for m in client.get_metric_history(run_id, "train_loss")] == [1, 2]

    count = len(client.get_metric_history(run_id, "best_epoch"))
    again = run(campaign, data, monkeypatch, env)  # completed result.json path
    assert again == result
    client, runs = mlflow_runs(env)
    assert len(runs) == 1
    assert [m.step for m in client.get_metric_history(run_id, "train_loss")] == [1, 2]
    assert len(client.get_metric_history(run_id, "best_epoch")) == count


def test_completed_run_backfills_after_outage(tmp_path, data, monkeypatch):
    campaign = tmp_path / "campaign"
    result = run(campaign, data, monkeypatch)  # trained while tracking was off/unavailable
    env = sqlite_env(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert run(campaign, data, monkeypatch, env) == result
    client, runs = mlflow_runs(env)
    assert len(runs) == 1 and runs[0].info.status == "FINISHED"
    assert [m.step for m in client.get_metric_history(runs[0].info.run_id, "train_loss")] == [1, 2]
    names = {a.path for a in client.list_artifacts(runs[0].info.run_id, "run")}
    assert names == {"run/config.json", "run/history.json", "run/result.json"}
