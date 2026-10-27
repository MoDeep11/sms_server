"""The queued CUDA rerun must preserve CPU results and avoid active ST-GCN."""
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "ai/scripts"))
runner = importlib.import_module("run_tcn_gpu_campaign")


@pytest.mark.parametrize("state,active,ready", [
    ("running", "active", False), ("failed", "failed", False),
    ("completed", "active", False), ("completed_with_input_failure", "active", False),
    ("completed", "failed", False), ("completed", "inactive", True),
    ("completed_with_input_failure", "inactive", True), ("", "inactive", False),
])
def test_wait_for_the_entire_successful_dependency(state, active, ready):
    assert runner.dependency_ready({"status": state}, active) == ready


def test_waiting_loop_stays_lightweight_and_does_not_start_cuda(tmp_path, monkeypatch):
    path = tmp_path / "status.json"
    path.write_text("{}")
    monkeypatch.setattr(runner, "DEPENDENCY", path)
    states = iter([{"status": "running"}, {"status": "completed"}])
    monkeypatch.setattr(runner, "read", lambda _: next(states))
    units = iter(["active", "inactive"])
    monkeypatch.setattr(runner, "unit_state", lambda: next(units))
    events = []
    monkeypatch.setattr(runner, "status", lambda *a, **k: events.append(a))
    monkeypatch.setattr(runner.time, "sleep", lambda seconds: events.append(seconds))
    runner.wait_for_dependency()
    assert events == [("waiting_for_stgcn", "dependency"), 60]
    assert "torch" not in vars(runner)


def test_scratch_arguments_preserve_the_cpu_learning_budget():
    for seed in runner.SEEDS:
        args = runner.training_args(seed, Path("new-cuda-run"))
        assert args[args.index("--device") + 1] == "cuda"
        assert args[args.index("--seed") + 1] == str(seed)
        assert args[args.index("--epochs") + 1] == "60"
        assert args[args.index("--batch-size") + 1] == "16"
        assert "--resume" not in args and "--init-isolated-checkpoint" not in args
        assert runner.OUTPUT != runner.BASELINE


def test_learning_guard_rejects_transfer_or_hyperparameter_changes(tmp_path, monkeypatch):
    old = {"output": "old", "device": "cpu", "device_resolved": "cpu", "resume": None,
           "seed": 42, "epochs": 60, "batch_size": 16, "lr": .0003,
           "init_isolated_checkpoint": None, "transfer": None}
    path = tmp_path / "runs/tcn/seed-42/config.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(old))
    monkeypatch.setattr(runner, "BASELINE", tmp_path)
    actual = {**old, "output": "new", "device": "cuda", "device_resolved": "cuda"}
    runner.verify_learning(actual, 42)
    for bad in ({"epochs": 61}, {"batch_size": 8}, {"init_isolated_checkpoint": "old/best.pt"}):
        with pytest.raises(ValueError, match="learning/data"):
            runner.verify_learning({**actual, **bad}, 42)


def test_latency_refuses_other_gpu_jobs_and_insufficient_vram(monkeypatch):
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="12345\n"))
    with pytest.raises(RuntimeError, match="workload still active"):
        runner.require_idle_gpu()
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=""))
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **k: "6000\n")
    with pytest.raises(RuntimeError, match="8000 MiB"):
        runner.require_idle_gpu()
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **k: "12000\n")
    runner.require_idle_gpu()


def test_original_cpu_artifact_changes_are_rejected(tmp_path, monkeypatch):
    source = tmp_path / "ai/src/cv_pipeline"
    source.mkdir(parents=True)
    artifact = tmp_path / "old-best.pt"
    artifact.write_bytes(b"preserved weights")
    runtime = tmp_path / "runtime.py"
    runtime.write_text("# bounded cache")
    record = tmp_path / "preservation.json"
    record.write_text(json.dumps({"files": [{"path": "old-best.pt", "sha256": runner.sha(artifact)}],
        "shared_source_sha256": {}, "bounded_runtime_sha256": runner.sha(runtime)}))
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "PRESERVATION", record)
    monkeypatch.setattr(runner, "RUNTIME", runtime)
    runner.verify_preservation()
    artifact.write_bytes(b"overwritten")
    with pytest.raises(ValueError, match="preserved CPU TCN"):
        runner.verify_preservation()
