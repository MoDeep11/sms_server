"""Queue safety and learning-contract checks without allocating CUDA."""
import importlib.util
import json
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("bilstm_gpu", ROOT / "ai/scripts/run_bilstm_gpu_campaign.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


@pytest.mark.parametrize("state,unit,ready", [
    ("running", "active", False), ("failed", "failed", False),
    ("completed", "active", False), ("completed", "failed", False),
    ("completed_with_input_failure", "inactive", True),
    ("completed", "inactive", True), ("", "inactive", False),
])
def test_dependency_must_succeed_and_service_must_exit(state, unit, ready):
    assert runner.dependency_ready({"status": state}, unit) == ready


def test_both_dependencies_must_finish_before_any_gpu_work(monkeypatch):
    def state(stgcn, tcn, active="inactive"):
        return [{"status": {"status": stgcn}, "service_state": "inactive"},
                {"status": {"status": tcn}, "service_state": active}]
    snapshots = iter([state("completed", "running", "active"),
                      state("completed", "failed", "failed"),
                      state("completed", "completed", "active"),
                      state("completed", "completed")])
    monkeypatch.setattr(runner, "dependency_snapshot", lambda: next(snapshots))
    events = []
    monkeypatch.setattr(runner, "status", lambda *a, **k: events.append(a[0]))
    monkeypatch.setattr(runner.time, "sleep", lambda seconds: events.append(seconds))
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: pytest.fail("GPU child while waiting"))
    runner.wait_for_dependency()
    assert events == ["waiting_for_stgcn_and_tcn", 60] * 3
    assert "torch" not in vars(runner)


def test_scratch_cuda_arguments_keep_original_bilstm_architecture_and_budget():
    for seed in runner.SEEDS:
        args = runner.training_args(seed, Path("new-run"))
        for key, value in {"--model": "bilstm", "--num-layers": "2", "--hidden-size": "256",
                           "--cpu-backend": "dense-directions-v1", "--epochs": "60",
                           "--batch-size": "16", "--lr": "0.0003", "--dropout": "0.3",
                           "--early-stopping": "10", "--device": "cuda", "--seed": str(seed)}.items():
            assert args[args.index(key) + 1] == value
        assert "--resume" not in args and "--init-isolated-checkpoint" not in args
        assert runner.OUTPUT != runner.BASELINE
    assert len(runner.DEPENDENCIES) == 2


def test_learning_contract_rejects_data_and_architecture_changes(tmp_path, monkeypatch):
    old = {"device": "cpu", "device_resolved": "cpu", "output": "old", "resume": "old/last.pt",
           "seed": 42, "batch_size": 16, "model_args": {"num_layers": 2},
           "feature_sets": {"train": "fixed"}, "transfer": None, "init_isolated_checkpoint": None}
    path = tmp_path / "runs/bilstm/seed-42/config.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(old))
    monkeypatch.setattr(runner, "BASELINE", tmp_path)
    current = {**old, "device": "cuda", "device_resolved": "cuda", "output": "new", "resume": None}
    runner.verify_learning(current, 42)
    for change in ({"batch_size": 8}, {"model_args": {"num_layers": 3}},
                   {"feature_sets": {"train": "changed"}}, {"init_isolated_checkpoint": "old/best.pt"}):
        with pytest.raises(ValueError, match="learning/data"):
            runner.verify_learning({**current, **change}, 42)


def test_actual_cpu_configs_are_compatible_with_gpu_contract():
    for seed in runner.SEEDS:
        old = runner.read(runner.BASELINE / f"runs/bilstm/seed-{seed}/config.json")
        runner.verify_learning({**old, "device": "cuda", "device_resolved": "cuda", "resume": None}, seed)


def test_preserved_cpu_model_and_shared_code_are_verified(tmp_path, monkeypatch):
    source = tmp_path / "ai/src/cv_pipeline"
    source.mkdir(parents=True)
    artifact = tmp_path / "old-best.pt"
    artifact.write_bytes(b"old weights")
    runtime = tmp_path / "runtime.py"
    runtime.write_text("# original runtime")
    record = tmp_path / "preserved.json"
    record.write_text(json.dumps({"files": [{"path": "old-best.pt", "sha256": runner.sha(artifact)}],
        "shared_source_sha256": {}, "bounded_runtime_sha256": runner.sha(runtime)}))
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "PRESERVATION", record)
    monkeypatch.setattr(runner, "RUNTIME", runtime)
    runner.verify_preservation()
    artifact.write_bytes(b"changed")
    with pytest.raises(ValueError, match="preserved CPU BiLSTM"):
        runner.verify_preservation()


def test_stage_marker_is_written_only_on_success_and_command_is_bound(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "OUTPUT", tmp_path)
    monkeypatch.setattr(runner, "status", lambda *a, **k: None)
    calls = []
    monkeypatch.setattr(runner.subprocess, "run", lambda command, **kw: calls.append(command))
    runner.run_step("train", ["python", "train", "--device", "cuda"])
    runner.run_step("train", ["python", "train", "--device", "cuda", "--resume", "last.pt"])
    assert len(calls) == 1
    with pytest.raises(ValueError, match="command changed"):
        runner.run_step("train", ["python", "train", "--device", "cpu"])
    def fail(*a, **k):
        raise subprocess.CalledProcessError(1, a[0])
    monkeypatch.setattr(runner.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        runner.run_step("test", ["python", "test"])
    assert not (tmp_path / "protocol/test.done.json").exists()
