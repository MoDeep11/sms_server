"""A new GPU seed42 must preserve the completed CPU experiment and start fresh."""

import importlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "ai/scripts"))
runner = importlib.import_module("run_stgcn_gpu_seed42")


def test_new_training_changes_only_output_and_device_without_initializing_cpu_weights(
    tmp_path,
):
    new = runner.training_args(tmp_path / "gpu")
    old = list(map(str, runner.common.train_args(tmp_path / "gpu", 42)))
    assert new[new.index("--device") + 1] == "cuda"
    new[new.index("--device") + 1] = "cpu"
    assert new == old
    assert "--resume" not in new and "--init-isolated-checkpoint" not in new
    assert runner.OUTPUT != runner.BASELINE
    assert not runner.RUN.is_relative_to(runner.BASELINE)


def test_preservation_rejects_modified_previous_result(tmp_path, monkeypatch):
    old = tmp_path / "old.pt"
    old.write_bytes(b"completed model")
    record = tmp_path / "preservation.json"
    record.write_text(
        json.dumps({"files": [{"path": str(old), "sha256": runner.sha(old)}]})
    )
    monkeypatch.setattr(runner, "PRESERVATION", record)
    runner.verify_preservation()
    old.write_bytes(b"overwritten model")
    with pytest.raises(ValueError, match="preserved result changed"):
        runner.verify_preservation()


def test_cpu_gpu_config_guard_allows_hardware_change_but_refuses_new_budget_or_transfer(
    tmp_path, monkeypatch
):
    baseline = tmp_path / "runs/stgcn/seed-42"
    baseline.mkdir(parents=True)
    old = {
        "output": "cpu",
        "device": "cpu",
        "device_resolved": "cpu",
        "resume": "cpu/last.pt",
        "epochs": 60,
        "seed": 42,
        "batch_size": 16,
        "lr": 0.0003,
        "init_isolated_checkpoint": None,
        "transfer": None,
    }
    (baseline / "config.json").write_text(json.dumps(old))
    monkeypatch.setattr(runner, "BASELINE", tmp_path)
    new = {
        **old,
        "output": "gpu",
        "device": "cuda",
        "device_resolved": "cuda",
        "resume": None,
    }
    runner.verify_learning_settings(new)
    with pytest.raises(ValueError, match="learning settings changed"):
        runner.verify_learning_settings({**new, "epochs": 100})
    with pytest.raises(ValueError, match="learning settings changed"):
        runner.verify_learning_settings(
            {**new, "init_isolated_checkpoint": "cpu/best.pt"}
        )
