"""Train-only recovery must preserve data, provenance and final-test barriers."""
import copy
import json
import sys

import pytest
import torch

from cv_pipeline import recover_stgcn_diagnostic
from cv_pipeline.sentence_runtime import preflight, load_sentence_checkpoint
from cv_pipeline.sequence import (CTCSignRecognizer, TASK, SENTENCE_PIPELINE_VERSION,
    SentenceFeatureDataset, file_sha256, sentence_provenance)
from test_sentence_bilstm import VOCAB, record, write_manifest, write_features


def source_checkpoint(root):
    item = record(glosses=["나"])
    manifest = write_manifest(root, [item])
    write_features(root, item)
    dataset = SentenceFeatureDataset(manifest, "train", VOCAB)
    fingerprint = preflight(dataset)["feature_set_sha256"]
    args = {"model_contract_version": "sms-stgcn-ctc-v1", "node_width": 8,
            "num_layers": 1, "kernel_size": 3, "dilations": [1],
            "global_width": 8, "fusion_width": 8, "dropout": .3}
    model = CTCSignRecognizer("stgcn", args, len(VOCAB))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.ctc_head.bias[:] = torch.tensor([-20., 20., -20.])
    config = {"manifest": str(manifest), "diagnostic_samples": 1,
              "feature_sets": {"train": fingerprint}, "seed": 42,
              "lr": .0003, "weight_decay": .0001, "batch_size": 1}
    state = {"model_name": "stgcn", "model_args": args, "model_state": model.state_dict(),
             "task": TASK, "pipeline_version": SENTENCE_PIPELINE_VERSION,
             "gloss_to_id": VOCAB, "epoch": 400, "config": config,
             "provenance": sentence_provenance(manifest, VOCAB)}
    path = root / "source.pt"
    torch.save(state, path)
    return path, state


def test_formal_checkpoint_cannot_be_used_for_diagnostic_recovery(tmp_path):
    _, state = source_checkpoint(tmp_path)
    state["config"]["diagnostic_samples"] = 0
    with pytest.raises(ValueError, match="diagnostic checkpoint"):
        recover_stgcn_diagnostic.recovery_model(state)


def test_train_only_recovery_produces_replayable_gate_without_mutating_source(tmp_path, monkeypatch):
    source, _ = source_checkpoint(tmp_path)
    original_hash = file_sha256(source)
    out = tmp_path / "recovered"
    args = ["recover_stgcn_diagnostic", "--source-checkpoint", str(source),
            "--output", str(out), "--epochs", "2"]
    monkeypatch.setattr(sys, "argv", args)
    recover_stgcn_diagnostic.main()
    gate = json.loads((out / "gate.json").read_text())
    assert gate["passed"] and gate["diagnostic_only"] and gate["metrics"]["wer"] == 0
    assert gate["source"]["source_checkpoint_sha256"] == original_hash
    assert gate["source"]["source_epoch"] == 400
    assert gate["predictions"][0]["reference_glosses"] == gate["predictions"][0]["predicted_glosses"] == ["나"]
    _, checkpoint = load_sentence_checkpoint(out / "best.pt", torch.device("cpu"))
    assert checkpoint["config"]["diagnostic_samples"] == 1  # final protocol rejects diagnostics
    assert checkpoint["model_args"]["dropout"] == 0 and checkpoint["config"]["weight_decay"] == 0
    assert file_sha256(source) == original_hash
    history = (out / "history.json").read_bytes()
    recover_stgcn_diagnostic.main()  # completed recovery revalidates rather than retraining
    assert (out / "history.json").read_bytes() == history
    args += ["--target-wer", ".1"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(ValueError, match="contract changed"):
        recover_stgcn_diagnostic.main()


def test_different_diagnostic_features_cannot_silently_replace_failed_cases(tmp_path, monkeypatch):
    source, state = source_checkpoint(tmp_path)
    state = copy.deepcopy(state)
    state["config"]["feature_sets"]["train"] = "changed-feature-set"
    torch.save(state, source)
    output = tmp_path / "wrong-data"
    monkeypatch.setattr(sys, "argv", ["recover_stgcn_diagnostic", "--source-checkpoint", str(source), "--output", str(output)])
    with pytest.raises(ValueError, match="exactly the original"):
        recover_stgcn_diagnostic.main()
    assert not output.exists()
