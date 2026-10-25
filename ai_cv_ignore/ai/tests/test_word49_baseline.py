from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from cv_pipeline.evaluate import run_evaluation
from cv_pipeline.model import GlossLSTM
from cv_pipeline.prepare_word49 import EXCLUSIONS


def test_semantic_exclusions_do_not_remove_remaining_correct_glosses() -> None:
    assert set(EXCLUSIONS) == {"WORD0005", "WORD1599", "WORD2553", "WORD2639"}
    assert not {"WORD1372", "WORD2481", "WORD1147"} & set(EXCLUSIONS)
    labels = ((Path(__file__).resolve().parents[3] / "ai") / "config/emergency49-semantic-v1-labels.txt").read_text().splitlines()
    assert len(labels) == len(set(labels)) == 49
    assert "다리" not in labels
    assert {"눈", "찔리다", "팔"} <= set(labels)


def test_word_target_recall_and_sample_predictions_are_not_diluted(tmp_path) -> None:
    root = tmp_path / "features"
    (root / "val").mkdir(parents=True)
    meta = {"schema_version": "test", "feature_version": "test", "target_frames": 3,
            "feature_dim": 4, "split_version": "official-v2", "label_to_id": {"a": 0, "b": 1}}
    (root / "metadata.json").write_text(json.dumps(meta))
    np.savez_compressed(root / "val/part-shard-00000.npz",
                        features=np.zeros((2, 3, 4), np.float32), frame_mask=np.ones((2, 3), bool),
                        labels=np.array([0, 1]), signer_ids=np.array(["P1", "P1"]),
                        sample_ids=np.array(["S1", "S2"]), word_ids=np.array(["W1", "W2"]),
                        angles=np.array(["F", "F"]), **{k: np.asarray(v) for k, v in meta.items() if k != "label_to_id"})
    args = {"input_size": 4, "num_classes": 2, "hidden_size": 4, "num_layers": 1}
    model = GlossLSTM(**args)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.head[1].bias[0] = 10
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"model_args": args, "model_state": model.state_dict(), "labels": meta}, checkpoint)
    output = tmp_path / "eval"
    result = run_evaluation(root, checkpoint, "val", output)
    rows = list(csv.DictReader((output / "per_word_id_target_recall.csv").open(encoding="utf-8-sig")))
    assert result["accuracy"] == 0.5
    assert [float(row["target_recall"]) for row in rows] == [1.0, 0.0]
    predictions = list(csv.DictReader((output / "predictions.csv").open(encoding="utf-8-sig")))
    assert [row["sample_id"] for row in predictions] == ["S1", "S2"]
    assert [row["prediction"] for row in predictions] == ["a", "a"]
