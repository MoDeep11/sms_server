from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from cv_pipeline.evaluate import run_evaluation
from cv_pipeline.model import GlossLSTM


def test_evaluation_rejects_split_version_mismatch(tmp_path) -> None:
    data_root = tmp_path / "data"
    (data_root / "val").mkdir(parents=True)
    metadata = {
        "schema_version": "schema", "feature_version": "features",
        "target_frames": 3, "feature_dim": 4,
        "split_version": "official-v2", "label_to_id": {"a": 0, "b": 1},
    }
    (data_root / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    np.savez_compressed(
        data_root / "val" / "part-shard-00000.npz",
        features=np.zeros((2, 3, 4), dtype=np.float32),
        frame_mask=np.ones((2, 3), dtype=bool), labels=np.array([0, 1]),
        signer_ids=np.array(["s1", "s1"]), sample_ids=np.array(["x", "y"]),
        word_ids=np.array(["w1", "w2"]), angles=np.array(["F", "F"]),
        schema_version=np.asarray("schema"), feature_version=np.asarray("features"),
        target_frames=np.asarray(3), feature_dim=np.asarray(4),
        split_version=np.asarray("official-v2"),
    )
    model_args = {"input_size": 4, "num_classes": 2, "hidden_size": 4, "num_layers": 1}
    model = GlossLSTM(**model_args)
    checkpoint_path = tmp_path / "model.pt"
    torch.save({
        "model_args": model_args, "model_state": model.state_dict(),
        "labels": {"label_to_id": {"a": 0, "b": 1}, "split_version": "legacy-v1"},
    }, checkpoint_path)
    with pytest.raises(ValueError, match="split_version"):
        run_evaluation(data_root, checkpoint_path, "val", tmp_path / "evaluation")
