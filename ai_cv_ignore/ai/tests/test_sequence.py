from __future__ import annotations

import torch

from cv_pipeline.model import build_model
from cv_pipeline.sequence import CTCSignRecognizer, edit_counts, greedy_ctc_decode, sequence_metrics


def test_edit_counts_and_wer() -> None:
    counts = edit_counts(["나", "병원", "가다"], ["나", "약", "가다", "제발"])
    assert counts["substitution"] == 1
    assert counts["insertion"] == 1
    result = sequence_metrics([["나", "병원", "가다"]], [["나", "약", "가다", "제발"]])
    assert result["wer"] == 2 / 3


def test_greedy_ctc_decode_collapses_repeat_and_blank() -> None:
    token_ids = torch.tensor([[0, 1, 1, 0, 2, 2, 0]])
    logits = torch.nn.functional.one_hot(token_ids, num_classes=3).float()
    decoded = greedy_ctc_decode(logits, torch.tensor([7]), {1: "나", 2: "병원"})
    assert decoded == [["나", "병원"]]


def test_ctc_model_output_shape() -> None:
    model = CTCSignRecognizer(
        "tcn", {"input_size": 465, "hidden_size": 32, "num_layers": 1, "dropout": 0.1}, 5
    )
    logits = model(torch.randn(2, 20, 465), torch.ones(2, 20, dtype=torch.bool))
    assert logits.shape == (2, 20, 6)


def test_isolated_encoder_transfers_into_ctc_model() -> None:
    arguments = {"input_size": 465, "hidden_size": 16, "num_layers": 1, "dropout": 0.1}
    isolated = build_model("tcn", num_classes=5, **arguments)
    sentence = CTCSignRecognizer("tcn", arguments, 5)
    checkpoint = {
        "model_name": "tcn", "model_args": {**arguments, "num_classes": 5},
        "model_state": isolated.state_dict(),
    }
    sentence.load_isolated_encoder(checkpoint)
    assert torch.equal(
        sentence.backbone.input_projection.weight,
        isolated.input_projection.weight,
    )
