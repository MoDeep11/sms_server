import torch
import pytest

from cv_pipeline.model import MODEL_NAMES, GlossLSTM, build_model, load_model_from_checkpoint


def test_model_output_shape() -> None:
    model = GlossLSTM(input_size=529, num_classes=50, hidden_size=32, num_layers=1)
    logits = model(torch.randn(4, 15, 529), torch.ones(4, 15, dtype=torch.bool))
    assert logits.shape == (4, 50)


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_all_comparison_models_output_shape(model_name: str) -> None:
    arguments = {
        "input_size": 465, "num_classes": 10, "hidden_size": 32,
        "num_layers": 1, "dropout": 0.1,
    }
    model = build_model(model_name, **arguments)
    logits = model(torch.randn(2, 15, 465), torch.ones(2, 15, dtype=torch.bool))
    assert logits.shape == (2, 10)
    assert torch.isfinite(logits).all()


def test_legacy_bilstm_checkpoint_still_loads() -> None:
    arguments = {
        "input_size": 32, "num_classes": 3, "hidden_size": 8,
        "num_layers": 1, "dropout": 0.1, "bidirectional": True,
    }
    original = GlossLSTM(**arguments)
    restored = load_model_from_checkpoint({"model_args": arguments, "model_state": original.state_dict()})
    assert isinstance(restored, GlossLSTM)
