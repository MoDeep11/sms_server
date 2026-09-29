import torch

from cv_pipeline.model import GlossLSTM


def test_model_output_shape() -> None:
    model = GlossLSTM(input_size=529, num_classes=50, hidden_size=32, num_layers=1)
    logits = model(torch.randn(4, 15, 529), torch.ones(4, 15, dtype=torch.bool))
    assert logits.shape == (4, 50)
