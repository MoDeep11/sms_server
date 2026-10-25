import copy
import pytest
import torch

from cv_pipeline.sequence import CTCSignRecognizer, TASK, SENTENCE_PIPELINE_VERSION, greedy_ctc_decode
from cv_pipeline.sentence_tcn import SentenceTCNEncoder, MODEL_CONTRACT_VERSION
from cv_pipeline.export_sequence import inference_wrapper
from cv_pipeline.sentence_runtime import load_sentence_checkpoint


def args(**updates):
    result = dict(input_size=465, hidden_size=16, num_layers=3, dropout=0.0,
                  kernel_size=3, dilations=[1, 2, 4], mode="noncausal",
                  norm="layernorm", model_contract_version=MODEL_CONTRACT_VERSION)
    result.update(updates)
    return result


def test_padding_length_values_and_batch_order_do_not_change_valid_logits():
    torch.manual_seed(49)
    model = CTCSignRecognizer("tcn", args(), 4).eval()
    x = torch.randn(3, 63, 465)
    lengths = torch.tensor([1, 7, 63])
    mask = torch.arange(63)[None] < lengths[:, None]
    mixed = model(x, mask)
    for i, length in enumerate(lengths):
        single = model(x[i:i+1, :length], torch.ones(1, length, dtype=torch.bool))
        torch.testing.assert_close(single[0], mixed[i, :length], atol=1e-5, rtol=1e-4)
    changed = x.clone()
    changed[~mask] = 789
    torch.testing.assert_close(model(changed, mask), mixed)
    torch.testing.assert_close(model(x.flip(0), mask.flip(0)).flip(0), mixed)


def test_noncausal_and_causal_gradients_and_future_independence():
    for mode in ("noncausal", "causal"):
        model = CTCSignRecognizer("tcn", args(mode=mode), 4)
        x = torch.randn(2, 41, 465, requires_grad=True)
        mask = torch.arange(41)[None] < torch.tensor([21, 41])[:, None]
        logits = model(x, mask)
        logits.square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        assert torch.count_nonzero(x.grad[0, 21:]) == 0
        if mode == "causal":
            y = x.detach().clone()
            y[:, 15:] += 900
            torch.testing.assert_close(model(y, mask)[:, :15], logits.detach()[:, :15])


@pytest.mark.parametrize("updates", [dict(kernel_size=2), dict(dilations=[1, 2]),
    dict(dilations=[1, 0, 4]), dict(norm="batchnorm"), dict(mode="future"), dict(dropout=1)])
def test_invalid_architecture_rejected(updates):
    with pytest.raises(ValueError):
        SentenceTCNEncoder(**args(**updates))


def test_invalid_time_masks_and_nonfinite_features_rejected():
    model = SentenceTCNEncoder(**args())
    x = torch.randn(1, 3, 465)
    for mask in (torch.tensor([[True, False, True]]), torch.zeros(1, 3, dtype=torch.bool), torch.ones(1, 3)):
        with pytest.raises(ValueError):
            model(x, mask)
    x[0, 1, 1] = float("nan")
    with pytest.raises(ValueError):
        model(x, torch.ones(1, 3, dtype=torch.bool))


def test_default_receptive_field_and_active_parameter_count():
    model = CTCSignRecognizer("tcn", dict(input_size=465, hidden_size=256, num_layers=6,
                                        model_contract_version=MODEL_CONTRACT_VERSION), 50)
    assert model.backbone.receptive_field == 253
    assert sum(p.numel() for p in model.parameters()) == 2501845
    assert all(p.requires_grad for p in model.parameters())


def test_versioned_checkpoint_dynamic_export_and_decode_roundtrip(tmp_path):
    model = CTCSignRecognizer("tcn", args(), 4).eval()
    path = tmp_path / "best.pt"
    state = dict(task=TASK, pipeline_version=SENTENCE_PIPELINE_VERSION, model_name="tcn",
                 model_args=args(), model_state=model.state_dict(), gloss_to_id={g:i+1 for i,g in enumerate("ABCD")})
    torch.save(state, path)
    restored, _ = load_sentence_checkpoint(path, torch.device("cpu"))
    script = torch.jit.script(inference_wrapper(restored).eval())
    export = tmp_path / "export.pt"
    script.save(str(export))
    script = torch.jit.load(str(export))
    for lengths in (torch.tensor([1]), torch.tensor([37, 3]), torch.tensor([69, 21, 4])):
        x = torch.randn(len(lengths), int(lengths.max()), 465)
        mask = torch.arange(x.size(1))[None] < lengths[:, None]
        actual, expected = script(x, lengths), model(x, mask)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
        ids = {i:g for g,i in state["gloss_to_id"].items()}
        assert greedy_ctc_decode(actual, lengths, ids) == greedy_ctc_decode(expected, lengths, ids)
    bad = copy.deepcopy(state)
    bad["model_args"]["model_contract_version"] = "isolated-tcn"
    torch.save(bad, path)
    with pytest.raises(ValueError):
        load_sentence_checkpoint(path, torch.device("cpu"))
