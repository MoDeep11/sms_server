"""Graph semantics, masks, CTC, export, and compatibility of the SMS ST-GCN."""
import copy
import json
from pathlib import Path

import pytest
import torch

from cv_pipeline.canonical_schema import BODY_NAMES
from cv_pipeline.export_sequence import inference_wrapper
from cv_pipeline.sentence_runtime import load_sentence_checkpoint
from cv_pipeline.sentence_stgcn import (MODEL_CONTRACT_VERSION, MaskedGraphConvolution,
    SentenceSTGCNEncoder, canonical_graph, graph_digest)
from cv_pipeline.sequence import (CTCSignRecognizer, TASK, SENTENCE_PIPELINE_VERSION,
    ctc_required_frames, greedy_ctc_decode)


def args(**updates):
    result = dict(input_size=465, node_width=8, num_layers=2, kernel_size=3,
                  dilations=[1, 2], global_width=8, fusion_width=16, dropout=0.0,
                  graph_sha256=graph_digest(canonical_graph()),
                  model_contract_version=MODEL_CONTRACT_VERSION)
    result.update(updates)
    return result


def features(batch, frames):
    x = torch.randn(batch, frames, 465)
    x[:, :, 296:370] = torch.randint(0, 2, (batch, frames, 74)).float()
    return x


def test_graph_snapshot_semantic_indices_and_connectivity():
    graph = canonical_graph()
    saved = json.loads(((Path(__file__).resolve().parents[3] / "ai") / "config/canonical74-sms-graph-v1.json").read_text())
    assert saved == graph
    assert graph["node_names"][62:] == list(BODY_NAMES)
    assert graph["node_names"][68] == "left_hip"
    edges = {tuple(e) for e in graph["edges"]}
    assert (63, 69) in edges and (63, 68) not in edges
    assert (45, 46) not in edges and (49, 50) not in edges and (50, 61) in edges
    reached = {0}
    for _ in range(74):
        reached |= {b for a, b in edges if a in reached} | {a for a, b in edges if b in reached}
    assert reached == set(range(74))


def test_known_graph_messages_exclude_missing_sources_and_normalize_observed_degree():
    layer = MaskedGraphConvolution(1)
    with torch.no_grad():
        layer.self_projection.weight.zero_()
        layer.neighbor_projection.weight.fill_(1)
    adjacency = torch.tensor([[0., 1., 1.], [1., 0., 0.], [1., 0., 0.]])
    x = torch.tensor([[[[4.], [8.], [999.]]]])
    observed = torch.tensor([[[[1.], [1.], [0.]]]])
    expected = torch.tensor([[[[8.], [4.], [4.]]]])
    torch.testing.assert_close(layer(x, observed, adjacency), expected)
    x[0, 0, 2] = -7000
    torch.testing.assert_close(layer(x, observed, adjacency), expected)
    assert torch.count_nonzero(layer(x, torch.zeros_like(observed), adjacency)) == 0


def test_valid_logits_independent_of_padding_length_value_and_batch_order():
    torch.manual_seed(70)
    model = CTCSignRecognizer("stgcn", args(), 4).eval()
    x = features(3, 35)
    lengths = torch.tensor([1, 9, 35])
    mask = torch.arange(35)[None] < lengths[:, None]
    together = model(x, mask)
    for i, length in enumerate(lengths):
        alone = model(x[i:i+1, :length], torch.ones(1, length, dtype=torch.bool))
        torch.testing.assert_close(alone[0], together[i, :length], atol=1e-5, rtol=1e-4)
    x[~mask] = 777  # includes arbitrary values in the padded landmark-mask slice
    torch.testing.assert_close(model(x, mask), together)
    torch.testing.assert_close(model(x.flip(0), mask.flip(0)).flip(0), together)


def test_full_missing_frames_empty_groups_and_ctc_gradients_remain_finite():
    model = CTCSignRecognizer("stgcn", args(), 2)
    x = features(2, 12)
    x[:, 3:6, 296:370] = 0
    x[0, :, 296:317] = 0
    x.requires_grad_()
    mask = torch.arange(12)[None] < torch.tensor([8, 12])[:, None]
    logits = model(x, mask)
    loss = torch.nn.CTCLoss(blank=0, zero_infinity=False)(
        logits.log_softmax(-1).transpose(0, 1), torch.tensor([1, 1, 2, 1]),
        torch.tensor([8, 12]), torch.tensor([2, 2]))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert torch.count_nonzero(x.grad[0, 8:]) == 0
    assert ctc_required_frames(["A", "A"]) == 3
    repeated = torch.full((1, 4, 3), -20.).scatter_(2, torch.tensor([[[1], [1], [0], [1]]]), 20.)
    assert greedy_ctc_decode(repeated, torch.tensor([4]), {1: "A", 2: "B"}) == [["A", "A"]]


@pytest.mark.parametrize("updates", [dict(input_size=529), dict(kernel_size=2),
    dict(dilations=[1]), dict(dilations=[1, 0]), dict(dropout=1), dict(node_width=0),
    dict(graph_sha256="changed"), dict(graph_mode="random"), dict(model_contract_version="old")])
def test_invalid_architecture_and_graph_rejected(updates):
    with pytest.raises(ValueError):
        SentenceSTGCNEncoder(**args(**updates))


def test_invalid_masks_nonfinite_and_nonbinary_observations_rejected():
    model = SentenceSTGCNEncoder(**args())
    x = features(1, 3)
    for mask in (torch.tensor([[True, False, True]]), torch.zeros(1, 3, dtype=torch.bool), torch.ones(1, 3)):
        with pytest.raises(ValueError):
            model(x, mask)
    x[0, 0, 296] = .5
    with pytest.raises(ValueError, match="binary"):
        model(x, torch.ones(1, 3, dtype=torch.bool))
    x[0, 0, 296] = float("nan")
    with pytest.raises(ValueError):
        model(x, torch.ones(1, 3, dtype=torch.bool))


def test_default_architecture_and_self_only_control_preserve_parameter_shapes():
    model = CTCSignRecognizer("stgcn", dict(model_contract_version=MODEL_CONTRACT_VERSION), 50)
    control = CTCSignRecognizer("stgcn", dict(model_contract_version=MODEL_CONTRACT_VERSION, graph_mode="self-only"), 50)
    assert model.backbone.receptive_field == 121
    assert sum(p.numel() for p in model.parameters()) == 354133
    assert all(p.requires_grad for p in model.parameters())
    assert {k: p.shape for k, p in model.named_parameters()} == {k: p.shape for k, p in control.named_parameters()}
    torch.testing.assert_close(control.backbone.neighbor, torch.eye(74))


def test_versioned_checkpoint_dynamic_export_and_graph_tamper_rejection(tmp_path):
    model = CTCSignRecognizer("stgcn", args(), 4).eval()
    path = tmp_path / "best.pt"
    state = dict(task=TASK, pipeline_version=SENTENCE_PIPELINE_VERSION, model_name="stgcn",
                 model_args=args(), model_state=model.state_dict(), gloss_to_id={g:i+1 for i,g in enumerate("ABCD")})
    torch.save(state, path)
    restored, _ = load_sentence_checkpoint(path, torch.device("cpu"))
    script = torch.jit.script(inference_wrapper(restored).eval())
    script.save(str(tmp_path / "export.pt"))
    script = torch.jit.load(str(tmp_path / "export.pt"))
    for lengths in (torch.tensor([1]), torch.tensor([33, 3]), torch.tensor([65, 9, 4])):
        x = features(len(lengths), int(lengths.max()))
        mask = torch.arange(x.size(1))[None] < lengths[:, None]
        actual, expected = script(x, lengths), model(x, mask)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
        ids = {i:g for g,i in state["gloss_to_id"].items()}
        assert greedy_ctc_decode(actual, lengths, ids) == greedy_ctc_decode(expected, lengths, ids)
    bad = copy.deepcopy(state)
    bad["model_state"]["backbone.neighbor"][0, 1] = 0
    torch.save(bad, path)
    with pytest.raises(ValueError, match="graph buffer"):
        load_sentence_checkpoint(path, torch.device("cpu"))
    bad = copy.deepcopy(state)
    bad["model_args"]["graph_sha256"] = "changed"
    torch.save(bad, path)
    with pytest.raises(ValueError, match="graph"):
        load_sentence_checkpoint(path, torch.device("cpu"))


def test_actual_size_command_serializes_versioned_stgcn_package(tmp_path, monkeypatch):
    import sys
    from cv_pipeline import benchmark_model_size
    from cv_pipeline.sequence import file_sha256
    model = CTCSignRecognizer("stgcn", args(), 4).eval()
    path = tmp_path / "best.pt"
    state = dict(task=TASK, pipeline_version=SENTENCE_PIPELINE_VERSION, model_name="stgcn",
                 model_args=args(), model_state=model.state_dict(), provenance={"fixture": True},
                 gloss_to_id={g:i+1 for i,g in enumerate("ABCD")})
    torch.save(state, path)
    output = tmp_path / "package"
    monkeypatch.setattr(sys, "argv", ["benchmark_model_size", "--checkpoint", str(path), "--output", str(output)])
    benchmark_model_size.main()
    sizes = json.loads((output / "size.json").read_text())
    assert sizes["active_inference_parameters"] == sum(p.numel() for p in model.parameters())
    assert sizes["persistent_buffer_bytes"] == 74 * 74 * 4
    assert sizes["checkpoint_sha256"] == file_sha256(path)
    assert (output / "sentence_stgcn.py").is_file()
    assert sizes["deployment_package_bytes"] == sum(f["bytes"] for f in sizes["files"] if f["deployment_required"])
    assert all(Path(f["path"]).stat().st_size == f["bytes"] for f in sizes["files"])
