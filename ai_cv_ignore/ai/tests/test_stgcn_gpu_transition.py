"""Exercise CPU preservation and the GPU gate without requiring a GPU in CI."""
import copy
import importlib
import json
import io
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[3] / "ai/scripts"
sys.path.insert(0, str(SCRIPTS))
runtime = importlib.import_module("stgcn_training_runtime")
runner = importlib.import_module("run_sentence_stgcn_gpu_campaign")
preparer = importlib.import_module("prepare_stgcn_gpu")
from cv_pipeline.sequence import SentenceFeatureDataset, file_sha256
from test_sentence_bilstm import VOCAB, record, write_manifest, write_features


def test_cache_eviction_preserves_real_feature_bytes_and_revalidates_receipt(tmp_path):
    item = record(glosses=["나"])
    manifest = write_manifest(tmp_path, [item])
    write_features(tmp_path, item)
    original = SentenceFeatureDataset(manifest, "train", VOCAB, cache_features=True)
    trainer = SimpleNamespace(SentenceFeatureDataset=SentenceFeatureDataset)
    runtime.install_bounded_cache(trainer)
    bounded = trainer.SentenceFeatureDataset(manifest, "train", VOCAB, cache_features=True)
    first = original[0]
    bounded._cache = runtime.BoundedCache(1)
    replay = bounded[0]
    bounded._cache[999] = {"evict": True}
    assert 0 not in bounded._cache
    reloaded = bounded[0]
    for key in ("features", "frame_mask", "targets"):
        assert torch.equal(first[key], replay[key]) and torch.equal(first[key], reloaded[key])
    assert first["sample_id"] == reloaded["sample_id"]
    feature = next(tmp_path.rglob("*.npz"))
    feature.write_bytes(b"changed")
    bounded._cache.clear()
    with pytest.raises(ValueError, match="feature content changed"):
        bounded[0]


def test_plan_preserves_learning_settings_except_requested_device():
    for seed, expected in [(42, "cpu"), (123, "cuda"), (2026, "cuda")]:
        original = runner.original_train_args(Path("run"), seed)
        actual = runner.train_args(Path("run"), seed)
        index = actual.index("--device") + 1
        assert actual[index] == expected
        actual[index] = original[index]
        assert actual == original
    assert runner.training_plan(123)[2] == "0" and runner.training_plan(2026)[2] == "1"


def test_cpu_completion_backup_is_immutable_and_checks_both_copies(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "OUTPUT", tmp_path)
    run = tmp_path / "runs/stgcn/seed-42"
    run.mkdir(parents=True)
    names = ("best.pt", "last.pt", "config.json", "history.json", "environment.json", "data-audit.json", "gloss-to-id.json")
    for name in names:
        (run / name).write_text('[{"epoch":60}]' if name == "history.json" else name)
    runner.preserve_completed_cpu_seed()
    runner.preserve_completed_cpu_seed()
    assert file_sha256(run / "best.pt") == file_sha256(tmp_path / "preservation/cpu-seed42-completed/best.pt")
    (run / "last.pt").write_text("changed")
    with pytest.raises(ValueError, match="completed CPU seed42 changed"):
        runner.preserve_completed_cpu_seed()


def test_gpu_gate_refuses_incomplete_or_changed_runtime(tmp_path, monkeypatch):
    gate = tmp_path / "gate.json"
    monkeypatch.setattr(runner, "GATE", gate)
    gate.write_text(json.dumps({"passed": True, "devices": {"0": {}}}))
    with pytest.raises(ValueError, match="both GPUs"):
        runner.verify_gate()
    gate.write_text(json.dumps({"passed": True, "devices": {"0": {"passed": True}, "1": {"passed": True}}, "runtime_sha256": "changed"}))
    with pytest.raises(ValueError, match="wrapper changed"):
        runner.verify_gate()


def test_download_resumes_existing_bytes_with_an_exact_http_range(tmp_path, monkeypatch):
    monkeypatch.setattr(preparer, "OUT", tmp_path)
    item = {"filename": "sample.whl", "url": "https://files.pythonhosted.org/sample", "size": 10}
    partial = tmp_path / "sample.whl.part-0"
    partial.write_bytes(b"abc")
    def response(request):
        assert request.headers["Range"] == "bytes=3-9"
        stream = io.BytesIO(b"defghij")
        stream.status = 206
        stream.headers = {"Content-Range": "bytes 3-9/10"}
        return stream
    monkeypatch.setattr(preparer, "open_retry", response)
    assert preparer.chunk((item, 0, 9)).read_bytes() == b"abcdefghij"


def test_invalid_range_response_cannot_append_to_partial_download(tmp_path, monkeypatch):
    monkeypatch.setattr(preparer, "OUT", tmp_path)
    partial = tmp_path / "sample.whl.part-0"
    partial.write_bytes(b"abc")
    def response(request):
        stream = io.BytesIO(b"incorrect")
        stream.status = 200
        stream.headers = {}
        return stream
    monkeypatch.setattr(preparer, "open_retry", response)
    with pytest.raises(ValueError, match="invalid range response"):
        preparer.chunk(({"filename": "sample.whl", "url": "https://files.pythonhosted.org/sample", "size": 10}, 0, 9))
    assert partial.read_bytes() == b"abc"


def test_corrupt_wheel_is_rejected_before_publication_or_install(tmp_path, monkeypatch):
    monkeypatch.setattr(preparer, "OUT", tmp_path)
    monkeypatch.setattr(preparer, "PACKAGES", {"fake": "1"})
    item = {"filename": "sample.whl", "size": 4, "digests": {"sha256": "wrong"}}
    monkeypatch.setattr(preparer, "metadata", lambda _: item)
    def fake_chunk(task):
        path = tmp_path / "sample.whl.part-0"
        path.write_bytes(b"good")
        return path
    monkeypatch.setattr(preparer, "chunk", fake_chunk)
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        preparer.fetch_wheels()
    assert not (tmp_path / "sample.whl").exists()


def test_offline_install_uses_verified_wheel_without_requirements_index_options(tmp_path):
    wheel = tmp_path / "verified-torch.whl"
    command = preparer.offline_install_command(wheel)
    assert "--no-index" in command and str(wheel) in command
    assert "-r" not in command and "--extra-index-url" not in command
    assert not any(arg.startswith("http") for arg in command)
    pins = [line for line in (SCRIPTS.parent / "config/stgcn-gpu-runtime-requirements.txt").read_text().splitlines()
            if line and not line.startswith(("#", "--", "torch=="))]
    assert all(pin in command for pin in pins)
