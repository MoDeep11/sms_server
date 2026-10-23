"""Future acceptance checks for sentence BiLSTM. Not executed during development.

Use synthetic fixtures; no downloaded corpus or pretrained file is required.
"""
from __future__ import annotations

import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch

from cv_pipeline.build_sentence_features import archive_samples, build_features
from cv_pipeline.canonical_schema import FEATURE_VERSION, SCHEMA_VERSION
from cv_pipeline.export_sequence import PackedBiLSTMExport
from cv_pipeline.model import build_model
from cv_pipeline.sentence_runtime import LengthBucketBatchSampler, initialize_encoder, write_json
from cv_pipeline.sequence import (
    CTCSignRecognizer, SENTENCE_PIPELINE_VERSION, TIME_POLICY, SentenceFeatureDataset,
    ctc_required_frames, decode_glosses, file_sha256, read_sentence_manifest,
    sentence_provenance, vocabulary_digest,
)

VOCAB = {"나": 1, "병원": 2}
MODEL_ARGS = {"input_size": 465, "hidden_size": 8, "num_layers": 2, "dropout": 0.0, "bidirectional": True}


def record(signer="REAL01", split="train", glosses=None):
    sample = f"NIA_SL_SEN0001_{signer}_F"
    return {"sample_id": sample, "signer_id": signer, "split": split, "angle": "F",
            "glosses": glosses or ["나", "병원"], "in_vocabulary": True,
            "utterance_group": f"SEN0001_{signer}", "features_path": f"features/{sample}.npz",
            "schema_version": SCHEMA_VERSION, "feature_version": FEATURE_VERSION,
            "pipeline_version": SENTENCE_PIPELINE_VERSION, "time_policy": TIME_POLICY,
            "split_version": "aihub-sentence-official-test-v1", "vocabulary_sha256": vocabulary_digest(VOCAB),
            "annotation_sha256": "fixture-annotation", "duration_sec": 4 / 30,
            "source_type": "aihub_keypoint_dir"}


def write_manifest(root, records):
    path = root / "sentences.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    return path


def write_features(root, item, frames=4):
    path = root / item["features_path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, features=np.zeros((frames, 465), np.float32), frame_mask=np.ones(frames, bool),
                        schema_version=SCHEMA_VERSION, feature_version=FEATURE_VERSION)
    write_json(path.with_suffix(".meta.json"), {
        "sample_id": item["sample_id"], "frames": frames, "annotation_sha256": item["annotation_sha256"],
        "vocabulary_sha256": item["vocabulary_sha256"], "schema_version": SCHEMA_VERSION,
        "feature_version": FEATURE_VERSION, "pipeline_version": SENTENCE_PIPELINE_VERSION,
        "time_policy": TIME_POLICY, "feature_source": "aihub_openpose", "feature_sha256": file_sha256(path)})
    return path


def frame_bytes():
    points = [value for i in range(25) for value in (float(i + 1), float(i + 2), 1.0)]
    return json.dumps({"people": [{"pose_keypoints_2d": points}]}).encode()


def test_bilstm_padding_does_not_change_short_sentence():
    torch.manual_seed(42)
    model = CTCSignRecognizer("bilstm", MODEL_ARGS, len(VOCAB)).eval()
    short = torch.randn(1, 5, 465)
    padded = torch.zeros(2, 13, 465)
    padded[0, :5], padded[1] = short[0], torch.randn(13, 465)
    with torch.no_grad():
        alone = model(short, torch.ones(1, 5, dtype=torch.bool))
        together = model(padded, torch.arange(13)[None] < torch.tensor([5, 13])[:, None])
    torch.testing.assert_close(alone[0], together[0, :5], atol=1e-6, rtol=1e-5)
    assert together.shape == (2, 13, 3)


@pytest.mark.parametrize("decoder", ["greedy", "beam"])
def test_blank_separates_real_repeated_gloss(decoder):
    ids = torch.tensor([[1, 1, 0, 1, 1, 0, 2, 2]])
    logits = torch.full((1, 8, 3), -30.0).scatter_(2, ids.unsqueeze(-1), 30.0)
    assert decode_glosses(logits, torch.tensor([8]), {1: "나", 2: "병원"}, decoder, 5) == [["나", "나", "병원"]]
    assert decode_glosses(logits, torch.tensor([3]), {1: "나", 2: "병원"}, decoder, 5) == [["나"]]


def test_ctc_repeated_targets_need_extra_blank(tmp_path):
    item = record(glosses=["나", "나"])
    manifest = write_manifest(tmp_path, [item])
    write_features(tmp_path, item, frames=2)
    assert ctc_required_frames(item["glosses"]) == 3
    with pytest.raises(ValueError, match="extra blank"):
        SentenceFeatureDataset(manifest, "train", VOCAB)[0]
    # Evaluation must score a too-short hypothesis rather than remove the row.
    assert SentenceFeatureDataset(manifest, "train", VOCAB, require_ctc_alignment=False)[0]["glosses"] == ["나", "나"]


def test_full_domain_keeps_oov_reference_without_fake_ids(tmp_path):
    item = record("REAL17", "test", ["나", "미등록"])
    item["in_vocabulary"] = False
    manifest = write_manifest(tmp_path, [item])
    write_features(tmp_path, item)
    sample = SentenceFeatureDataset(manifest, "test", VOCAB, allow_oov=True)[0]
    assert sample["glosses"] == ["나", "미등록"]
    assert sample["targets"].numel() == 0
    assert sample["oov"] == ["미등록"]


def test_feature_tampering_is_rejected(tmp_path):
    item = record()
    manifest = write_manifest(tmp_path, [item])
    path = write_features(tmp_path, item)
    with path.open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="content changed"):
        SentenceFeatureDataset(manifest, "train", VOCAB)[0]


def test_same_signer_cannot_cross_splits(tmp_path):
    first, second = record(), record(split="val")
    second["sample_id"] += "_duplicate"
    second["features_path"] += ".other"
    with pytest.raises(ValueError, match="leakage"):
        read_sentence_manifest(write_manifest(tmp_path, [first, second]))


def test_encoder_transfer_allows_different_label_sets_and_rejects_test_signer(tmp_path):
    isolated = build_model("bilstm", num_classes=49, **MODEL_ARGS)
    target = CTCSignRecognizer("bilstm", MODEL_ARGS, 318)
    head_before = target.ctc_head.weight.detach().clone()
    checkpoint = {"model_name": "bilstm", "model_args": {**MODEL_ARGS, "num_classes": 49},
                  "model_state": isolated.state_dict(), "labels": {
                      "label_to_id": {str(i): i for i in range(49)}, "train_signers": ["REAL01"],
                      "schema_version": SCHEMA_VERSION, "feature_version": FEATURE_VERSION}}
    path = tmp_path / "isolated.pt"
    torch.save(checkpoint, path)
    receipt = initialize_encoder(target, path)
    assert receipt["transferred_keys"]
    assert torch.equal(target.ctc_head.weight, head_before)
    torch.testing.assert_close(target.backbone.lstm.weight_ih_l0, isolated.lstm.weight_ih_l0)
    checkpoint["labels"]["train_signers"] = ["REAL17"]
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="official train"):
        initialize_encoder(target, path)
    del checkpoint["model_state"]["lstm.weight_ih_l0"]
    with pytest.raises(ValueError, match="incomplete"):
        target.load_isolated_encoder(checkpoint)


def test_feature_builder_does_not_mutate_manifest_when_test_is_built_later(tmp_path):
    records = [record(), record("REAL06", "val"), record("REAL17", "test")]
    for item in records:
        source = tmp_path / "raw" / item["sample_id"]
        source.mkdir(parents=True)
        for index in range(4):
            (source / f"{item['sample_id']}_{index:012d}_keypoints.json").write_bytes(frame_bytes())
        item["source_path"] = str(source)
    manifest = write_manifest(tmp_path, records)
    before = sentence_provenance(manifest, VOCAB)
    build_features(manifest, splits=("train", "val"))
    build_features(manifest, splits=("test",))
    assert sentence_provenance(manifest, VOCAB) == before
    assert SentenceFeatureDataset(manifest, "train", VOCAB)[0]["features"].shape == (4, 465)


def test_length_buckets_never_drop_or_duplicate_samples():
    sampler = LengthBucketBatchSampler([5, 30, 10, 2, 200, 17, 11], batch_size=3, seed=42)
    first = list(sampler)
    assert sorted(i for batch in first for i in batch) == list(range(7))
    assert len(first) == 3
    assert first == list(sampler)


def test_scripted_export_preserves_dynamic_lengths():
    model = CTCSignRecognizer("bilstm", MODEL_ARGS, len(VOCAB)).eval()
    exported = torch.jit.script(PackedBiLSTMExport(model).eval())
    for lengths in (torch.tensor([5, 11]), torch.tensor([3])):
        features = torch.randn(len(lengths), int(lengths.max()), 465)
        mask = torch.arange(features.shape[1])[None] < lengths[:, None]
        with torch.no_grad():
            torch.testing.assert_close(exported(features, lengths), model(features, mask))


@pytest.mark.skipif(shutil.which("zstd") is None, reason="zstd binary required")
def test_archive_reader_streams_without_extracting_json(tmp_path):
    item = record()
    source_tar = tmp_path / "source.tar"
    with tarfile.open(source_tar, "w") as archive:
        for index in range(4):
            raw = frame_bytes()
            info = tarfile.TarInfo(f"REAL01/{item['sample_id']}/{item['sample_id']}_{index:012d}_keypoints.json")
            info.size = len(raw)
            archive.addfile(info, io.BytesIO(raw))
    archive_path = tmp_path / "REAL01.tar.zst"
    with archive_path.open("wb") as output:
        subprocess.run(["zstd", "-c", str(source_tar)], stdout=output, check=True)
    samples = list(archive_samples(archive_path, {item["sample_id"]}, 100))
    assert len(samples) == 1 and sorted(samples[0][1]) == list(range(4))
    assert not list(tmp_path.rglob("*_keypoints.json"))


def test_dense_cpu_directions_match_packed_logits_and_gradients():
    first = CTCSignRecognizer('bilstm', MODEL_ARGS, 2).eval()
    second = CTCSignRecognizer('bilstm', {**MODEL_ARGS, 'sentence_cpu_backend': 'dense-directions-v1'}, 2).eval()
    second.load_state_dict(first.state_dict())
    features = torch.randn(3, 11, 465)
    mask = torch.arange(11)[None] < torch.tensor([3, 7, 11])[:, None]
    a, b = first(features, mask), second(features, mask)
    torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
    a.square().sum().backward(); b.square().sum().backward()
    for (name, p), (_, q) in zip(first.named_parameters(), second.named_parameters()):
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, atol=2e-5, rtol=3e-4)


@pytest.mark.parametrize("architecture", ["bilstm", "tcn", "stgcn"])
def test_epoch_resume_matches_uninterrupted_training(tmp_path, monkeypatch, architecture):
    import sys
    from cv_pipeline import train_sequence
    items=[record(),record('REAL06','val'),record('REAL17','test')]
    manifest=write_manifest(tmp_path,items)
    for item in items:write_features(tmp_path,item)
    vocabulary=tmp_path/'labels.txt';vocabulary.write_text('나\n병원\n',encoding='utf-8')
    baseline=tmp_path/'baseline';resumed=tmp_path/'resumed'
    def arguments(output):
        values = ['train_sequence','--manifest',str(manifest),'--vocabulary',str(vocabulary),
                '--output',str(output),'--hidden-size','8','--num-layers','2','--batch-size','1',
                '--epochs','2','--early-stopping','5','--seed','42','--device','cpu','--model',architecture]
        if architecture == 'stgcn':
            values += ['--stgcn-node-width','8','--stgcn-blocks','2','--stgcn-kernel-size','3',
                       '--stgcn-dilations','1','2','--stgcn-global-width','8','--stgcn-fusion-width','16']
        return values
    monkeypatch.setattr(sys,'argv',arguments(baseline));train_sequence.main()
    original_save=torch.save
    def interrupted_save(state,path):
        original_save(state,path)
        if Path(path).name=='best.pt.partial':
            # Publish both saved epoch files, then emulate an interruption
            # before the next epoch; the history is also in the checkpoint.
            Path(path).replace(resumed/'best.pt')
            raise RuntimeError('simulated epoch boundary interruption')
    monkeypatch.setattr(torch,'save',interrupted_save)
    monkeypatch.setattr(sys,'argv',arguments(resumed))
    with pytest.raises(RuntimeError,match='simulated epoch'):
        train_sequence.main()
    monkeypatch.setattr(torch,'save',original_save)
    monkeypatch.setattr(sys,'argv',arguments(resumed)+['--resume',str(resumed/'last.pt')]);train_sequence.main()
    first=torch.load(baseline/'last.pt',weights_only=False)
    second=torch.load(resumed/'last.pt',weights_only=False)
    assert first['epoch']==second['epoch']==2
    for key,value in first['model_state'].items():
        torch.testing.assert_close(value,second['model_state'][key],atol=0,rtol=0)


@pytest.mark.parametrize("architecture", ["bilstm", "stgcn"])
def test_qa_failure_is_retained_in_test_scoring_without_model_inference(tmp_path, monkeypatch, architecture):
    import sys
    from cv_pipeline import evaluate_sequence
    from cv_pipeline.sequence import TASK
    good=record('REAL17','test');bad=record('REAL18','test')
    raw=tmp_path/'rejected-source';raw.mkdir()
    source=raw/'frame_keypoints.json';source.write_text('{}')
    bad['source_path']=str(raw)
    manifest=write_manifest(tmp_path,[good,bad]);write_features(tmp_path,good)
    qa=tmp_path/'rejections.json'
    qa.write_text(json.dumps({'manifest_sha256':file_sha256(manifest),'rejections':[{
        'sample_id':bad['sample_id'],'annotation_sha256':bad['annotation_sha256'],'frames':1,
        'reason':'abnormal_fps','source_file_sha256':{source.name:file_sha256(source)}}]}))
    model_args = MODEL_ARGS if architecture == 'bilstm' else {
        'model_contract_version':'sms-stgcn-ctc-v1','node_width':8,'num_layers':2,
        'kernel_size':3,'dilations':[1,2],'global_width':8,'fusion_width':16,'dropout':0.0}
    model=CTCSignRecognizer(architecture,model_args,len(VOCAB))
    checkpoint=tmp_path/'checkpoint.pt'
    torch.save({'task':TASK,'pipeline_version':SENTENCE_PIPELINE_VERSION,'model_name':architecture,
        'model_args':model_args,'model_state':model.state_dict(),'gloss_to_id':VOCAB,
        'provenance':sentence_provenance(manifest,VOCAB),'config':{'diagnostic_samples':0}},checkpoint)
    protocol=tmp_path/'protocol.json'
    protocol.write_text(json.dumps({'frozen':True,'task':TASK,'checkpoint_sha256':file_sha256(checkpoint),
        'manifest_sha256':file_sha256(manifest),'decoder':'greedy','beam_width':10,'scope':'closed',
        'input_rejections_sha256':file_sha256(qa)}))
    output=tmp_path/'evaluation'
    args=['evaluate_sequence','--manifest',str(manifest),'--checkpoint',str(checkpoint),
        '--protocol',str(protocol),'--input-rejections',str(qa),'--split','test','--scope','closed',
        '--device','cpu','--output',str(output)]
    monkeypatch.setattr(sys,'argv',args);evaluate_sequence.main()
    rows=[json.loads(l) for l in (output/'predictions.jsonl').read_text().splitlines()]
    rejected=next(r for r in rows if r['sample_id']==bad['sample_id'])
    assert rejected['reference_glosses']==bad['glosses'] and rejected['predicted_glosses']==[]
    assert rejected['input_status']=='qa_rejected' and rejected['deletion']==2
    metrics=json.loads((output/'metrics.json').read_text())
    assert metrics['coverage']['evaluated_sentences']==2
    assert metrics['coverage']['model_inferred_sentences']==1
    assert metrics['quality_scopes']['closed_all']['sentences']==2
    assert metrics['valid_input_quality_scopes']['closed_all']['sentences']==1
    source.write_text('{"changed":true}')
    args[-1]=str(tmp_path/'tampered-evaluation');monkeypatch.setattr(sys,'argv',args)
    with pytest.raises(ValueError,match='source changed'):
        evaluate_sequence.main()
