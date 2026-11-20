"""Campaign (cv_pipeline.train_sequence) output import into MLflow — torch-free, read-only."""
import hashlib
import json
from pathlib import Path

import pytest

from sign_recognition.training import mlflow_campaign as mc
from test_mlflow_tracking import Entities, FakeClient
from sign_recognition.training.mlflow_tracking import FINAL_TAG, IDENTITY_TAG, TrainingTracker

SEEDS = (42, 123)


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False))


def train_config(seed, output):
    # Shape of cv_pipeline.train_sequence's config.json (vars(args) + recorded fields).
    return {"manifest": "/srv/sms/ai/artifacts/sentence-benchmark-v1/data/sentences.jsonl",
            "vocabulary": "/srv/sms/ai/config/sentence-new-friendly50-v1-labels.txt", "output": str(output),
            "model": "tcn", "hidden_size": 256, "num_layers": 6, "dropout": .3, "tcn_kernel_size": 3,
            "tcn_dilations": [1, 2, 4, 8, 16, 32], "tcn_mode": "noncausal", "cache_features": True, "epochs": 60,
            "batch_size": 16, "lr": .0003, "weight_decay": .0001, "early_stopping": 10, "seed": seed,
            "device": "cuda", "resume": None,
            "model_args": {"input_size": 465, "hidden_size": 256, "num_layers": 6, "dropout": .3},
            "task": "sentence", "pipeline_version": "sms-sentence-v1",
            "selection_policy": "multi_gloss_val_wer_then_all_val_wer_then_earlier_epoch-v1",
            "provenance": {"code": "abc"}, "decoder": {"name": "greedy", "blank_id": 0},
            "parameter_count": 4321, "device_resolved": "cuda",
            "feature_sets": {"train": "a" * 64, "val": "b" * 64}}


def history_entry(epoch):
    return {"epoch": epoch, "train_loss": 2. / epoch, "val_loss": 1.5 / epoch, "val_wer": .4 / epoch,
            "val_substitutions": 3, "val_deletions": 2, "val_insertions": 1, "val_sentence_exact_match": .2 * epoch,
            "val_multi_wer": .5 / epoch, "val_aligned_token_macro_f1_ref_supported": .6,
            "val_multi_aligned_token_macro_f1_ref_supported": .55, "encoder_frozen": 0, "invalid_alignments": 0,
            "nonfinite_batches": 0, "epoch_seconds": 12.5, "evaluation_partition": "val"}


def scopes(wer):
    return {scope: {"wer": wer, "sentence_exact_match": .7, "aligned_token_macro_f1_ref_supported": .8,
                    "sentences": 10, "reference_supported_labels": ["가다"]}
            for scope in ("closed_all", "closed_multi", "closed_single")}


def summary_row(seed, sha):
    return {"seed": seed, "best_epoch": 2, "epochs": 3, "checkpoint_sha256": sha,
            "validation": scopes(.2), "test": scopes(.3),
            "latency": {"model_only_ms": {"process_p95_ms": [1., 2., 3.], "p95_process_median_ms": 2.},
                        "recognition_ms": {"process_p95_ms": [4., 5., 6.], "p95_process_median_ms": 5.}},
            "size": {"active_inference_parameters": 4000, "deployment_package_bytes": 2048,
                     "inference_weights_bytes": 1500, "training_checkpoint_bytes": {"best.pt": 9, "last.pt": 20}}}


@pytest.fixture
def campaign(tmp_path):
    root = tmp_path / "sentence-tcn-gpu-benchmark-v1"
    for seed in SEEDS:
        run = root / f"runs/tcn/seed-{seed}"
        write(run / "config.json", train_config(seed, run))
        write(run / "history.json", [history_entry(e) for e in (1, 2, 3)])
        write(run / "environment.json", {"python": "3.12.3", "torch": "2.9.1+cu126", "numpy": "1.26.4",
                                         "cuda_build": "12.6", "cuda_available": True,
                                         "cuda_devices": ["NVIDIA TITAN Xp"]})
        (run / "best.pt").write_bytes(f"weights-{seed}".encode())
    write(root / "runs/diagnostic-overfit20/config.json", train_config(42, root / "diag"))
    write(root / "protocol/status.json", {"status": "running", "step": "train-123"})
    write(root / "protocol/contract.json", {"version": "tcn-cuda-scratch-v1"})
    return root


def summarize(root):
    rows = [summary_row(seed, hashlib.sha256((root / f"runs/tcn/seed-{seed}/best.pt").read_bytes()).hexdigest())
            for seed in SEEDS]
    write(root / "reports/summary.json", {"status": "completed_with_input_failure", "rows": rows})
    write(root / "protocol/status.json", {"status": "completed_with_input_failure", "step": "summary"})


def factory(client, **kwargs):
    return lambda: TrainingTracker(client, entities=Entities, experiment_name="sms-test", **kwargs)


def tree_digest(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def run_for(client, seed):
    return next(run for run in client.runs.values() if run["tags"].get("sms.seed") == str(seed))


def steps(run, key="train_loss"):
    return [m.step for m in run["metrics"] if m.key == key]


def test_discover_skips_diagnostic_runs(campaign):
    assert [(m, s) for m, s, _ in mc.discover(campaign)] == [("tcn", 123), ("tcn", 42)]
    assert mc.discover(campaign, ["bilstm"]) == []


def test_identity_ignores_output_and_resume_only():
    base = train_config(42, "/a")
    assert mc.sequence_identity(base) == mc.sequence_identity({**base, "output": "/copy", "resume": "/x/last.pt"})
    assert mc.sequence_identity(base) != mc.sequence_identity(train_config(123, "/a"))
    assert mc.sequence_identity(base) != mc.sequence_identity({**base, "device_resolved": "cpu"})


def test_params_come_from_trainer_config(campaign):
    client = FakeClient()
    mc.import_campaign(campaign, tracker_factory=factory(client), seeds=[42])
    run = run_for(client, 42)
    params = run["params"]
    for key, value in {"architecture": "tcn", "seed": "42", "epochs": "60", "lr": "0.0003", "batch_size": "16",
                       "weight_decay": "0.0001", "early_stopping": "10", "model_args.hidden_size": "256",
                       "tcn_dilations": "[1, 2, 4, 8, 16, 32]", "device_resolved": "cuda",
                       "data.feature_set_sha256.train": "a" * 64, "env.torch": "2.9.1+cu126",
                       "env.cuda_devices": '["NVIDIA TITAN Xp"]', "campaign": campaign.name}.items():
        assert params[key] == value, key
    assert "output" not in params and "resume" not in params
    assert run["tags"]["sms.trainer"] == "cv_pipeline.train_sequence"
    assert run["tags"][IDENTITY_TAG] == mc.sequence_identity(train_config(42, "x"))
    assert run["name"] == f"tcn-seed42@{campaign.name}"


def test_running_campaign_imports_epochs_then_summary_once(campaign):
    client = FakeClient()
    before = tree_digest(campaign)
    assert mc.import_campaign(campaign, tracker_factory=factory(client)) == {"tcn/seed-123": "partial",
                                                                           "tcn/seed-42": "partial"}
    assert tree_digest(campaign) == before
    run = run_for(client, 42)
    assert steps(run) == [1, 2, 3] and run["status"] == "RUNNING"
    metrics = {(m.key, m.step): m.value for m in run["metrics"]}
    assert metrics[("val_exact_match", 2)] == .4 and metrics[("val_token_macro_f1", 1)] == .6
    assert metrics[("epoch_wall_sec", 3)] == 12.5 and ("val_substitutions", 1) not in metrics
    assert not any(m.key.startswith("final/") for m in run["metrics"])
    assert {name for _, name in run["artifacts"]} == {"config.json", "history.json", "environment.json"}

    summarize(campaign)
    before = tree_digest(campaign)
    assert set(mc.import_campaign(campaign, tracker_factory=factory(client)).values()) == {"completed"}
    assert len(client.runs) == 2
    run = run_for(client, 42)
    assert steps(run) == [1, 2, 3] and run["status"] == "FINISHED" and run["tags"][FINAL_TAG] == "true"
    final = {m.key: m.value for m in run["metrics"] if m.step == 0}
    assert final["best_epoch"] == 2 and final["epochs_completed"] == 3 and final["model_parameter_count"] == 4321
    assert final["final/val/closed_multi/wer"] == .2 and final["final/test/closed_multi/wer"] == .3
    assert final["final/test/closed_all/exact_match"] == .7 and final["final/test/closed_single/token_macro_f1"] == .8
    assert final["final/latency/recognition_p95_ms"] == 5. and final["final/latency/model_only_p95_ms"] == 2.
    assert final["final/size/active_inference_parameters"] == 4000 and final["checkpoint_bytes"] == 9
    assert ("campaign", "summary.json") in run["artifacts"] and ("campaign", "contract.json") in run["artifacts"]
    assert run["tags"]["sms.campaign_status"] == "completed_with_input_failure"

    count, uploads = len(run["metrics"]), client.calls.count("log_artifact")
    mc.import_campaign(campaign, tracker_factory=factory(client))
    assert len(run["metrics"]) == count and client.calls.count("log_artifact") == uploads
    assert tree_digest(campaign) == before  # import never writes into the campaign


def test_failed_campaign_marks_run_failed(campaign):
    write(campaign / "protocol/status.json", {"status": "failed", "step": "train-42", "error": "OOM"})
    client = FakeClient()
    mc.import_campaign(campaign, tracker_factory=factory(client), seeds=[42])
    run = run_for(client, 42)
    assert run["status"] == "FAILED" and run["tags"]["sms.campaign_status"] == "failed"


def test_checkpoint_upload_is_opt_in_and_verified(campaign):
    summarize(campaign)
    client = FakeClient()
    mc.import_campaign(campaign, tracker_factory=factory(client, log_checkpoint=True), seeds=[42])
    assert ("checkpoints", "best.pt") in run_for(client, 42)["artifacts"]
    (campaign / "runs/tcn/seed-123/best.pt").write_bytes(b"changed")  # no longer matches summary.json
    mc.import_campaign(campaign, tracker_factory=factory(client, log_checkpoint=True), seeds=[123])
    assert ("checkpoints", "best.pt") not in run_for(client, 123)["artifacts"]


def test_server_failure_is_reported_not_raised(campaign):
    client = FakeClient()
    client.fail_on = {"get_experiment_by_name"}
    assert set(mc.import_campaign(campaign, tracker_factory=factory(client)).values()) == {"failed"}


def test_disabled_tracking_imports_nothing(campaign):
    assert set(mc.import_campaign(campaign, tracker_factory=TrainingTracker.disabled).values()) == {"disabled"}


def test_real_mlflow_campaign_import(campaign, tmp_path, monkeypatch):
    pytest.importorskip("mlflow")
    pytest.importorskip("sqlalchemy")
    from mlflow.tracking import MlflowClient
    monkeypatch.chdir(tmp_path)
    env = {"MLFLOW_TRACKING_ENABLED": "true", "MLFLOW_TRACKING_URI": f"sqlite:///{tmp_path / 'mlflow.db'}",
           "MLFLOW_EXPERIMENT_NAME": "sms-campaign-test"}
    make = lambda: TrainingTracker.from_env(env)  # noqa: E731
    mc.import_campaign(campaign, tracker_factory=make)
    summarize(campaign)
    assert set(mc.import_campaign(campaign, tracker_factory=make).values()) == {"completed"}
    mc.import_campaign(campaign, tracker_factory=make)
    client = MlflowClient(env["MLFLOW_TRACKING_URI"])
    runs = client.search_runs([client.get_experiment_by_name("sms-campaign-test").experiment_id])
    assert len(runs) == 2 and {r.info.status for r in runs} == {"FINISHED"}
    for run in runs:
        assert [m.step for m in client.get_metric_history(run.info.run_id, "train_loss")] == [1, 2, 3]
        assert run.data.metrics["final/test/closed_multi/wer"] == .3
        assert {a.path for a in client.list_artifacts(run.info.run_id, "campaign")} == {
            "campaign/summary.json", "campaign/contract.json"}
