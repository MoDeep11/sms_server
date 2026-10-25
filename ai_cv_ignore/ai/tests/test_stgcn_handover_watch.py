"""Completion gates and rollback/concurrency protection for the deferred handover."""
import copy
import json
from pathlib import Path
import sys

import pytest

MONITORING = Path(__file__).resolve().parents[2] / "monitoring"
sys.path.insert(0, str(MONITORING))
import stgcn_watch as watch
from handover_report import choose


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def ready(tmp_path):
    root = tmp_path / "repo"
    campaign = root / "ai/artifacts/sentence-stgcn-benchmark-v2"
    save(campaign / "protocol/status.json", {"status": "completed_with_input_failure", "step": "summary"})
    save(campaign / "protocol/common-contract.json", {})
    frozen = {"frozen": True, "panel_sha256": "panel", "candidates": []}
    rows = []
    steps = ["summary"]
    for seed in watch.SEEDS:
        best = campaign / f"runs/stgcn/seed-{seed}/best.pt"
        best.parent.mkdir(parents=True)
        best.write_bytes(str(seed).encode())
        checkpoint = watch.sha(best)
        save(best.parent / "config.json", {"diagnostic_samples": 0, "dropout": .3, "weight_decay": .0001})
        for split in ("val", "test"):
            save(campaign / f"predictions/stgcn/seed-{seed}/{split}/metrics.json", {"checkpoint_sha256": checkpoint})
        export = campaign / f"exports/stgcn/seed-{seed}/model-scripted.pt"
        export.parent.mkdir(parents=True)
        export.write_bytes(b"export")
        save(export.parent / "size.json", {"checkpoint_sha256": checkpoint, "deployment_package_bytes": 100})
        save(campaign / f"metrics/deployment-seed-{seed}.json", {"splits": {
            "val": {"identical_gloss_arrays": True}, "test": {"identical_gloss_arrays": True}}})
        for i in range(3):
            save(campaign / f"latency/seed-{seed}/process-{i}/latency.json",
                 {"checkpoint_sha256": checkpoint, "panel_sha256": "panel"})
        quality = {"closed_multi": {"sentences": 1099, "substitutions": 1, "deletions": 0,
                                   "insertions": 0, "reference_tokens": 100, "wer": .01,
                                   "aligned_token_macro_f1_ref_supported": .98, "sentence_exact_match": .97}}
        rows.append({"seed": seed, "checkpoint_sha256": checkpoint, "coverage": {
            "evaluated_sentences": 1187, "qa_rejected_sentences": 1}, "validation": quality, "test": quality})
        frozen["candidates"].append({"seed": seed, "checkpoint_sha256": checkpoint, "export_sha256": watch.sha(export)})
        steps += [f"{name}-{seed}" for name in ("train", "val", "size", "freeze", "test", "deployment-quality")]
        steps += [f"latency-{seed}-process-{i}" for i in range(3)]
    save(campaign / "protocol/frozen-campaign.json", frozen)
    summary = {"status": "completed_with_input_failure", "rows": rows,
               "contract_sha256": watch.sha(campaign / "protocol/common-contract.json"),
               "campaign_sha256": watch.sha(campaign / "protocol/frozen-campaign.json")}
    save(campaign / "reports/summary.json", summary)
    for step in steps:
        save(campaign / f"protocol/{step}.done.json", {"status": "completed"})
    return root, campaign


def test_full_campaign_accepted(ready):
    root, campaign = ready
    assert len(watch.validate_ready(root, campaign)["rows"]) == 3


def test_running_epoch_is_not_campaign_completion(ready):
    root, campaign = ready
    save(campaign / "protocol/status.json", {"status": "running", "step": "train-42"})
    with pytest.raises(ValueError, match="not fully complete"):
        watch.validate_ready(root, campaign)


def test_missing_latency_process_blocks_finalization(ready):
    root, campaign = ready
    (campaign / "protocol/latency-123-process-2.done.json").unlink()
    with pytest.raises(FileNotFoundError):
        watch.validate_ready(root, campaign)


def test_modified_checkpoint_blocks_finalization(ready):
    root, campaign = ready
    (campaign / "runs/stgcn/seed-42/best.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint hash"):
        watch.validate_ready(root, campaign)


def test_diagnostic_cannot_be_published_as_formal(ready):
    root, campaign = ready
    save(campaign / "runs/stgcn/seed-42/config.json", {"diagnostic_samples": 20, "dropout": .3, "weight_decay": .0001})
    with pytest.raises(ValueError, match="diagnostic"):
        watch.validate_ready(root, campaign)


def test_export_mismatch_blocks_finalization(ready):
    root, campaign = ready
    save(campaign / "metrics/deployment-seed-42.json", {"splits": {
        "val": {"identical_gloss_arrays": True}, "test": {"identical_gloss_arrays": False}}})
    with pytest.raises(ValueError, match="equality"):
        watch.validate_ready(root, campaign)


def test_rejected_input_must_remain_in_population(ready):
    root, campaign = ready
    path = campaign / "reports/summary.json"
    summary = watch.read(path)
    summary["rows"][0]["coverage"]["evaluated_sentences"] = 1186
    save(path, summary)
    with pytest.raises(ValueError, match="population"):
        watch.validate_ready(root, campaign)


def test_model_choice_uses_validation_and_resources_not_test():
    def candidate(val, latency, test):
        return {"aggregate": {"validation": {"closed_multi": {"wer": {"mean": val}}},
                              "test": {"closed_multi": {"wer": {"mean": test}}}},
                "rows": [{"seed": 42, "latency": {"recognition_ms": {"p95_process_median_ms": latency}},
                          "size": {"deployment_package_bytes": 100}}]}
    values = {"bilstm": candidate(.004, 11, 0), "tcn": candidate(.005, 7, 1),
              "stgcn": candidate(.04, 1, 0)}
    policy = {"seed": 42, "absolute_wer_tolerance": .01}
    assert choose(values, policy)["model"] == "tcn"
    values["tcn"]["aggregate"]["test"]["closed_multi"]["wer"]["mean"] = 0
    assert choose(values, policy)["model"] == "tcn"


def test_transaction_preflights_every_file_before_modifying(tmp_path):
    first, second = tmp_path / "first.md", tmp_path / "second.md"
    first.write_text("original")
    second.write_text("original")
    operations = {"files": {name: {"original_sha256": watch.sha(path), "content": "final"}
                            for name, path in [("first.md", first), ("second.md", second)]}}
    second.write_text("someone else's work")
    with pytest.raises(ValueError, match="Concurrent edit"):
        watch.apply_plan(tmp_path, operations)
    assert first.read_text() == "original"
    assert second.read_text() == "someone else's work"


def test_transaction_can_resume_after_partial_application(tmp_path):
    original = tmp_path / "old.json"
    original.write_text("history")
    transaction = {"files": {
        "archive/old.json": {"original_sha256": None, "content": "history"},
        "old.json": {"original_sha256": watch.sha(original), "content": None},
        "report.md": {"original_sha256": None, "content": "final"}}}
    watch.apply_plan(tmp_path, transaction)
    watch.apply_plan(tmp_path, transaction)
    assert not original.exists()
    assert (tmp_path / "archive/old.json").read_text() == "history"
    assert (tmp_path / "report.md").read_text() == "final"


def test_finalizer_archives_reports_and_commits_as_user_once(ready, monkeypatch):
    root, campaign = ready
    real_run = watch.run
    summary = watch.read(campaign / "reports/summary.json")
    for row in summary["rows"]:
        for split in ("validation", "test"):
            row[split]["closed_all"] = copy.deepcopy(row[split]["closed_multi"])
            row[split]["closed_single"] = copy.deepcopy(row[split]["closed_multi"])
        row.update(best_epoch=1, actual_epochs=1,
                   latency={"recognition_ms": {"p95_process_median_ms": 10, "p50_process_median_ms": 8}},
                   size={"active_inference_parameters": 10, "deployment_package_bytes": 100})
    summary["aggregate"] = {split: {scope: {metric: {"mean": .01, "sample_std": .001}
        for metric in ("wer", "aligned_token_macro_f1_ref_supported", "sentence_exact_match")}
        for scope in ("closed_multi", "closed_all", "closed_single")} for split in ("validation", "test")}
    for experiment in watch.ROOTS.values():
        save(root / "ai/artifacts" / experiment / "reports/summary.json", summary)
    (root / ".gitignore").write_text("ai/artifacts/\n")
    (root / "ai_cv.md").write_text("previous handover")
    (root / "bench_mark.md").write_text("previous benchmark")
    (root / "sms-demo").mkdir()
    for name in ("demo_common.py", "prepare_demo.py"):
        (root / "sms-demo" / name).write_text('ROOTS = {"stgcn": "sentence-stgcn-benchmark-v1"}\n')
    (root / "sms-demo/README.md").write_text("previous demo")
    for source in watch.ARCHIVES:
        path = root / source
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("historical evidence")
    config = {"branch": "feat/cv-ai", "campaign": str(campaign.relative_to(root)),
              "author_name": "kimwonshin", "author_email": "204710216+kimwonshin@users.noreply.github.com",
              "gh_binary": "/not-used-in-test", "gh_config": "/not-used-in-test", "timer": "test-only.timer",
              "selection_policy": {"seed": 42, "absolute_wer_tolerance": .01}}
    state = {"phase": "armed", "guarded_files": {path: watch.fingerprint(root / path) for path in watch.GUARDED}}
    directory = root / "ai/artifacts/stgcn-handover-watch"
    directory.mkdir()
    real_run(["git", "init", "-b", "feat/cv-ai"], root=root)
    real_run(["git", "add", "."], root=root)
    real_run(["git", "-c", "user.name=Initial", "-c", "user.email=initial@localhost", "commit", "-m", "fixture"], root=root)
    pushes = []
    def commands(command, **kwargs):
        words = list(map(str, command))
        if "pytest" in words:
            return "synthetic test runner success"
        if "fetch" in words:
            return ""
        if "merge-base" in words:
            return ""
        if "push" in words:
            pushes.append(words)
            return ""
        if "ls-remote" in words:
            return real_run(["git", "rev-parse", "HEAD"], root=root) + "\trefs/heads/feat/cv-ai"
        return real_run(command, **kwargs)
    real_subprocess_run = watch.subprocess.run
    def subprocesses(command, **kwargs):
        if command[0] == "systemctl":
            return watch.subprocess.CompletedProcess(command, 0)
        return real_subprocess_run(command, **kwargs)
    monkeypatch.setattr(watch, "run", commands)
    monkeypatch.setattr(watch.subprocess, "run", subprocesses)
    monkeypatch.setattr(watch, "update_laptop", lambda *args: None)
    monkeypatch.setattr(watch, "notify", lambda *args: None)
    watch.finalize(root, config, state, directory)
    assert state["phase"] == "complete"
    assert len(pushes) == 1
    assert (root / "ai_cv_ignore/handover/ai_cv-before-stgcn-final.md").read_text() == "previous handover"
    assert not (root / "ai/reports/ST-GCN_training_benchmark_v2.md").exists()
    assert "ST-GCN / 42" in (root / "bench_mark.md").read_text()
    author = real_run(["git", "log", "-1", "--format=%an <%ae>"], root=root)
    assert author == "kimwonshin <204710216+kimwonshin@users.noreply.github.com>"
    assert not real_run(["git", "status", "--porcelain"], root=root)
    count = real_run(["git", "rev-list", "--count", "HEAD"], root=root)
    watch.finalize(root, config, state, directory)
    assert real_run(["git", "rev-list", "--count", "HEAD"], root=root) == count


def test_laptop_upgrade_preserves_provenance_and_runs_all_models(tmp_path, monkeypatch):
    root, laptop = tmp_path / "repo", tmp_path / "laptop"
    campaign = root / "ai/artifacts/sentence-stgcn-benchmark-v2"
    best = campaign / "runs/stgcn/seed-42/best.pt"
    best.parent.mkdir(parents=True)
    best.write_bytes(b"formal weights")
    for directory in [root / "sms-demo", root / "ai/src/cv_pipeline", laptop / "models/stgcn",
                      laptop / "runtime/cv_pipeline"]:
        directory.mkdir(parents=True, exist_ok=True)
    (laptop / "models/stgcn/best.pt").write_bytes(b"diagnostic weights")
    save(laptop / "model-manifest.json", {"models": {"stgcn": {"status": "diagnostic_only"}}, "default_model": "tcn"})
    for directory in (root / "sms-demo", laptop):
        (directory / "README.md").write_text("demo instructions")
        for name in ("bilstm", "tcn", "stgcn"):
            (directory / f"test_{name}.py").write_text("entry point")
    (root / "ai/src/cv_pipeline/runtime.py").write_text("formal runtime")
    config = {"laptop_demo": str(laptop), "campaign": str(campaign.relative_to(root))}
    state = {"laptop_files": watch.laptop_files(laptop)}
    called = []
    def demo(command, **kwargs):
        model = Path(command[1]).stem.removeprefix("test_")
        called.append(model)
        return json.dumps({"model_status": "trained", "predicted_glosses": [], "model": model})
    monkeypatch.setattr(watch, "run", demo)
    watch.update_laptop(root, config, state, {"decision": {"model": "tcn"}})
    result = watch.read(laptop / "model-manifest.json")["models"]["stgcn"]
    assert result["status"] == "trained"
    assert result["sha256"] == watch.sha(best) == watch.sha(laptop / "models/stgcn/best.pt")
    assert result["source"] == str(best.relative_to(root))
    assert called == ["bilstm", "tcn", "stgcn"]
    watch.update_laptop(root, config, state, {"decision": {"model": "tcn"}})
    assert len(called) == 3
