"""Queue an isolated scratch CUDA BiLSTM campaign after ST-GCN and TCN finish.

The waiting supervisor imports only the standard library. Existing shared model
code, CPU results and preceding experiments are never modified.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
CPU = ROOT / ".venv/bin/python"
GPU = ROOT / "ai/.venv-gpu/bin/python"
BASELINE = ROOT / "ai/artifacts/sentence-benchmark-v1"
SOURCE = ROOT / "ai/artifacts/sentence-benchmark-v1"
OUTPUT = ROOT / "ai/artifacts/sentence-bilstm-gpu-benchmark-v1"
REPORT = ROOT / "ai/reports/BiLSTM_GPU_20261027.md"
PRESERVATION = ROOT / "ai/config/bilstm-gpu-preservation-20261027.json"
RUNTIME = ROOT / "ai/scripts/stgcn_training_runtime.py"
DEPENDENCIES = (
    (ROOT / "ai/artifacts/sentence-stgcn-gpu-seed42-v1/protocol/status.json", "sms-stgcn-gpu-seed42-20261027.service"),
    (ROOT / "ai/artifacts/sentence-tcn-gpu-benchmark-v1/protocol/status.json", "sms-tcn-gpu-campaign-20261027.service"),
)
MANIFEST = SOURCE / "data/sentences.jsonl"
VOCAB = ROOT / "ai/config/sentence-new-friendly50-v1-labels.txt"
SEEDS = (42, 123, 2026)
PHYSICAL_GPU = "1"
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "ai/src"), "CUDA_VISIBLE_DEVICES": PHYSICAL_GPU,
       "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1",
       "LRU_CACHE_CAPACITY": "16", "ONEDNN_PRIMITIVE_CACHE_CAPACITY": "16"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def status(state, step, **details):
    value = {"status": state, "step": step, "updated_utc": stamp(), **details}
    write(OUTPUT / "protocol/status.json", value)
    if state.startswith("completed"):
        return
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join([
        "# BiLSTM GPU 재학습 및 GPU 벤치마크", "",
        f"- 상태: `{state}`, 단계: `{step}`, UTC: {value['updated_utc']}",
        "- ST-GCN과 TCN 전체 작업 완료 후 GPU 1 TITAN Xp에서 순차 실행한다. ST-GCN/TCN 프로세스·코드·환경을 변경하지 않는다.",
        "- CPU BiLSTM 3-seed 결과와 보고서를 보존했다. 새 출력 경로에서 seeds 42/123/2026을 scratch CUDA FP32로 학습한다.",
        "- 모델·50개 ID map·manifest·feature·batch16·AdamW lr3e-4·weight_decay1e-4·최대60epoch·patience10·greedy 선택 정책을 유지한다.",
        "- 캐시는 기존 검증된 128항목 제한 저장 정책을 사용한다. 원본 tensor·정답·순서·손실·최적화는 바꾸지 않는다.",
        "- CUDA validation/test, 동일 GPU의 batch=1 지연 독립3회, 실제 FP32 TorchScript 크기와 CUDA export 품질을 별도로 기록한다.",
        "- 기존 ST-GCN 실행기는 GPU 학습 후 CPU 지연을 측정한다. 이번 CUDA 지연과 그 CPU 지연을 같은 순위 표에 섞지 않는다.",
        "- 과거 test 결과를 이미 본 뒤의 하드웨어 통일 재실험이며 새로운 독립 test로 주장하지 않는다. 기존 QA 입력 실패 1개는 빈 배열로 채점한다.",
        f"- 이유/상세: {json.dumps(details, ensure_ascii=False)}",
        f"- 결과: `{OUTPUT}`", "",
    ]), encoding="utf-8")


def dependency_ready(value, active):
    return (str(value.get("status", "")).startswith("completed")
            and active in ("inactive", "unknown", "not-found"))


def unit_state(unit):
    result = subprocess.run(["systemctl", "--user", "show", unit,
                             "--property=ActiveState", "--value"], text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError("cannot confirm dependency service state: " + result.stderr.strip())
    return result.stdout.strip()


def dependency_snapshot():
    return [{"path": str(path), "service": unit,
             "status": read(path) if path.exists() else {}, "service_state": unit_state(unit)}
            for path, unit in DEPENDENCIES]


def wait_for_dependency():
    # No torch import or CUDA allocation until ALL campaigns finish, including
    # test/export/latency. A failed predecessor must never be treated as done.
    while True:
        dependencies = dependency_snapshot()
        if all(dependency_ready(d["status"], d["service_state"]) for d in dependencies):
            return
        status("waiting_for_stgcn_and_tcn", "dependency", dependencies=dependencies,
               reason="user requested ST-GCN then TCN then BiLSTM; no overlapping GPU jobs")
        time.sleep(60)


def require_idle_gpu():
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                            text=True, capture_output=True, check=True)
    if result.stdout.strip():
        raise RuntimeError("GPU workload still active; refusing contended acceptance/benchmark")
    free = subprocess.check_output(["nvidia-smi", "-i", PHYSICAL_GPU, "--query-gpu=memory.free",
                                    "--format=csv,noheader,nounits"], text=True)
    if float(free.strip()) < 8000:
        raise RuntimeError("GPU has less than 8000 MiB free")


def verify_preservation():
    record = read(PRESERVATION)
    for item in record["files"]:
        if sha(ROOT / item["path"]) != item["sha256"]:
            raise ValueError("preserved CPU BiLSTM result changed: " + item["path"])
    sources = {p.name: sha(p) for p in sorted((ROOT / "ai/src/cv_pipeline").glob("*.py"))}
    if sources != record["shared_source_sha256"] or sha(RUNTIME) != record["bounded_runtime_sha256"]:
        raise ValueError("shared source/runtime changed since the queued GPU experiment")


def training_args(seed, output, diagnostic=False):
    args = ["--manifest", str(MANIFEST), "--vocabulary", str(VOCAB), "--output", str(output),
            "--model", "bilstm", "--hidden-size", "256", "--num-layers", "2", "--dropout", "0.3",
            "--cpu-backend", "dense-directions-v1", "--cache-features", "--epochs", "60", "--batch-size", "16",
            "--lr", "0.0003", "--weight-decay", "0.0001", "--early-stopping", "10",
            "--seed", str(seed), "--device", "cuda"]
    # CPU backend is retained in the saved configuration for provenance. On
    # CUDA, the unchanged model always uses packed variable-length nn.LSTM.
    if diagnostic:
        args[args.index("--epochs") + 1] = "400"
        args[args.index("--batch-size") + 1] = "4"
        args[args.index("--early-stopping") + 1] = "150"
        args += ["--diagnostic-samples", "20", "--diagnostic-target-wer", "0.05"]
    return args


def verify_learning(config, seed):
    original = read(BASELINE / f"runs/bilstm/seed-{seed}/config.json")
    ignored = {"output", "device", "device_resolved", "resume"}
    if ({k: v for k, v in config.items() if k not in ignored}
            != {k: v for k, v in original.items() if k not in ignored}):
        raise ValueError("GPU training changed a learning/data setting")
    if config["device_resolved"] != "cuda" or config.get("transfer") or config.get("init_isolated_checkpoint"):
        raise ValueError("formal GPU training must start from scratch on CUDA")


def run_step(name, command):
    command = list(map(str, command))
    marker = OUTPUT / f"protocol/{name}.done.json"
    if marker.exists():
        def clean(values):
            values = list(values)
            if "--resume" in values:
                i = values.index("--resume")
                del values[i:i+2]
            return values
        if clean(read(marker)["command"]) != clean(command):
            raise ValueError("completed stage command changed: " + name)
        return
    status("running", name, training_device="cuda", physical_gpu=PHYSICAL_GPU)
    log = OUTPUT / f"reports/{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as handle:
        handle.write("\n" + stamp() + " " + json.dumps(command) + "\n")
        handle.flush()
        subprocess.run(command, cwd=ROOT, env=ENV, stdout=handle, stderr=subprocess.STDOUT, check=True)
    write(marker, {"command": command, "finished_utc": stamp(), "log_sha256": sha(log)})


def module(name, *args):
    return [str(GPU), "-u", "-m", "cv_pipeline." + name, *map(str, args)]


def gpu_acceptance():
    # Only called by the CUDA subprocess after both dependency services have exited.
    import torch
    sys.path.insert(0, str(ROOT / "ai/src"))
    from cv_pipeline.sequence import SentenceFeatureDataset, collate_sentences
    from cv_pipeline.sentence_runtime import load_sentence_checkpoint, environment
    from cv_pipeline.train_sequence import ctc_loss
    torch.set_num_threads(4)
    if torch.__version__ != "2.9.1+cu126" or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("require the pinned CUDA runtime and exactly one visible GPU")
    device = torch.device("cuda")
    model, checkpoint = load_sentence_checkpoint(BASELINE / "runs/bilstm/seed-42/best.pt", torch.device("cpu"))
    dataset = SentenceFeatureDataset(MANIFEST, "val", checkpoint["gloss_to_id"])
    batch = collate_sentences([dataset[i] for i in (0, 12, 32, 65)])
    # This model is subsequently used for backward in the stress probe. CUDA
    # normalization can cache tensors created here, so keep normal tensors.
    with torch.no_grad():
        cpu_logits = model(batch["features"], batch["frame_mask"])
        cpu_loss = float(ctc_loss(cpu_logits, batch, torch.device("cpu")).mean())
        model.to(device)
        cuda_logits = model(batch["features"].to(device), batch["frame_mask"].to(device))
        cuda_loss = float(ctc_loss(cuda_logits, batch, device).mean())
    torch.testing.assert_close(cuda_logits.cpu(), cpu_logits, atol=1e-3, rtol=1e-3)
    if abs(cuda_loss - cpu_loss) > .001:
        raise ValueError("CPU/CUDA CTC losses differ")
    # Stress an actual full-sized longest training batch; never silently shrink it.
    training = SentenceFeatureDataset(MANIFEST, "train", checkpoint["gloss_to_id"])
    lengths = read(BASELINE / "runs/bilstm/seed-42/data-audit.json")["train"]["lengths"]
    indices = sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True)[:16]
    long_batch = collate_sentences([training[i] for i in indices])
    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.0003, weight_decay=.0001)
    torch.cuda.reset_peak_memory_stats()
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        logits = model(long_batch["features"].to(device), long_batch["frame_mask"].to(device))
        loss = ctc_loss(logits, long_batch, device).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    path = OUTPUT / "compatibility/probe.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": model.state_dict(), "optimizer": optimizer.state_dict()}, path)
    restored = torch.load(path, map_location=device, weights_only=False)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, restored["weights"][name], atol=0, rtol=0)
    optimizer.load_state_dict(restored["optimizer"])
    write(OUTPUT / "protocol/gpu-acceptance.json", {"passed": True, "environment": environment(),
        "physical_gpu": PHYSICAL_GPU, "max_logit_error": float((cpu_logits - cuda_logits.cpu()).abs().max()),
        "cpu_ctc_loss": cpu_loss, "cuda_ctc_loss": cuda_loss, "stress_batch_size": 16,
        "stress_max_frames": int(long_batch["input_lengths"].max()),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "probe_role": "compatibility only; never used to initialize formal training"})


def verify_deployment(seed):
    import torch
    import numpy as np
    sys.path.insert(0, str(ROOT / "ai/src"))
    from cv_pipeline.sequence import decode_glosses, read_sentence_manifest, feature_path_for, feature_receipt
    from cv_pipeline.sentence_metrics import quality_scopes
    package = OUTPUT / f"exports/bilstm/seed-{seed}"
    script = torch.jit.load(str(package / "model-scripted.pt"), map_location="cuda").eval()
    mapping = read(package / "vocabulary.json")
    ids = {i: g for g, i in mapping.items()}
    records = {r["sample_id"]: r for r in read_sentence_manifest(MANIFEST)}
    result = {}
    with torch.inference_mode():
        for split in ("val", "test"):
            rows = [json.loads(line) for line in (OUTPUT / f"predictions/bilstm/seed-{seed}/{split}/predictions.jsonl").read_text().splitlines()]
            for row in rows:
                if row.get("input_status") == "qa_rejected":
                    if row["predicted_glosses"] != []:
                        raise ValueError("QA failure prediction must be empty")
                    continue
                record = records[row["sample_id"]]
                path = feature_path_for(MANIFEST, record)
                receipt = feature_receipt(MANIFEST, record)
                if sha(path) != receipt["feature_sha256"]:
                    raise ValueError("deployment feature hash changed")
                with np.load(path, allow_pickle=False) as values:
                    x = torch.from_numpy(values["features"].copy()).unsqueeze(0).to("cuda")
                lengths = torch.tensor([receipt["frames"]], dtype=torch.int64)
                actual = decode_glosses(script(x, lengths), lengths, ids)[0]
                if actual != row["predicted_glosses"]:
                    raise ValueError("CUDA export differs from CUDA eager: " + row["sample_id"])
            result[split] = {"sentences": len(rows), "identical_gloss_arrays": True,
                             "quality_scopes": quality_scopes(rows, list(mapping))}
    write(OUTPUT / f"metrics/deployment-seed-{seed}.json", {"status": "completed", "device": "cuda",
        "export_sha256": sha(package / "model-scripted.pt"), "splits": result})


def summarize():
    verify_preservation()
    rows = []
    for seed in SEEDS:
        run = OUTPUT / f"runs/bilstm/seed-{seed}"
        verify_learning(read(run / "config.json"), seed)
        history = read(run / "history.json")
        val = read(OUTPUT / f"predictions/bilstm/seed-{seed}/val/metrics.json")
        test = read(OUTPUT / f"predictions/bilstm/seed-{seed}/test/metrics.json")
        size = read(OUTPUT / f"exports/bilstm/seed-{seed}/size.json")
        latencies = [read(OUTPUT / f"latency/seed-{seed}/process-{i}/latency.json") for i in range(3)]
        best = min(history, key=lambda r: (r["val_multi_wer"], r["val_wer"], r["epoch"]))
        if abs(best["val_multi_wer"] - val["quality_scopes"]["closed_multi"]["wer"]) > 1e-10:
            raise ValueError("CUDA validation/selected checkpoint mismatch")
        if {v["checkpoint_sha256"] for v in [val, test, size, *latencies]} != {sha(run / "best.pt")}:
            raise ValueError("benchmark artifact/checkpoint mismatch")
        if any(v["device"] != "cuda" for v in latencies) or val["model_name"] != "bilstm":
            raise ValueError("GPU benchmark includes a non-CUDA or non-BiLSTM result")
        if not all(v["identical_gloss_arrays"] for v in read(OUTPUT / f"metrics/deployment-seed-{seed}.json")["splits"].values()):
            raise ValueError("deployment quality was not verified")
        resources = {}
        for scope in ("model_only_ms", "recognition_ms"):
            p95 = [v["groups"]["actual_val_distribution"][scope]["all"]["p95_ms"] for v in latencies]
            resources[scope] = {"process_p95_ms": p95, "p95_process_median_ms": statistics.median(p95)}
        rows.append({"seed": seed, "best_epoch": best["epoch"], "epochs": len(history),
            "checkpoint_sha256": sha(run / "best.pt"), "validation": val["quality_scopes"],
            "test": test["quality_scopes"], "latency": resources, "size": size})
    aggregate = {}
    for scope in ("closed_all", "closed_multi", "closed_single"):
        aggregate[scope] = {}
        if len({tuple(r["test"][scope]["reference_supported_labels"]) for r in rows}) != 1:
            raise ValueError("test reference scopes differ between seeds")
        for metric in ("aligned_token_macro_f1_ref_supported", "wer", "sentence_exact_match"):
            values = [r["test"][scope][metric] for r in rows]
            aggregate[scope][metric] = {"mean": statistics.mean(values), "sample_std": statistics.stdev(values)}
    write(OUTPUT / "reports/summary.json", {"status": "completed_with_input_failure", "rows": rows,
        "aggregate": aggregate, "training_device": "cuda", "evaluation_device": "cuda",
        "latency_device": "cuda", "physical_gpu": PHYSICAL_GPU,
        "contract_sha256": sha(OUTPUT / "protocol/contract.json"), "preserved_files_verified": len(read(PRESERVATION)["files"])})
    lines = ["# BiLSTM GPU 재학습·검증·최종 테스트·벤치마크 결과", "",
        f"- 완료 UTC: {stamp()}, 상태: `completed_with_input_failure`.",
        "- 기존 CPU BiLSTM 결과와 체크포인트를 보존하고 seeds 42/123/2026을 scratch CUDA FP32로 재학습했다.",
        "- 동일 데이터·모델·학습 예산·checkpoint 선택 규칙이다. 제한 캐시는 저장 방식만 변경한다.",
        "- 학습·품질 평가·추론 지연은 GPU 1 TITAN Xp / Torch 2.9.1+cu126로 기록했다. Size/export 생성은 CPU tensor를 쓰며 활성 FP32 가중치는 동일하다.",
        "- ST-GCN과 TCN 전체 작업 종료 후 순차 실행했다. CPU 지연과 CUDA 지연을 같은 열에서 비교하지 않는다.",
        "- 주 성능은 다중 gloss test의 3-seed 평균±표본 표준편차다. 과거 test를 관측한 뒤 재실험이며 미관측 독립 test로 주장하지 않는다.", "",
        "| Scope | Aligned Macro F1 | Corpus WER | Sequence exact match |", "|---|---:|---:|---:|"]
    for scope, metrics in aggregate.items():
        cells = [f"{metrics[k]['mean']:.6f} ± {metrics[k]['sample_std']:.6f}" for k in ("aligned_token_macro_f1_ref_supported", "wer", "sentence_exact_match")]
        lines.append("| " + scope + " | " + " | ".join(cells) + " |")
    lines += ["", "| Seed | Best/epochs | CUDA recognition p95 ms | Active params | Deployment MiB |",
              "|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['seed']} | {r['best_epoch']}/{r['epochs']} | {r['latency']['recognition_ms']['p95_process_median_ms']:.3f} | {r['size']['active_inference_parameters']:,} | {r['size']['deployment_package_bytes']/1024**2:.3f} |")
    lines += ["", "- CUDA batch=1 / FP32 / 동시요청1. 길이별 warmup20·100회 측정 및 실제 val 분포를 독립3 process에서 기록했다.",
        "- Recognition은 RAM feature 이후 전송+forward+decode다. Session E2E·원본 landmark 추출·네트워크는 미측정이다.",
        "- 기존 불완전 test 원천 1개는 모델 추론 없이 빈 배열로 전체 test1187개에 포함했다. 제외·다른 각도 교체·QA 완화는 하지 않았다.",
        "- 같은 실제 TorchScript를 CUDA에서 유효 val/test 전체에 적용해 eager gloss 배열과의 일치를 확인했다.",
        f"- 기존 CPU 결과: `{BASELINE}`. 새 GPU 결과: `{OUTPUT}`.",
        f"- 기본 배포 seed는 사전 지정한42다: `{OUTPUT}/exports/bilstm/seed-42/model-scripted.pt`.",
        "- 새로운 signer·문장 조합·MediaPipe/의료 도메인 일반화와 ST-GCN GPU 지연의 공통 재측정은 별도 검증 대상이다.", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    status("completed_with_input_failure", "summary", report=str(REPORT))


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_preservation()
        wait_for_dependency()
        while True:
            try:
                require_idle_gpu()
                break
            except RuntimeError as exc:
                status("waiting_for_idle_gpu", "isolation", reason=str(exc))
                time.sleep(60)
        contract = {"version": "bilstm-cuda-scratch-v1", "seeds": list(SEEDS), "physical_gpu": PHYSICAL_GPU,
            "training": "scratch FP32 CUDA", "evaluation": "CUDA eager and CUDA TorchScript",
            "latency": "CUDA batch1/FP32/3 independent processes, no concurrent workload",
            "baseline_summary_sha256": sha(BASELINE / "reports/summary.json"), "manifest_sha256": sha(MANIFEST),
            "vocabulary_sha256": sha(VOCAB), "preservation_sha256": sha(PRESERVATION),
            "runner_sha256": sha(Path(__file__)), "bounded_runtime_sha256": sha(RUNTIME),
            "dependencies": [{"path": str(p), "status": read(p)} for p, _ in DEPENDENCIES], "test_already_observed": True,
            "training_args": {str(s): training_args(s, OUTPUT / f"runs/bilstm/seed-{s}") for s in SEEDS}}
        path = OUTPUT / "protocol/contract.json"
        if path.exists() and read(path) != contract:
            raise ValueError("queued BiLSTM CUDA campaign contract changed")
        if not path.exists():
            write(path, contract)
        panel = OUTPUT / "latency/latency_samples.json"
        rejection = OUTPUT / "protocol/test-input-rejections.json"
        for source, dest in [(BASELINE / "latency/latency_samples.json", panel),
                             (BASELINE / "protocol/test-input-rejections.json", rejection)]:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and sha(dest) != sha(source):
                raise ValueError("shared panel/input QA policy changed")
            if not dest.exists():
                shutil.copy2(source, dest)
        run_step("gpu-acceptance", [GPU, "-u", Path(__file__), "--gpu-check"])
        diagnostic = OUTPUT / "runs/diagnostic-overfit20"
        arguments = training_args(42, diagnostic, diagnostic=True)
        if (diagnostic / "last.pt").exists():
            arguments += ["--resume", str(diagnostic / "last.pt")]
        run_step("diagnostic-overfit20", [GPU, "-u", RUNTIME, *arguments])
        if min(r["val_wer"] for r in read(diagnostic / "history.json")) > .05:
            raise ValueError("real CUDA sentence overfit gate failed")
        for seed in SEEDS:
            run = OUTPUT / f"runs/bilstm/seed-{seed}"
            arguments = training_args(seed, run)
            if (run / "last.pt").exists():
                arguments += ["--resume", str(run / "last.pt")]
            run_step(f"train-{seed}", [GPU, "-u", RUNTIME, *arguments])
            verify_learning(read(run / "config.json"), seed)
            run_step(f"val-{seed}", module("evaluate_sequence", "--manifest", MANIFEST,
                "--checkpoint", run / "best.pt", "--split", "val", "--scope", "closed",
                "--decoder", "greedy", "--device", "cuda", "--output", OUTPUT / f"predictions/bilstm/seed-{seed}/val"))
            run_step(f"size-{seed}", module("benchmark_model_size", "--checkpoint", run / "best.pt",
                "--output", OUTPUT / f"exports/bilstm/seed-{seed}"))
        for process in range(3):
            for seed in SEEDS:
                require_idle_gpu()
                run_step(f"latency-{seed}-{process}", module("benchmark_sentence_latency", "--manifest", MANIFEST,
                    "--checkpoint", OUTPUT / f"runs/bilstm/seed-{seed}/best.pt", "--panel", panel,
                    "--device", "cuda", "--threads", 4, "--process-index", process,
                    "--output", OUTPUT / f"latency/seed-{seed}/process-{process}"))
        for seed in SEEDS:
            run = OUTPUT / f"runs/bilstm/seed-{seed}"
            frozen = OUTPUT / f"protocol/seed-{seed}-frozen.json"
            run_step(f"freeze-{seed}", module("freeze_sequence_protocol", "--manifest", MANIFEST,
                "--checkpoint", run / "best.pt", "--validation-report", OUTPUT / f"predictions/bilstm/seed-{seed}/val/metrics.json",
                "--scope", "closed", "--output", frozen))
            qa = OUTPUT / f"protocol/seed-{seed}-frozen-input-qa.json"
            expected = {**read(frozen), "parent_protocol_sha256": sha(frozen), "input_rejections_sha256": sha(rejection)}
            if qa.exists() and read(qa) != expected:
                raise ValueError("frozen QA protocol changed")
            if not qa.exists():
                write(qa, expected)
            run_step(f"test-{seed}", module("evaluate_sequence", "--manifest", MANIFEST, "--checkpoint", run / "best.pt",
                "--split", "test", "--scope", "closed", "--decoder", "greedy", "--device", "cuda",
                "--input-rejections", rejection, "--protocol", qa, "--output", OUTPUT / f"predictions/bilstm/seed-{seed}/test"))
            run_step(f"deployment-{seed}", [GPU, "-u", Path(__file__), "--verify-deployment", seed])
        summarize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-check", action="store_true")
    parser.add_argument("--verify-deployment", type=int, choices=SEEDS)
    options = parser.parse_args()
    try:
        if options.gpu_check:
            gpu_acceptance()
        elif options.verify_deployment:
            verify_deployment(options.verify_deployment)
        else:
            main()
    except Exception as exc:
        old = read(OUTPUT / "protocol/status.json") if (OUTPUT / "protocol/status.json").exists() else {}
        status("failed", old.get("step", "preflight"), error=str(exc), exception=type(exc).__name__)
        raise
