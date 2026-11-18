"""Assemble verified ST-GCN quality, latency, size and preserved model evidence."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import numpy as np
from .sequence import file_sha256
from .sentence_runtime import write_json
from .benchmark_sequence import summarize
from .report_sentence_benchmark import mean_std


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    contract = read(root / "protocol/common-contract.json")
    source = Path(contract["source_dataset_root"])
    manifest = source / "data/sentences.jsonl"
    if file_sha256(manifest) != contract["manifest_sha256"]:
        raise ValueError("common manifest changed")
    rows = []
    run_dirs = [root / f"runs/stgcn/seed-{s}" for s in contract["seeds"]]
    summarize(run_dirs)  # Validate equal content, optimization settings and unique seed sets.
    baseline_configs = [read(source / f"runs/bilstm/seed-{s}/config.json") for s in contract["seeds"]]
    for seed, run, baseline_config in zip(contract["seeds"], run_dirs, baseline_configs):
        cfg = read(run / "config.json")
        for field in ("provenance", "feature_sets", "epochs", "batch_size", "lr", "weight_decay",
                      "early_stopping", "selection_policy", "decoder"):
            if cfg[field] != baseline_config[field]:
                raise ValueError(f"ST-GCN/BiLSTM shared benchmark contract differs: {field}")
        history = read(run / "history.json")
        val = read(root / f"predictions/stgcn/seed-{seed}/val/metrics.json")
        test = read(root / f"predictions/stgcn/seed-{seed}/test/metrics.json")
        size = read(root / f"exports/stgcn/seed-{seed}/size.json")
        latency = [read(root / f"latency/seed-{seed}/process-{i}/latency.json") for i in range(3)]
        hashes = {x["checkpoint_sha256"] for x in [val, test, size] + latency}
        if len(hashes) != 1 or len({x["panel_sha256"] for x in latency}) != 1:
            raise ValueError("quality/latency/size artifacts differ")
        if next(iter(hashes)) != file_sha256(run / "best.pt"):
            raise ValueError("best checkpoint was changed")
        best = min(history, key=lambda r: (r["val_multi_wer"], r["val_wer"], r["epoch"]))
        if abs(best["val_multi_wer"] - val["quality_scopes"]["closed_multi"]["wer"]) > 1e-10:
            raise ValueError("validation-selected checkpoint mismatch")
        deployment = read(root / f"metrics/deployment-seed-{seed}.json")
        if not all(x["identical_gloss_arrays"] for x in deployment["splits"].values()):
            raise ValueError("serialized export quality differs")
        original_test = [json.loads(line) for line in (source / f"predictions/bilstm/seed-{seed}/test/predictions.jsonl").read_text().splitlines()]
        new_test = [json.loads(line) for line in (root / f"predictions/stgcn/seed-{seed}/test/predictions.jsonl").read_text().splitlines()]
        def references(values):
            return {r["sample_id"]: r["reference_glosses"] for r in values}
        if references(original_test) != references(new_test):
            raise ValueError("baseline and ST-GCN test population/references differ")
        resources = {}
        for scope in ("model_only_ms", "recognition_ms"):
            p95 = [x["groups"]["actual_val_distribution"][scope]["all"]["p95_ms"] for x in latency]
            p50 = [x["groups"]["actual_val_distribution"][scope]["all"]["p50_ms"] for x in latency]
            resources[scope] = {"process_p95_ms": p95, "p95_process_median_ms": float(np.median(p95)),
                "p95_process_range_ms": [min(p95), max(p95)], "process_p50_ms": p50,
                "p50_process_median_ms": float(np.median(p50))}
        rows.append({"seed": seed, "best_epoch": best["epoch"], "actual_epochs": len(history),
            "training_seconds": sum(r["epoch_seconds"] for r in history),
            "checkpoint_sha256": next(iter(hashes)), "coverage": test["coverage"],
            "validation": val["quality_scopes"], "test": test["quality_scopes"],
            "input_status": test.get("input_status"), "latency": resources, "size": size,
            "cold_start_ms": [x["cold_start_ms"] for x in latency]})
    scopes = ("closed_all", "closed_multi", "closed_single")
    for scope in scopes:
        if len({tuple(r["test"][scope]["reference_supported_labels"]) for r in rows}) != 1:
            raise ValueError("different reference-supported labels across seeds")
    aggregate = {split: {scope: {metric: mean_std([r[split][scope][metric] for r in rows])
        for metric in ("aligned_token_macro_f1_ref_supported", "wer", "sentence_exact_match")}
        for scope in scopes} for split in ("validation", "test")}
    repo = Path(__file__).resolve().parents[3]
    preservation = read(Path(contract["preservation_record"]))
    for item in preservation["models"]:
        if file_sha256(repo / item["path"]) != item["sha256"]:
            raise ValueError("a preserved pre-existing model changed: " + item["path"])
    status = "completed_with_input_failure" if any(r["input_status"] == "partial_input_failure" for r in rows) else "completed"
    summary = {"status": status, "contract_sha256": file_sha256(root / "protocol/common-contract.json"),
        "campaign_sha256": file_sha256(root / "protocol/frozen-campaign.json"), "rows": rows,
        "aggregate": aggregate, "preserved_models_verified": len(preservation["models"])}
    write_json(root / "reports/summary.json", summary)
    audit = read(source / "data/sentences.audit.json")
    completed = datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d %H:%M:%S KST")
    lines = ["# ST-GCN 문장 gloss 인식 학습·검증·테스트 및 벤치마크 결과", "",
        f"- 완료 시각: **{completed}**, 상태: `{status}`.",
        f"- 재개 전 보존 커밋: `{contract['preservation_commit']}`. 기존 실패 campaign과 모델 {len(preservation['models'])}개 파일 hash를 보존했다. 이전 기록의 checkpoint 복사본도 유지했다.",
        f"- 완료 후 기존 모델 **{len(preservation['models'])}개**의 SHA-256이 모두 동일함을 재확인했다.",
        "- 모델: FP32 non-causal ST-GCN-CTC, canonical74 관절 유지, node width64, 4 ST blocks, kernel9, dilation1/2/4/8, RF121, global128/fusion256, LayerNorm, dropout0.3.",
        "- `ST-GCN!!!.md`의 4블록/k9/RF121 구조와 고정 관절 graph를 사용했다. 데이터·학습 예산·checkpoint 선택·평가 계약은 기존 공통 benchmark와 같다.",
        "- 입력: 자연 문장 전체 `[T,465]`, 출력: 한국어 표기 gloss 배열. 한국어 자유 문장 생성이나 causal streaming 결과가 아니다.",
        f"- 동일 정면 F source-backed closed 표본: {audit['accepted_counts']}; multi-gloss: {audit['multi_gloss_counts']}.",
        "- Train REAL01~16 중 06/08 제외, val REAL06/08, test REAL17/18. Scratch seeds 42/123/2026, split 고정.",
        "- 기존 BiLSTM과 manifest·feature bytes·reference·50개 ID map·optimizer budget·decoder·선택 정책 일치를 검사했다.", "",
        "## Validation 및 최종 test 품질", "",
        "Levenshtein 정렬의 TP/FP/FN을 corpus로 합산하고 reference support가 있는 gloss들의 F1을 평균했다. seed별 지표의 평균±표본 표준편차(ddof=1)다.", "",
        "| Split / Scope | Aligned token Macro F1 | Corpus gloss WER | Sentence exact match |",
        "|---|---:|---:|---:|"]
    for split in ("validation", "test"):
        for scope in ("closed_multi", "closed_all", "closed_single"):
            q = aggregate[split][scope]
            cells = [f"{q[k]['mean']:.6f} ± {q[k]['sample_std']:.6f}" for k in ("aligned_token_macro_f1_ref_supported", "wer", "sentence_exact_match")]
            lines.append("| " + split + " / " + scope + " | " + " | ".join(cells) + " |")
    lines += ["", "## Seed별 품질·속도·크기", "",
        "CPU eager FP32, batch=1, 동시 요청 1, intra-op 4/inter-op 1. 같은 validation 실제 T 분포의 recognition p95를 독립 3 process에서 측정했다.", "",
        "| Seed | Best/실행 epoch | Test multi F1 | Test multi WER | Recognition p50 / p95 ms | p95 process 범위 ms | Active params | 배포 MiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        q = row["test"]["closed_multi"]; lat = row["latency"]["recognition_ms"]; size = row["size"]
        lo, hi = lat["p95_process_range_ms"]
        lines.append(f"| {row['seed']} | {row['best_epoch']}/{row['actual_epochs']} | {q['aligned_token_macro_f1_ref_supported']:.6f} | {q['wer']:.6f} | {lat['p50_process_median_ms']:.3f} / {lat['p95_process_median_ms']:.3f} | {lo:.3f}–{hi:.3f} | {size['active_inference_parameters']:,} | {size['deployment_package_bytes']/1024**2:.3f} |")
    lines += ["", "## 측정 및 해석 범위", "",
        "- AdamW lr 3e-4/weight decay 1e-4, batch 16, 최대 60 epoch/patience 10, clipping 1.0. augmentation·scheduler·사전학습 없음.",
        "- 같은 train20의 진단 가중치에서 dropout/weight decay만 제거해 원래 greedy WER≤0.05 gate를 검증했다. 이 가중치는 정식 학습에 사용하지 않았다. 세 seed는 원래 dropout0.3/weight_decay1e-4로 처음부터 학습했다.",
        "- 이전 400epoch 진단 실패·맞다 누락 2개와 재개/정규화 분리 기록은 v1 및 v2의 recovery-contract.json·gate.json에 보존했다. Best 선택은 multi-gloss val WER → 전체 val WER → 이른 epoch다.",
        "- 모델별 validation에서 선택한 checkpoint·greedy decoder·seed 42 기본 배포 정책·측정 panel·기존 입력 실패 채점 규칙을 test 전에 동결했다.",
        "- 각 길이 구간 warmup 20회/측정 100회, 독립 3 process. Model-only와 recognition은 별도 forward이며 raw trials·cold-start·RAM/VRAM을 보존했다.",
        "- Recognition은 RAM feature 준비 이후 전송+forward+decode다. Session E2E·영상 landmark 추출·클라이언트 네트워크는 미측정(null)이며 1초 서비스 응답 보장으로 해석하지 않는다.",
        "- 실제 TorchScript FP32를 export하고 여러 B/T에서 logits를 검증했으며, 유효 val/test 전체에서 eager와 gloss 배열이 같은지 확인했다.",
        "- Parameter는 registered/trainable/active를 구분한다. 배포 MiB는 실제 export·어휘·전처리/decoder 파일의 bytes 합이며 training checkpoint와 RAM은 별도다.",
        "- 동일 test 1,187개 중 `NIA_SL_SEN0734_REAL17_F`는 기존 FPS QA를 실패한 19-frame 불완전 원천이다. 해당 입력은 모델 추론 없이 빈 예측으로 전체 점수에 포함한다. 다른 각도 교체·삭제·QA 완화는 하지 않았다.",
        "- 상태는 원천 입력 실패 1개를 포함한 완료다. 입력 정상만의 보조 점수·OOV/source 제외 coverage는 원본 metrics에 남는다. source가 없는 OOV 문장을 포함한 full-domain 성능은 측정하지 않았다.",
        "- Test signer 2명, 제한된 조합·희소 gloss support, 과거 test 평가 이력이 있다. 새로운 signer·자연 문장 조합·MediaPipe·의료 도메인 일반화는 추가 독립 검증이 필요하다.",
        "- 기존 BiLSTM·TCN 결과는 각각의 보고서에 보존했다. 입력·checkpoint·측정 환경을 확인한 비교와 실제 서비스 일반화는 구분한다.", "",
        "## 산출물과 재개", "", f"- 실험 루트: `{root}`",
        f"- 공통 데이터·feature(변경 없음): `{source}/data/`",
        "- `runs/stgcn/seed-*`: best/last checkpoint, config·history·data audit·optimizer/RNG.",
        "- `predictions/stgcn/seed-*/{val,test}`: 표본별 reference/prediction·S/D/I·scope F1·per-gloss·confusion.",
        "- `latency/seed-*/process-*`: batch=1 raw trials와 process별 p50/p95·메모리·cold-start.",
        "- `exports/stgcn/seed-*`: 실제 TorchScript·weights·어휘·runtime·size/hash 증거.",
        "- `reports/summary.json`: 전체 seed 및 scope 평균/표준편차의 기계 판독 원본.",
        "- 실행기: `ai/scripts/run_sentence_stgcn_campaign.py`. 완료 단계를 유지하고 미완료 학습은 last.pt의 epoch 경계에서 재개한다.",
        "- 사전 선택 기본 배포 seed: **42**. test 결과로 seed를 재선택하지 않았다.", "",
        "기본 checkpoint:", "", f"`{root}/runs/stgcn/seed-42/best.pt`", "",
        "기본 배포 artifact:", "", f"`{root}/exports/stgcn/seed-42/model-scripted.pt`", ""]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
