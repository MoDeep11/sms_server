"""Render the 49-label training/evaluation and source cleanup record."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path


def read_json(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def link(path: Path, label: str) -> str:
    return f"[{label}](<{path.resolve()}>)"


def render(artifact: Path, output: Path) -> None:
    run = artifact / "runs/bilstm-t45-seed42"
    prep = read_json(artifact / "preparation-report.json")
    history = read_json(run / "history.json", [])
    best = max(history, key=lambda r: r["val_macro_f1"]) if history else None
    metrics = {split: read_json(run / split / "metrics.json") for split in ("train", "val", "test")}
    cleanup = read_json(artifact / "cleanup-execution.json", read_json(artifact / "cleanup-plan.json", {}))
    encoder = read_json(artifact / "encoder-transfer.json", {})
    status = "학습·독립 평가·원천 정리 완료" if metrics["test"] and cleanup.get("completed") else "학습/검증 진행 중; 원천 삭제는 최종 검증 후 수행"
    now = datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d %H:%M:%S KST")
    lines = [
        "# 의미 정정 49-label BiLSTM 단어 모델 학습·시험 보고서", "",
        f"- 작성/갱신: {now}", f"- 상태: **{status}**",
        "- 목적: 문장 BiLSTM-CTC로 전이 가능한 단어 encoder baseline 확보.",
        "- 기존 코드 보존 커밋: `528294a`. 기존 문장 개발 중인 변경과 사용자 작업은 보존했다.", "",
        "## 1. 범위와 데이터 정정", "",
        "이 모델은 고립 단어 구간에서 한국어 gloss 하나를 인식하는 BiLSTM-Attention이다. 자연스러운 문장 번역 모델 자체가 학습됐다는 뜻은 아니다.", "",
        "| 제외 WORD ID | 기존 표기 | 제외 이유 |", "|---|---|---|",
        "| WORD0005 | 눈 | 내리는 눈(雪) |", "| WORD1599 | 다리 | 건너는 다리(橋) |",
        "| WORD2553 | 찔리다 | 양심에 찔리다 계열 |", "| WORD2639 | 팔 | 숫자 8 |", "",
        "올바른 `눈=WORD1372`, `찔리다=WORD2481`, `팔=WORD1147`은 유지했다. 신체 다리의 대체 데이터가 없어 `다리` label은 제외했다.",
        f"총 {prep['original_samples']:,}개 중 {prep['excluded_samples']:,}개 제외 → **{prep['semantic_samples']:,}개, 49 labels, 64 WORD IDs**.", "",
        "단어별 deterministic 전처리가 완료된 기존 common2d T45 특징을 재사용했다. 각 sample ID·WORD ID·signer·angle·label을 원천 manifest와 대조한 뒤 제외·재분할·ID 재매핑했다. 이전 학습 가중치는 사용하지 않았다.", "",
        "| split | 원본 partition | signer | 표본 |", "|---|---|---|---:|",
        "| train | AI Hub Training | REAL01~16에서 REAL06/08 제외, 14명 | 4,335 |",
        "| val | AI Hub Training | REAL06, REAL08 | 630 |",
        "| test | AI Hub Validation | REAL17, REAL18 | 630 |", "",
        "signer/group overlap 0, 각 split 49-class와 D/F/L/R/U coverage 확인, NaN/Inf 0. 이전 v1 checkpoint는 REAL17/18을 학습했으므로 초기값으로 사용하지 않았다.", "",
        "## 2. 학습 설정", "",
        "| 항목 | 설정 |", "|---|---|",
        "| 입력 | annotation crop + 앞뒤 4 frame context, T45, common2d 465차원 |",
        "| 모델 | BiLSTM 2층, hidden=256, bidirectional + attention pooling |",
        "| dropout / batch | 0.3 / 128 |",
        "| optimizer | AdamW, lr 3e-4, weight decay 1e-4 |",
        "| loss | inverse-sqrt class weight + CrossEntropy label smoothing 0.05 |",
        "| scheduler / clip | cosine / gradient norm 1.0 |",
        "| augmentation | train만 작은 좌표 jitter·희소/짧은 frame dropout, flip 없음 |",
        "| 실행 | PyTorch 2.9.1+cpu, CPU thread 4, workers=0, seed42 |",
        "| 선택 | 최대 60 epoch, val macro-F1 최대 checkpoint, patience 15 |", "",
        "최종 test는 epoch·checkpoint·frame 길이 선택에 사용하지 않고 학습 종료 후 고정된 best checkpoint에 한 번 실행한다. T45/seed42 단일 baseline이며 다중 길이·3-seed 정식 benchmark는 수행하지 않았다.", "",
    ]
    if best:
        lines += [f"현재/최종 완료 epoch: **{len(history)}**, validation best epoch: **{best['epoch']}**, best val macro-F1: **{best['val_macro_f1']:.6f}**.", ""]
    lines += ["## 3. 독립 평가 결과", "", "| 지표 | train (augmentation off) | val | official test |", "|---|---:|---:|---:|"]
    for key, name in (("samples", "표본"), ("accuracy", "정확도"), ("macro_precision", "macro precision"),
                      ("macro_recall", "macro recall"), ("macro_f1", "macro-F1"), ("loss", "CE loss"),
                      ("expected_calibration_error", "ECE")):
        vals = []
        for split in ("train", "val", "test"):
            value = metrics[split][key] if metrics[split] else None
            vals.append("대기" if value is None else str(value) if key == "samples" else f"{value:.6f}")
        lines.append(f"| {name} | {' | '.join(vals)} |")
    lines += ["", "고립 단어 accuracy/macro-F1은 문장 gloss WER·한국어 번역 성능과 별개다. 이전 50-class v1의 macro-F1 0.9711은 label 의미와 split이 달라 동일 조건 개선량으로 비교하지 않는다.", ""]
    if metrics["test"]:
        validation_rows = read_csv(run / "val/per_class.csv")
        validation_low = [r for r in validation_rows if float(r["recall"]) < 0.8]
        lines += ["validation의 class recall 0.80 미달: " + (
            ", ".join(f"{r['label']}={float(r['recall']):.2f}" for r in validation_low) if validation_low else "없음"
        ) + ". 따라서 macro-F1 기준을 통과했어도 모든 class recall 기준까지 통과한 최종 배포 모델로 판정하지 않는다.", ""]
        rows = read_csv(run / "test/per_class.csv")
        worst = sorted(rows, key=lambda r: (float(r["recall"]), float(r["f1"])))[:10]
        passed = sum(float(r["recall"]) >= 0.8 for r in rows)
        lines += ["### 클래스별 확인", "", f"test recall 0.80 이상: **{passed}/49 classes**. 미달 항목은 오류 분석 대상으로 남기며 test 결과에 맞춰 재학습하지 않았다.", "",
                  "| label | support | precision | recall | F1 |", "|---|---:|---:|---:|---:|"]
        for r in worst:
            lines.append(f"| {r['label']} | {r['support']} | {float(r['precision']):.4f} | {float(r['recall']):.4f} | {float(r['f1']):.4f} |")
        lines += ["", "전체 49개 class와 sample별 truth/prediction은 아래 CSV에 보존했다. WORD ID별 분석에는 존재하지 않는 다른 class로 희석되는 macro-F1 대신 `per_word_id_target_recall.csv`의 target recall을 사용한다.", "",
                  "### signer·angle과 지연", "", "| 구분 | 항목 | 표본 | 정확도 | macro-F1 |", "|---|---|---:|---:|---:|"]
        for name, filename, field in (("signer", "per_signer.csv", "signer_id"), ("angle", "per_angle.csv", "angle")):
            for r in read_csv(run / "test" / filename):
                lines.append(f"| {name} | {r[field]} | {r['samples']} | {float(r['accuracy']):.4f} | {float(r['macro_f1']):.4f} |")
        latency = read_json(run / "test/latency.json")
        lines += ["", f"CPU batch=1 모델 추론: p50 **{latency['p50_ms']:.2f}ms**, p95 **{latency['p95_ms']:.2f}ms**. 평가 프로세스 peak RSS {latency['peak_rss_mb']:.1f}MiB. 영상 디코딩·MediaPipe·전처리·한국어 생성 시간은 포함하지 않는다.", ""]
        mistakes = [r for r in read_csv(run / "test/predictions.csv") if r["correct"] == "0"]
        pairs = Counter((r["reference"], r["prediction"]) for r in mistakes)
        lines += ["### 주요 test 혼동", "", "| 정답 → 예측 | 횟수 |", "|---|---:|"]
        for (ref, hyp), count in pairs.most_common(10):
            lines.append(f"| {ref} → {hyp} | {count} |")
        if not pairs:
            lines.append("| 오분류 없음 | 0 |")
        lines += [""]
    lines += ["## 4. 문장 모델의 초기 encoder로 사용하는 방법", "",
              "`best.pt`의 LayerNorm/BiLSTM encoder를 CTC 모델로 전이하고 attention pooling·49-class head는 문장 예측에 사용하지 않는다. 문장용 per-frame CTC head는 새로 학습한다.",
              "문장 vocabulary가 49개와 다르면 label ID를 억지로 맞추지 않고 encoder-only로 전이한다. 현재 문장 trainer의 strict label-map 검사는 별도 명시적 전이 옵션 보완이 필요하다.",
              "문장 test signer는 이 checkpoint의 train/validation signer와 겹치지 않아야 한다. REAL17/18은 이 모델의 최종 시험에 한 번 사용했으므로, 이를 활용해 반복 개발할 경우 새로운 독립 holdout도 계획해야 한다.", "",
              "encoder 전이 검사: " + ("통과. 49/97/318개 gloss의 새 CTC head에 encoder 18개 parameter tensor가 정확히 전달됐고, 짧은 문장의 단독/혼합 batch 출력 차이는 6e-8 이하였다. CTC head 자체를 학습한 결과는 아니다." if encoder.get("passed") else "최종 checkpoint 확정 후 수행"), "",
              "unknown/background는 학습하지 않았다. 웹캠의 무동작·부분 수어 거절 성능, 실제 문장 번역, MediaPipe domain adaptation 성능은 이 실험으로 입증되지 않는다.", "",
              "## 5. 단어 원천 데이터 정리", "",
              "사용자 요청에 따라 REAL01 정면(F)을 확인용으로 보존한다. 원래 의미가 잘못된 WORD ID도 확인용 자료에는 남지만 49-class 학습에는 포함하지 않았다.", "",
              "| 보존 항목 | 수량 |", "|---|---:|", "| REAL01 F 단어 영상 | 67개 |", "| REAL01 F 단어 keypoint clip | 67개 |", "| REAL01 F 단어 morpheme JSON | 3,000개 |",
              "| 기존·새 모델 checkpoint, 라벨, manifest, 결과 | 보존 |", "| 새 49-class train/val/test feature shard | 전부 보존 |", "| REAL/SEN 문장 주석·keypoint·ZIP 및 CROWD 자료 | 전부 보존 |", ""]
    if cleanup:
        lines += [f"정리 상태: **{'완료' if cleanup.get('completed') else '삭제 전 목록·보존 해시 확인 완료, 실행 대기'}**.",
                  f"대상: keypoint {cleanup['counts'].get('delete_keypoint_clips', 0):,} clips, raw metadata {cleanup['counts'].get('delete_metadata', 0):,} JSON, WORD ZIP {cleanup['counts'].get('delete_archives', 0)}개, 구형 shard 디렉터리 {cleanup['counts'].get('delete_old_shard_sets', 0)}개.",
                  f"목록 기준 삭제 대상 파일 {cleanup['delete_files']:,}개, 할당 크기 약 **{cleanup['delete_allocated_bytes']/2**30:.2f}GiB**."]
        if cleanup.get("completed"):
            freed = cleanup["free_after_bytes"] - cleanup["free_before_bytes"]
            lines += [f"실제 파일시스템 여유 증가 **{freed/2**30:.2f}GiB**, 정리 후 여유 **{cleanup['free_after_bytes']/2**30:.2f}GiB**.",
                      f"보존 파일 {cleanup['retained_hashes_verified']:,}개의 크기·SHA-256을 삭제 후 다시 대조했다."]
    lines += ["", "원천 정리는 되돌릴 수 없다. 원래의 전체 raw JSON/ZIP으로 전처리를 바꿔 재실험하려면 다시 다운로드해야 한다. 이번 baseline의 재학습·평가는 보존한 49-class feature shard로 가능하다. Git 커밋은 삭제한 원천 자료의 백업이 아니다.", "",
              "## 6. 산출물과 재현", ""]
    for file, label in ((artifact / "features/metadata.json", "49-class feature·split·학습 signer metadata"),
                        (artifact / "real49.official-test-v2.csv", "정정 manifest"),
                        (artifact / "preparation-report.json", "의미 정정·특징 재사용 QA"),
                        (run / "best.pt", "선택된 best checkpoint"), (run / "last.pt", "마지막 checkpoint"),
                        (run / "history.json", "epoch 학습 기록"), (run / "config.json", "학습 설정"),
                        (run / "test/per_class.csv", "전체 class 결과"), (run / "test/predictions.csv", "표본별 시험 예측"),
                        (run / "test/per_word_id_target_recall.csv", "WORD ID별 target recall"),
                        (run / "test/confusion_matrix.png", "시험 confusion matrix"),
                        (artifact / "retained-files.csv", "삭제 전 보존 파일 해시"),
                        (artifact / "cleanup-execution.json", "원천 삭제 실행 기록")):
        if file.exists():
            lines.append(f"- {link(file, label)}")
    lines += ["", "학습 실행:", "", "```bash", "OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.train \\",
              "  --data ai/artifacts/word49-semantic-official-v1/features \\",
              "  --output ai/artifacts/word49-semantic-official-v1/runs/bilstm-t45-seed42 \\",
              "  --model bilstm --epochs 60 --batch-size 128 --workers 0 --early-stopping 15 --seed 42 --device cpu", "```", "",
              "새로운 재학습은 기존 run을 덮어쓰지 않도록 output을 새 경로로 지정한다. test 재평가를 모델 선택에 반복 사용하지 않는다.", ""]
    verification = read_json(artifact / "verification.json", {})
    if verification:
        lines += ["자동 검증: " + verification.get("pytest", "대기") + ". 의미 제외 목록·49개 vocabulary·평가 split 차단·표본별 예측·WORD ID target recall 검증 등을 포함한다.", ""]
    if metrics["test"]:
        lines += ["선택 checkpoint SHA-256: `" + metrics["test"]["checkpoint_sha256"] + "`.",
                  "입력 manifest SHA-256: `" + prep["manifest_sha256"] + "`.", ""]
    output.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.artifact, args.output)
