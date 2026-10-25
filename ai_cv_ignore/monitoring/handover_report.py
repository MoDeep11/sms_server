"""Render measured three-model handover reports; no model execution or test tuning."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOTS = {
    "bilstm": "sentence-benchmark-v1",
    "tcn": "sentence-tcn-benchmark-v1",
    "stgcn": "sentence-stgcn-benchmark-v2",
}
NAMES = {"bilstm": "BiLSTM", "tcn": "TCN", "stgcn": "ST-GCN"}


def sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(part)
    return value.hexdigest()


def choose(summaries: dict, policy: dict) -> dict:
    # Test metrics never participate in candidate or seed selection.
    quality = {name: value["aggregate"]["validation"]["closed_multi"]["wer"]["mean"]
               for name, value in summaries.items()}
    best = min(quality.values())
    eligible = [name for name in summaries if quality[name] <= best + policy["absolute_wer_tolerance"]]
    def key(name):
        row = next(row for row in summaries[name]["rows"] if row["seed"] == policy["seed"])
        return (row["latency"]["recognition_ms"]["p95_process_median_ms"],
                row["size"]["deployment_package_bytes"], quality[name], name)
    winner = min(eligible, key=key)
    return {"model": winner, "seed": policy["seed"], "eligible_models": eligible,
            "validation_multi_wer": quality, "policy": policy}


def compact(summary: dict, source: Path, root: Path) -> dict:
    metrics = ("sentences", "reference_tokens", "wer", "substitutions", "deletions", "insertions",
               "aligned_token_macro_f1_ref_supported", "sentence_exact_match")
    return {"source": str(source.relative_to(root)), "source_sha256": sha(source),
            "status": summary["status"], "contract_sha256": summary["contract_sha256"],
            "campaign_sha256": summary["campaign_sha256"], "aggregate": summary["aggregate"],
            "rows": [{
                **{k: row[k] for k in ("seed", "best_epoch", "actual_epochs", "checkpoint_sha256", "coverage")},
                **{split: {scope: {k: data[k] for k in metrics} for scope, data in row[split].items()}
                   for split in ("validation", "test")},
                "latency": row["latency"],
                "size": {k: row["size"][k] for k in ("active_inference_parameters", "deployment_package_bytes")},
            } for row in summary["rows"]]}


def aggregate_table(summaries: dict, split: str) -> list[str]:
    lines = ["| 모델 / scope | WER ↓ | 정렬 token Macro F1 ↑ | Sentence exact ↑ |",
             "|---|---:|---:|---:|"]
    for scope in ("closed_multi", "closed_all", "closed_single"):
        for model, summary in summaries.items():
            cells = []
            for key in ("wer", "aligned_token_macro_f1_ref_supported", "sentence_exact_match"):
                value = summary["aggregate"][split][scope][key]
                cells.append(f"{value['mean']:.6f} ± {value['sample_std']:.6f}")
            lines.append(f"| {NAMES[model]} / {scope} | " + " | ".join(cells) + " |")
    return lines


def render_benchmark(summaries: dict, decision: dict, completed: str) -> str:
    model, seed = decision["model"], decision["seed"]
    name = NAMES[model]
    lines = ["# 문장 수어 모델 최종 벤치마크와 개발 기본 모델", "",
        f"갱신 시각: **{completed}**. 세 모델의 3-seed 학습·검증·export·속도/크기 측정·test·export 품질 대조를 모두 확인했다. **개발 기본 모델은 {name} seed {seed}**다. 세 모델 모두 원천 입력 QA 실패 1개를 포함한 `completed_with_input_failure` 상태다.",
        "", "## 근거와 선택 규칙", "",
        "실측값의 기계 판독 원본은 [최종 근거 스냅샷](ai/config/benchmark-evidence-final.json)에 있다. 각 원본 summary 경로와 SHA-256, seed별 지표·공통 계약 hash를 함께 보존했다. 모델 가중치·데이터·전체 예측과 raw latency는 `ai/artifacts/`에 있으며 Git 제외 대상이다.",
        "", "설계와 과거 기록: [BiLSTM](ai_cv_ignore/BiLSTM!!!.md), [TCN](ai_cv_ignore/TCN!!!.md), [ST-GCN](ai_cv_ignore/ST-GCN!!!.md), [ST-GCN v2 최종 보고서](ai_cv_ignore/ai/reports/ST-GCN_training_benchmark_v2.md). v1 실패와 복구는 삭제하지 않고 별도 이력으로 남겼다.",
        "", "사용자 지정 [노션 페이지](https://app.notion.com/p/39b7bd56bab180f1bbd5f48a55e8cee7?source=copy_link)는 이전 조사에서 접근 불가였으므로 노션의 별도 팀 결정이나 개인별 담당 귀속까지 확인한 문서는 아니다.",
        "", f"선택은 **validation multi-gloss WER 평균의 최솟값 + {decision['policy']['absolute_wer_tolerance']:.2f}(절대 WER)** 이내인 후보에서 seed42 CPU recognition p95 → 배포 bytes → val WER 순으로 정한다. 이 규칙은 ST-GCN 최종 결과가 생기기 전에 [점검 설정](ai_cv_ignore/monitoring/watch-config.json)에 저장했다. 기존 두 모델 test를 이미 본 이력이 있어 세 모델 최초 실험 전체의 사전등록으로 소급하지 않는다. Test 점수로 모델·seed를 재튜닝하지 않았고 기본 seed42를 유지했다.",
        "", f"품질 근접 후보: {', '.join(NAMES[x] for x in decision['eligible_models'])}. 위 선택은 후속 개발의 운영상 기본값이며 모든 품질 항목에서의 우월성이나 서비스 배포 인증을 뜻하지 않는다. Macro F1·seed 변동·희소 gloss recall도 함께 검토한다.",
        "", "## 공통 조건", "",
        "새 문장 50 gloss + blank, canonical74/common2d74의 전체 문장 `[T,465]`, 정면 F source-backed closed 입력이다. Train/val/test=8,262/1,181/1,187문장, multi-gloss=7,637/1,091/1,099문장. Train은 REAL01~16 중 REAL06/08 제외, val은 REAL06/08, test는 REAL17/18이다.",
        "", "Seeds42/123/2026을 scratch로 학습했다. AdamW lr3e-4/weight decay1e-4, batch16, 최대60epoch/patience10, clipping1.0, augmentation/scheduler 없음. Best는 multi val WER → 전체 val WER → 이른 epoch로 정했고 greedy CTC decoder를 사용했다. ST-GCN의 복구 진단 가중치는 정식 초기값으로 사용하지 않았다.",
        "", "BiLSTM은 hidden256/2층 양방향, TCN은 width256/6블록/k3/dilations1,2,4,8,16,32/RF253, ST-GCN은 canonical74 graph/node64/4블록/k9/dilations1,2,4,8/RF121/global128/fusion256이다. TCN의 실제 6/k3 구조와 과거 공통 제안의 4/k9를 구분한다.",
        "", "WER=(S+D+I)/reference tokens. Macro F1은 Levenshtein 정렬 TP/FP/FN을 corpus에 합산한 뒤 reference support가 있는 gloss들의 F1 평균이다. Exact는 전체 gloss 배열의 완전 일치율이다. 아래는 seed3개의 평균±표본 표준편차(ddof=1), 0~1 척도다. `1-WER`를 일반 Accuracy라고 부르지 않는다.",
        "", "## Validation", "", *aggregate_table(summaries, "validation"),
        "", "## 최종 test", "", *aggregate_table(summaries, "test"),
        "", "## Seed별 품질·속도·크기", "",
        "CPU eager FP32, batch1, 동시 요청1, intra-op4/inter-op1, 동일 validation 실제 T 분포다. 독립3 process, 길이별 warmup20/측정100을 사용했다. p50/p95는 process별 통계의 중앙값이다. Recognition은 RAM 특징 이후 전송+forward+decode이며 model-only는 별도 forward로 측정했다.",
        "", "| 모델 / seed | Best/실행 epoch | Test multi WER | Test multi F1 | Recognition p50 / p95 ms | Active params | 배포 MiB |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for model_key, summary in summaries.items():
        for row in summary["rows"]:
            quality = row["test"]["closed_multi"]
            latency, size = row["latency"]["recognition_ms"], row["size"]
            lines.append(f"| {NAMES[model_key]} / {row['seed']} | {row['best_epoch']}/{row['actual_epochs']} | {quality['wer']:.6f} | {quality['aligned_token_macro_f1_ref_supported']:.6f} | {latency['p50_process_median_ms']:.3f} / {latency['p95_process_median_ms']:.3f} | {size['active_inference_parameters']:,} | {size['deployment_package_bytes']/1024**2:.3f} |")
    lines += ["", "배포 MiB는 실제 TorchScript와 vocabulary/preprocessing/decoder의 bytes 합이며 중복 audit용 inference weights·optimizer·프로세스 RAM을 제외한다. p95 process 범위와 model-only 수치는 최종 근거 JSON에 보존했다.",
        "", "| 모델 / seed | S | D | I | Multi reference tokens |", "|---|---:|---:|---:|---:|"]
    for key, summary in summaries.items():
        for row in summary["rows"]:
            q = row["test"]["closed_multi"]
            lines.append(f"| {NAMES[key]} / {row['seed']} | {q['substitutions']} | {q['deletions']} | {q['insertions']} | {q['reference_tokens']} |")
    selected = next(x for x in summaries[model]["rows"] if x["seed"] == seed)
    lines += ["", "## 선택한 파일과 해석 한계", "",
        f"기본 checkpoint: `ai/artifacts/{ROOTS[model]}/runs/{model}/seed-{seed}/best.pt`.",
        f"기본 배포 파일: `ai/artifacts/{ROOTS[model]}/exports/{model}/seed-{seed}/model-scripted.pt`.",
        f"Checkpoint SHA-256: `{selected['checkpoint_sha256']}`. 실행법은 [노트북 데모 안내](sms-demo/README.md)를 따른다. 세 모델 정식 seed42를 시험할 수 있으며 test 점수를 보고 특정 seed만 골라 대표값으로 쓰지 않는다.",
        "", "ST-GCN v1의 train20 진단은 400epoch 최저 WER=2/38=0.0526316으로 gate≤0.05를 실패했다. v2는 같은 표본·feature·reference·greedy에서 진단만 dropout/weight decay를 제거해 추가1epoch WER0을 확인했다. 정식3seed는 원래 정규화 조건에서 모두 scratch다. 진단 성공을 test 성능으로 바꿔 적지 않았다.",
        "", "공통 test `NIA_SL_SEN0734_REAL17_F`의 19프레임/5.534초(3.433fps) 원천 QA 실패1개는 삭제·다른 각도로 교체·gate 완화 없이 빈 예측으로 전체1,187개 점수에 포함했다. 실제 추론은1,186개, 거부율 약0.084%다.",
        "", "Test signer는2명이고 이전 단어 평가 이력이 있다. 새로운 signer, 원천 없는 OOV/full-domain, 실제 MediaPipe, 의료·응급 문장, 희소/critical gloss recall, 통계적 paired 비교는 추가 검증이 필요하다. 49단어 분류 F1이나 318어휘 coverage를 문장 WER와 혼합하지 않는다.",
        "", "Session E2E·영상 landmark 추출·네트워크 지연은 미측정이다. Recognition p95로 문장 종료 후1초 서비스 보장을 선언하지 않는다. 세 모델은 문장 종료 후 전체 입력을 인식하는 non-causal 모델이며 자연어 생성·자동 경계·스트리밍 확정 출력은 별도 과제다.", ""]
    return "\n".join(lines)


def render_handover(decision: dict, completed: str) -> str:
    model, seed = decision["model"], decision["seed"]
    return f'''# CV 인수인계 — ST-GCN 정식 결과 반영

갱신 시각: **{completed}**. BiLSTM·TCN·ST-GCN의 정식3seed 학습, validation, export/크기, 독립3process latency, protocol 동결, test, export 품질 대조가 완료됐다. 다음 개발의 기본 모델은 **{NAMES[model]} seed{seed}**다. 수치·선택 규칙·한계는 [bench_mark.md](bench_mark.md), 기계 판독 근거는 [최종 스냅샷](ai/config/benchmark-evidence-final.json)을 확인한다.

## 진행 내용과 이력

CV 역할에서는 AI Hub/MediaPipe canonical74 변환, common2d 전처리, signer 분할, 단어 분류, 의미 정정49-label baseline, 자연 문장 CTC, 문장 어휘 조사/50-gloss 데이터 준비, 세 모델의 학습·검증·벤치마크·export·노트북 데모를 구현했다. 신유원 개인의 작업별 담당 귀속은 노션 접근이 해결돼야 대조할 수 있다. 이전 조사에서 [지정 노션](https://app.notion.com/p/39b7bd56bab180f1bbd5f48a55e8cee7?source=copy_link)은 접근 불가였고, 이 문서는 저장소·실제 산출물 근거다.

정정49-label BiLSTM의 val/test macro-F1은0.977411/0.980650이지만 단어 분류 결과다. 318-gloss 조사는 어휘 coverage이며 현재50-gloss 문장 WER가 아니다. 초기529차원·15프레임 계획과 현재465차원 전체 문장 계약도 구분한다. 자세한 기존 인수인계는 [완료 전 문서](ai_cv_ignore/handover/ai_cv-before-stgcn-final.md), 설계는 [BiLSTM](ai_cv_ignore/BiLSTM!!!.md)·[TCN](ai_cv_ignore/TCN!!!.md)·[ST-GCN](ai_cv_ignore/ST-GCN!!!.md)에 보존했다.

ST-GCN v1은 train20 overfit gate 미달로 종료됐다. v2는 동일 표본·feature·reference·greedy에서 진단만 dropout/weight decay를 제거해 추가1epoch WER0으로 원래 gate를 통과했다. 정식3seed는 진단 가중치를 사용하지 않고 원래 dropout0.3/weight_decay1e-4 조건의 scratch 학습이다. v1 실패·복구 기록과 모델을 보존했고 v2 최종 보고서는 [보관 폴더](ai_cv_ignore/ai/reports/ST-GCN_training_benchmark_v2.md)에 있다.

## 입력·출력 계약

```text
OpenPose JSON 또는 MediaPipe 영상/카메라
→ canonical74 xy[T,74,2] + landmark_mask[T,74]
→ float32 features[T,465] (문장 전체 T 유지)
→ BiLSTM / TCN / ST-GCN + CTC
→ {{"sample_id":"...", "predicted_glosses":["여기","명동","지하철"]}}
```

왼손21+오른손21+얼굴20+몸12다. `canonical74-common2d-v1`/`common2d74-v1`, blank0/gloss1~50이며 `ai/config/sentence-new-friendly50-v1-labels.txt`의 순서를 유지한다. 어깨 중심/크기 정규화·짧은 결측 보간을 사용한다. Prefix time mask와 관절 관측 mask는 별개다. 모델 입력은 반전하지 않고 카메라 미리보기만 반전한다. `SentenceSession`은 start/append/finish로 사용하며 전체 문장이 끝난 뒤 순서·반복을 보존한 gloss 배열을 반환한다. 한국어 자유 문장 생성이나 자동 문장 경계·실시간 확정 출력은 포함하지 않는다.

## 데이터·가중치·재현

공통 F source-backed closed train/val/test=8,262/1,181/1,187문장, multi=7,637/1,091/1,099문장이다. Train은 REAL01~16 중06/08 제외, val06/08, test17/18이다. Seeds42/123/2026, 기본seed42 정책을 유지한다. Best는 multi val WER→전체 val WER→이른epoch로 정한다.

- 공통 manifest/NPZ/receipt: `ai/artifacts/sentence-benchmark-v1/data/`.
- 결과 루트: `sentence-benchmark-v1`, `sentence-tcn-benchmark-v1`, `sentence-stgcn-benchmark-v2` (모두 `ai/artifacts/` 아래).
- 기본 checkpoint: `ai/artifacts/{ROOTS[model]}/runs/{model}/seed-{seed}/best.pt`.
- 기본 TorchScript: `ai/artifacts/{ROOTS[model]}/exports/{model}/seed-{seed}/model-scripted.pt`.
- `runs`, `protocol`, `predictions`, `latency`, `exports`, `reports`를 함께 보존한다. 절대 경로·receipt·동결 hash를 깨지 않도록 모델/데이터는 이동하지 않았다.
- `.pt`·`.onnx`·원천 데이터·artifacts는 Git 제외 대상이다. GitHub clone만으로 모델/데이터가 복구되지 않는다. 서버 자료 또는 준비된 `aaa/sms-demo`를 별도로 전달한다.

## 개발에 필요한 코드와 실행

`ai/src/cv_pipeline/`에 canonical mapping·전처리·문장manifest/features·세 모델/CTC·runtime/session·train/evaluate/export·freeze/benchmark/report를 유지한다. `ai/scripts/run_sentence_*_campaign.py`는 단계별 완료 기록과 epoch 재개를 지원한다. 현재 학습/평가와 재현에 읽히는 graph/vocabulary/preservation 계약은 남겼다. 감사 기록만을 위해 만든 과거 스냅샷·보고서·테스트·백엔드 등은 `ai_cv_ignore/`에 있다.

```bash
# 서버 저장소: 개발 설치와 보관된 회귀 테스트
python -m pip install -e 'ai[dev]'
python -m pytest ai_cv_ignore/ai/tests -q
# 새 위치에 모델/runtime/sample을 묶어 복사
python sms-demo/prepare_demo.py --output /path/to/new-sms-demo
# 준비된 데모 폴더에서 설치 후 정식 모델 실행
python test_stgcn.py --sample
python test_tcn.py --camera 0
```

[데모 안내](sms-demo/README.md)에 가상환경·카메라 설치·Space 시작/종료·동영상/NPZ·장치 옵션이 있다. 서버의 headless OpenCV와 노트북 GUI OpenCV는 별도 환경을 사용한다. Source `sms-demo/`는 Git에 보존하고 형제 폴더 `aaa/sms-demo/`에는 정식 모델 포함 전달본을 둔다.

## 완료 확인과 후속 작업

완료 판정은 최상위 status만으로 하지 않았다. Seeds42/123/2026의 학습·val·size·9개 latency·freeze·test·export 동등성·summary 단계 완료, 동일checkpoint hash·panel·test1,187 reference·QA실패1개 정책을 확인했다. 완료 후 회귀 테스트와 독립 데모 예제를 확인한 기록은 `ai/artifacts/stgcn-handover-watch/`에 있다. 실제 노트북 카메라 일반화 시험을 새로 수행했다는 뜻은 아니다.

공통 test QA불량1개는 추론 없이 빈 예측으로 채점하므로 상태는 `completed_with_input_failure`다. 신규 signer/자연 문장·비수어/OOV·희소/critical gloss·MediaPipe와 OpenPose의 paired 비교·의료/응급 domain·문장 종료 후 E2E를 추가 검증한다. Test2명과 과거 평가 이력이 있어 독립 신규 사용자 일반화를 단정하지 않는다. Recognition 지연으로 서비스1초 목표 달성을 주장하지 않는다.

`ai_cv_ignore/`는 Git에 포함하는 보관 폴더다. 과거 문서·백엔드·초기 앱/컨테이너/계약·notebook·회귀 테스트·진단/모니터 도구를 보관했다. 과거 문서의 절대경로는 당시 기록이다. 라이브 학습/재개 코드와 데이터 위치는 유지했다. 10분점검 타이머는 최종커밋 push 성공 후 자동 종료하며, 실패 시 모델을 임의 재학습하거나 기준을 완화하지 않는다.
'''
