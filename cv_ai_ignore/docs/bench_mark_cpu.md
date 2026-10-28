# 문장 수어 모델 최종 벤치마크와 개발 기본 모델

이 문서는 기존 CPU 비교 스냅샷이다. 2026-10-28의 동일 GPU 추가 측정과 웹 환경 적용 판단은 [bench_mark_final.md](../../bench_mark_final.md)를 확인한다.

갱신 시각: **2026-10-27T17:30:00+09:00**. 세 모델의 3-seed 학습·검증·export·속도/크기 측정·test·export 품질 대조를 모두 확인했다. **개발 기본 모델은 TCN seed 42**다. 세 모델 모두 원천 입력 QA 실패 1개를 포함한 `completed_with_input_failure` 상태다.

## 근거와 선택 규칙

실측값의 기계 판독 원본은 [최종 근거 스냅샷](../../ai/config/benchmark-evidence-final.json)에 있다. 각 원본 summary 경로와 SHA-256, seed별 지표·공통 계약 hash를 함께 보존했다. 모델 가중치·데이터·전체 예측과 raw latency는 `ai/artifacts/`에 있으며 Git 제외 대상이다.

설계와 과거 기록: [BiLSTM](../../ai_cv_ignore/BiLSTM!!!.md), [TCN](../../ai_cv_ignore/TCN!!!.md), [ST-GCN](../../ai_cv_ignore/ST-GCN!!!.md), [ST-GCN v2 최종 보고서](../../ai_cv_ignore/ai/reports/ST-GCN_training_benchmark_v2.md). v1 실패와 복구는 삭제하지 않고 별도 이력으로 남겼다.

사용자 지정 [노션 페이지](https://app.notion.com/p/39b7bd56bab180f1bbd5f48a55e8cee7?source=copy_link)는 이전 조사에서 접근 불가였으므로 노션의 별도 팀 결정이나 개인별 담당 귀속까지 확인한 문서는 아니다.

선택은 **validation multi-gloss WER 평균의 최솟값 + 0.01(절대 WER)** 이내인 후보에서 seed42 CPU recognition p95 → 배포 bytes → val WER 순으로 정한다. 이 규칙은 ST-GCN 최종 결과가 생기기 전에 [점검 설정](../../ai_cv_ignore/monitoring/watch-config.json)에 저장했다. 기존 두 모델 test를 이미 본 이력이 있어 세 모델 최초 실험 전체의 사전등록으로 소급하지 않는다. Test 점수로 모델·seed를 재튜닝하지 않았고 기본 seed42를 유지했다.

품질 근접 후보: BiLSTM, TCN. 위 선택은 후속 개발의 운영상 기본값이며 모든 품질 항목에서의 우월성이나 서비스 배포 인증을 뜻하지 않는다. Macro F1·seed 변동·희소 gloss recall도 함께 검토한다.

## 공통 조건

새 문장 50 gloss + blank, canonical74/common2d74의 전체 문장 `[T,465]`, 정면 F source-backed closed 입력이다. Train/val/test=8,262/1,181/1,187문장, multi-gloss=7,637/1,091/1,099문장. Train은 REAL01~16 중 REAL06/08 제외, val은 REAL06/08, test는 REAL17/18이다.

Seeds42/123/2026을 scratch로 학습했다. AdamW lr3e-4/weight decay1e-4, batch16, 최대60epoch/patience10, clipping1.0, augmentation/scheduler 없음. Best는 multi val WER → 전체 val WER → 이른 epoch로 정했고 greedy CTC decoder를 사용했다. ST-GCN의 복구 진단 가중치는 정식 초기값으로 사용하지 않았다.

BiLSTM은 hidden256/2층 양방향, TCN은 width256/6블록/k3/dilations1,2,4,8,16,32/RF253, ST-GCN은 canonical74 graph/node64/4블록/k9/dilations1,2,4,8/RF121/global128/fusion256이다. TCN의 실제 6/k3 구조와 과거 공통 제안의 4/k9를 구분한다.

WER=(S+D+I)/reference tokens. Macro F1은 Levenshtein 정렬 TP/FP/FN을 corpus에 합산한 뒤 reference support가 있는 gloss들의 F1 평균이다. Exact는 전체 gloss 배열의 완전 일치율이다. 아래는 seed3개의 평균±표본 표준편차(ddof=1), 0~1 척도다. `1-WER`를 일반 Accuracy라고 부르지 않는다.

## Validation

| 모델 / scope | WER ↓ | 정렬 token Macro F1 ↑ | Sentence exact ↑ |
|---|---:|---:|---:|
| BiLSTM / closed_multi | 0.003768 ± 0.000923 | 0.997178 ± 0.001074 | 0.986862 ± 0.003219 |
| TCN / closed_multi | 0.004732 ± 0.001985 | 0.993593 ± 0.006042 | 0.984112 ± 0.005964 |
| ST-GCN / closed_multi | 0.092271 ± 0.001366 | 0.877307 ± 0.005069 | 0.690498 ± 0.002946 |
| BiLSTM / closed_all | 0.004109 ± 0.000926 | 0.996981 ± 0.001017 | 0.986452 ± 0.003053 |
| TCN / closed_all | 0.004879 ± 0.001798 | 0.993504 ± 0.005715 | 0.984476 ± 0.005104 |
| ST-GCN / closed_all | 0.097757 ± 0.001651 | 0.870548 ± 0.005185 | 0.688964 ± 0.001763 |
| BiLSTM / closed_single | 0.018519 ± 0.006415 | 0.984990 ± 0.005358 | 0.981481 ± 0.006415 |
| TCN / closed_single | 0.011111 ± 0.011111 | 0.990552 ± 0.009094 | 0.988889 ± 0.011111 |
| ST-GCN / closed_single | 0.329630 ± 0.016973 | 0.854515 ± 0.008732 | 0.670370 ± 0.016973 |

## 최종 test

| 모델 / scope | WER ↓ | 정렬 token Macro F1 ↑ | Sentence exact ↑ |
|---|---:|---:|---:|
| BiLSTM / closed_multi | 0.012951 ± 0.002423 | 0.991443 ± 0.002097 | 0.957537 ± 0.006950 |
| TCN / closed_multi | 0.012342 ± 0.002638 | 0.988789 ± 0.007732 | 0.960874 ± 0.009500 |
| ST-GCN / closed_multi | 0.112647 ± 0.009149 | 0.852794 ± 0.007208 | 0.636033 ± 0.020987 |
| BiLSTM / closed_all | 0.013510 ± 0.001766 | 0.990536 ± 0.002996 | 0.957877 ± 0.004378 |
| TCN / closed_all | 0.012575 ± 0.002604 | 0.988410 ± 0.007177 | 0.962089 ± 0.008916 |
| ST-GCN / closed_all | 0.116068 ± 0.008433 | 0.851685 ± 0.007988 | 0.643359 ± 0.017878 |
| BiLSTM / closed_single | 0.037879 ± 0.036529 | 0.956288 ± 0.036441 | 0.962121 ± 0.036529 |
| TCN / closed_single | 0.022727 ± 0.011364 | 0.979854 ± 0.013117 | 0.977273 ± 0.011364 |
| ST-GCN / closed_single | 0.265152 ± 0.032804 | 0.825329 ± 0.041751 | 0.734848 ± 0.032804 |

## Seed별 품질·속도·크기

CPU eager FP32, batch1, 동시 요청1, intra-op4/inter-op1, 동일 validation 실제 T 분포다. 독립3 process, 길이별 warmup20/측정100을 사용했다. p50/p95는 process별 통계의 중앙값이다. Recognition은 RAM 특징 이후 전송+forward+decode이며 model-only는 별도 forward로 측정했다.

| 모델 / seed | Best/실행 epoch | Test multi WER | Test multi F1 | Recognition p50 / p95 ms | Active params | 배포 MiB |
|---|---:|---:|---:|---:|---:|---:|
| BiLSTM / 42 | 20/30 | 0.015645 | 0.992267 | 8.205 / 10.744 | 3,084,757 | 11.841 |
| BiLSTM / 123 | 35/45 | 0.012256 | 0.993003 | 8.205 / 10.722 | 3,084,757 | 11.841 |
| BiLSTM / 2026 | 38/48 | 0.010952 | 0.989059 | 8.208 / 10.751 | 3,084,757 | 11.841 |
| TCN / 42 | 25/35 | 0.010952 | 0.994811 | 6.113 / 7.052 | 2,501,845 | 9.646 |
| TCN / 123 | 6/16 | 0.015385 | 0.980070 | 6.137 / 7.103 | 2,501,845 | 9.646 |
| TCN / 2026 | 33/43 | 0.010691 | 0.991486 | 6.158 / 7.090 | 2,501,845 | 9.646 |
| ST-GCN / 42 | 54/60 | 0.115254 | 0.852933 | 39.493 / 61.708 | 354,133 | 1.475 |
| ST-GCN / 123 | 56/60 | 0.120209 | 0.845517 | 40.467 / 61.821 | 354,133 | 1.475 |
| ST-GCN / 2026 | 51/60 | 0.102477 | 0.859931 | 40.368 / 62.204 | 354,133 | 1.475 |

배포 MiB는 실제 TorchScript와 vocabulary/preprocessing/decoder의 bytes 합이며 중복 audit용 inference weights·optimizer·프로세스 RAM을 제외한다. p95 process 범위와 model-only 수치는 최종 근거 JSON에 보존했다.

| 모델 / seed | S | D | I | Multi reference tokens |
|---|---:|---:|---:|---:|
| BiLSTM / 42 | 29 | 10 | 21 | 3835 |
| BiLSTM / 123 | 18 | 10 | 19 | 3835 |
| BiLSTM / 2026 | 8 | 30 | 4 | 3835 |
| TCN / 42 | 7 | 15 | 20 | 3835 |
| TCN / 123 | 12 | 21 | 26 | 3835 |
| TCN / 2026 | 12 | 14 | 15 | 3835 |
| ST-GCN / 42 | 290 | 127 | 25 | 3835 |
| ST-GCN / 123 | 348 | 82 | 31 | 3835 |
| ST-GCN / 2026 | 310 | 64 | 19 | 3835 |

## 선택한 파일과 해석 한계

기본 checkpoint: `ai/artifacts/sentence-tcn-benchmark-v1/runs/tcn/seed-42/best.pt`.
기본 배포 파일: `ai/artifacts/sentence-tcn-benchmark-v1/exports/tcn/seed-42/model-scripted.pt`.
Checkpoint SHA-256: `3ab88074657215bc2eecc53a22fdeccb88154db96589be4b921d1da9dcaf0863`. 실행법은 [노트북 데모 안내](../../sms-demo/README.md)를 따른다. 세 모델 정식 seed42를 시험할 수 있으며 test 점수를 보고 특정 seed만 골라 대표값으로 쓰지 않는다.

ST-GCN v1의 train20 진단은 400epoch 최저 WER=2/38=0.0526316으로 gate≤0.05를 실패했다. v2는 같은 표본·feature·reference·greedy에서 진단만 dropout/weight decay를 제거해 추가1epoch WER0을 확인했다. 정식3seed는 원래 정규화 조건에서 모두 scratch다. 진단 성공을 test 성능으로 바꿔 적지 않았다.

공통 test `NIA_SL_SEN0734_REAL17_F`의 19프레임/5.534초(3.433fps) 원천 QA 실패1개는 삭제·다른 각도로 교체·gate 완화 없이 빈 예측으로 전체1,187개 점수에 포함했다. 실제 추론은1,186개, 거부율 약0.084%다.

Test signer는2명이고 이전 단어 평가 이력이 있다. 새로운 signer, 원천 없는 OOV/full-domain, 실제 MediaPipe, 의료·응급 문장, 희소/critical gloss recall, 통계적 paired 비교는 추가 검증이 필요하다. 49단어 분류 F1이나 318어휘 coverage를 문장 WER와 혼합하지 않는다.

Session E2E·영상 landmark 추출·네트워크 지연은 미측정이다. Recognition p95로 문장 종료 후1초 서비스 보장을 선언하지 않는다. 세 모델은 문장 종료 후 전체 입력을 인식하는 non-causal 모델이며 자연어 생성·자동 경계·스트리밍 확정 출력은 별도 과제다.
