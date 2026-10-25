# 문장 수어 모델 벤치마크와 선택

기준일: **2026-10-25 (Asia/Seoul)**. **이번 인수인계의 기본 실행·개발 모델은 TCN-CTC, seed 42로 선택한다.** 완료된 두 모델의 WER가 비슷한 수준이고 TCN의 측정 CPU 지연과 배포 크기가 더 작기 때문이다. BiLSTM은 평균 token Macro F1과 seed 안정성이 더 좋으므로 대안으로 보존한다. **ST-GCN은 정식 학습·벤치마크 미완료이므로 세 모델 최종 승자 확정은 보류**한다. 이 선택은 이번 정리에서 실측값을 보고 한 운영상 판단이며, 과거에 사전 등록된 모델 승자 결정으로 소급하지 않는다.

**ST-GCN 재개 갱신:** 같은 train20의 정규화 분리 진단에서 원래 WER≤0.05 gate를 WER=0으로 통과해 v2 정식 campaign을 재개했다. 진단 가중치는 정식 초기값으로 사용하지 않고 기존 조건의 scratch 3seed를 실행한다. 최신 상태는 [v2 실행 보고서](ai/reports/ST-GCN_training_benchmark_v2.md)를 따른다. 아래 ST-GCN 실패 분석·근거 스냅샷은 이전 v1의 기록이며, 새 정식 test/벤치마크 수치가 생기기 전까지 기존 비교 표의 미측정 값은 유지한다.

## 근거와 상태

사용자가 제공한 [노션 페이지](https://app.notion.com/p/39b7bd56bab180f1bbd5f48a55e8cee7?source=copy_link)는 Notion 연결에서 `object_not_found (404)`, 웹에서 접근 불가였다. 따라서 노션의 최종 결정은 확인하지 못했다. 아래는 저장소의 설계 문서와 실제 산출물을 대조한 결과다.

- 설계: [TCN!!!.md](ai_cv_ignore/TCN!!!.md), [BiLSTM!!!.md](ai_cv_ignore/BiLSTM!!!.md), [ST-GCN!!!.md](ai_cv_ignore/ST-GCN!!!.md), [공통 벤치마크 설계](ai_cv_ignore/bench_marking!!!.md).
- 완료 기록: [BiLSTM 결과](ai_cv_ignore/BiLSTM_training_benchmark.md), [TCN 결과](ai_cv_ignore/TCN_training_benchmark.md). 설계상의 목표·예상치는 실측값으로 쓰지 않았다.
- ST-GCN의 [이전 진행 기록](ai_cv_ignore/ST-GCN_training_benchmark.md)은 ‘진행 중’으로 끝나지만 실제 `protocol/status.json`은 **2026-10-24 09:36 KST 실패**다. 상태 파일을 우선한다.
- 기계 판독 가능한 [근거 스냅샷](ai/config/benchmark-evidence-20261025.json)에 원본 summary/status/history 경로·SHA-256·seed별 집계와 상태를 보존했다. 전체 원본은 서버 `ai/artifacts/`에 있고 Git 제외 대상이다.

| 모델 | 확인한 상태 | 실제 구조 |
|---|---|---|
| BiLSTM | 2026-10-23 19:50:56 KST 완료, 입력 QA 실패 1개 포함 | bidirectional hidden256, 2층, dropout .3 + CTC |
| TCN | 2026-10-24 03:24:43 KST 완료, 입력 QA 실패 1개 포함 | non-causal residual dilated TCN, width256, 6 blocks, k3, dilation 1/2/4/8/16/32, RF253 + CTC |
| ST-GCN | 20문장 진단 gate 실패, 정식 3-seed run·test·latency 없음 | canonical74 graph, node64, 4 blocks, temporal k9/dilation 1/2/4/8, RF121, global128/fusion256 + CTC |

TCN 구현은 `TCN!!!.md`의 **6 blocks/k3**다. 공통 설계의 4/k9 제안으로 학습했다고 기록하지 않는다. ST-GCN의 활성 parameter 354,133개는 구조 확인 수치이며 학습 성능·실측 배포 크기·속도를 대신하지 않는다.

## 공통 평가 조건

새 문장 50 gloss + blank, 자연 문장 전체 `[T,465]`, 정면 F의 source-backed closed 입력을 사용했다. Train 8,262 / val 1,181 / test 1,187문장, 그중 두 gloss 이상은 7,637 / 1,091 / 1,099문장이다. Train은 REAL01~16 중 06/08 제외, val은 REAL06/08, test는 REAL17/18이다. 고정 seed는 42/123/2026이고 **기본 실행 seed 42는 test 전에 정했다.**

BiLSTM·TCN은 동일 manifest·NPZ·reference·50개 ID map·scratch 정책을 사용했다. AdamW lr3e-4, weight decay1e-4, batch16, 최대60epoch/patience10, gradient clipping1.0, augmentation/scheduler 없음이다. Best checkpoint 선택은 **multi-gloss val WER → 전체 val WER → 이른 epoch**, decoder는 greedy다. 모델별 frozen protocol과 공통 계약의 hash 자체가 모두 같다는 뜻은 아니며 입력·평가 계약의 일치를 검사한 비교다.

WER는 corpus `(S+D+I)/N`, exact match는 전체 gloss 배열의 완전 일치율이다. Token Macro F1은 Levenshtein 정렬 TP/FP/FN을 corpus에 합산한 뒤 reference support가 있는 gloss들의 F1 평균이다. 순서·반복과 삽입/삭제 오류를 보존한다. 아래 `±`는 **3개 seed의 평균 ± 표본 표준편차(ddof=1)**이고 값은 0~1 척도다. `1-WER`를 일반 Accuracy라고 부르지 않는다.

## Validation — multi-gloss

| 모델 | WER ↓ | Token Macro F1 ↑ | Sentence exact ↑ |
|---|---:|---:|---:|
| BiLSTM | 0.003768 ± 0.000923 | 0.997178 ± 0.001074 | 0.986862 ± 0.003219 |
| TCN | 0.004732 ± 0.001985 | 0.993593 ± 0.006042 | 0.984112 ± 0.005964 |
| ST-GCN | 미측정 | 미측정 | 미측정 |

BiLSTM은 평균 validation WER/F1과 변동성에서 우세하다. TCN을 품질의 모든 항목에서 더 좋은 모델로 해석하지 않는다.

## 최종 test 품질

| 모델 / scope | WER ↓ | Token Macro F1 ↑ | Sentence exact ↑ |
|---|---:|---:|---:|
| BiLSTM / multi (1,099문장) | 0.012951 ± 0.002423 | 0.991443 ± 0.002097 | 0.957537 ± 0.006950 |
| TCN / multi (1,099문장) | 0.012342 ± 0.002638 | 0.988789 ± 0.007732 | 0.960874 ± 0.009500 |
| BiLSTM / all (1,187문장) | 0.013510 ± 0.001766 | 0.990536 ± 0.002996 | 0.957877 ± 0.004378 |
| TCN / all (1,187문장) | 0.012575 ± 0.002604 | 0.988410 ± 0.007177 | 0.962089 ± 0.008916 |
| BiLSTM / single (88문장) | 0.037879 ± 0.036529 | 0.956288 ± 0.036441 | 0.962121 ± 0.036529 |
| TCN / single (88문장) | 0.022727 ± 0.011364 | 0.979854 ± 0.013117 | 0.977273 ± 0.011364 |
| ST-GCN / 모든 scope | 미측정 | 미측정 | 미측정 |

Multi WER 평균 차이는 TCN이 약 **0.000608(0.0608%p)** 낮다. 이 차이를 통계적 우월성으로 주장하지 않는다. paired bootstrap/독립 신규 signer 검증은 이 문서에서 추가 수행하지 않았다. TCN의 test multi F1은 BiLSTM보다 낮고 seed 변동은 크다.

### Seed별 test와 자원

지연은 CPU eager FP32, batch1, 동시 요청1, intra-op4/inter-op1, 같은 validation 실제 T 분포에서 측정했다. 각 숫자는 독립 3개 process의 recognition p50/p95 중앙값이다. 각 길이 구간 warmup20/측정100을 사용했다. Recognition은 RAM 특징 이후 입력 전송+forward+decode이며 model-only는 별도 forward로 측정한다. 노트북에서 이번에 실행한 예제 소요시간을 공식 표에 섞지 않았다.

| 모델 / seed | Best/실행 epoch | Multi test F1 | Multi test WER | Recognition p50 / p95 ms | Active params | 배포 MiB |
|---|---:|---:|---:|---:|---:|---:|
| BiLSTM / 42 | 20/30 | 0.992267 | 0.015645 | 8.205 / 10.744 | 3,084,757 | 11.841 |
| BiLSTM / 123 | 35/45 | 0.993003 | 0.012256 | 8.205 / 10.722 | 3,084,757 | 11.841 |
| BiLSTM / 2026 | 38/48 | 0.989059 | 0.010952 | 8.208 / 10.751 | 3,084,757 | 11.841 |
| TCN / 42 | 25/35 | 0.994811 | 0.010952 | 6.113 / 7.052 | 2,501,845 | 9.646 |
| TCN / 123 | 6/16 | 0.980070 | 0.015385 | 6.137 / 7.103 | 2,501,845 | 9.646 |
| TCN / 2026 | 33/43 | 0.991486 | 0.010691 | 6.158 / 7.090 | 2,501,845 | 9.646 |
| ST-GCN | 정식 run 없음 | 미측정 | 미측정 | 미측정 | 354,133 (구조만) | 미측정 |

MiB는 optimizer를 제외한 실제 TorchScript와 vocabulary/preprocessing/decoder 배포 파일의 bytes 합이다. 중복 audit용 inference weights는 제외한다. 학습 checkpoint의 크기나 프로세스 RAM을 배포 크기로 쓰지 않는다. Seed42 p95의 process 범위는 BiLSTM 10.302~10.902ms, TCN 7.019~7.188ms다. model-only p95는 각각 11.405/9.389ms이고 recognition과 별도 실행한 측정이다.

### Seed별 multi-gloss 오류 분해

| 모델 / seed | S | D | I | Reference tokens |
|---|---:|---:|---:|---:|
| bilstm / 42 | 29 | 10 | 21 | 3835 |
| bilstm / 123 | 18 | 10 | 19 | 3835 |
| bilstm / 2026 | 8 | 30 | 4 | 3835 |
| tcn / 42 | 7 | 15 | 20 | 3835 |
| tcn / 123 | 12 | 21 | 26 | 3835 |
| tcn / 2026 | 12 | 14 | 15 | 3835 |

## ST-GCN 진단 결과를 정식 결과와 구분

`runs/diagnostic-overfit20-v2/history.json`은 400epoch, 실제 train 20문장의 진단이다. 최저 WER는 **2/38 = 0.0526316**으로 요구 gate **≤0.05**를 통과하지 못했다. 마지막 train-subset exact match는 0.9지만 이는 validation/test 일반화 지표가 아니다. 이후 정식 seed42/123/2026 학습, export 동등성, 공통 latency, test 평가, 최종 summary가 없다. `.done.json`의 하위 명령 종료 표시는 campaign gate 통과를 의미하지 않으며 최상위 `status.json`은 `failed`다.

따라서 ST-GCN의 학습 진단 가중치로 데모를 실행할 수 있다는 사실과 ‘학습·벤치마크가 끝난 세 번째 모델’은 구분해야 한다. 진단 데이터·기록을 보존하고 새 campaign으로 문제를 해결한 뒤 동일 규약으로 비교해야 한다.

## 선택한 모델과 사용할 파일

현 단계는 **TCN seed42를 노트북 실행·후속 통합의 기본 모델로 선택**한다. Seed42 기준으로 BiLSTM보다 recognition p95가 약 **34%**, 배포 파일이 약 **19%** 작고 활성 parameter도 약 **19%** 적다. 완료된 모델의 평균 multi WER는 비슷한 범위에 있다. 반면 validation·평균 test Macro F1·seed 안정성이 중요한 용도에서는 BiLSTM을 함께 검토한다. 더 좋은 test seed만 사후 선택하지 않고 기존의 기본 seed42 정책을 유지한다.

```text
# 기본 TCN checkpoint (데모용)
ai/artifacts/sentence-tcn-benchmark-v1/runs/tcn/seed-42/best.pt
# 기본 TCN 배포 artifact
ai/artifacts/sentence-tcn-benchmark-v1/exports/tcn/seed-42/model-scripted.pt
# 대안 BiLSTM
ai/artifacts/sentence-benchmark-v1/runs/bilstm/seed-42/best.pt
# ST-GCN — 진단 시험에만 사용
ai/artifacts/sentence-stgcn-benchmark-v1/runs/diagnostic-overfit20-v2/best.pt
```

TCN seed42 checkpoint SHA-256: `3ab88074657215bc2eecc53a22fdeccb88154db96589be4b921d1da9dcaf0863`. TorchScript는 `[B,T,465]`와 lengths를 입력받아 logits/output lengths를 반환하므로 export 폴더의 vocabulary/decoder 계약으로 CTC decode한다. `SentenceSession`은 checkpoint를 읽어 배열을 반환한다. 노트북 실행은 [데모 안내](sms-demo/README.md)를 따른다.

## 결과의 한계와 후속 확정 조건

고정 test `NIA_SL_SEN0734_REAL17_F` 한 개는 19프레임/5.534초(3.433fps)로 QA를 실패했다. 해당 표본을 삭제·교체하거나 FPS gate를 낮추지 않고 **모델 추론 없이 빈 예측**으로 1,187개 점수에 포함했다. 모델 추론은 1,186개이며 입력 거부율은 약0.084%다. 두 완료 상태는 `completed_with_input_failure`다.

Test signer는 2명이고 이전 단어 실험에서 평가한 이력이 있다. 제한된 50-gloss·source-backed closed 범위이며 source가 없는 OOV를 포함한 full-domain 성능이 아니다. 318-gloss 어휘 커버리지, 49단어 Accuracy/F1, 현재 문장 WER를 하나의 성능 표로 합치지 않는다. 희소 gloss별 recall과 critical recall은 별도 검토해야 하며 모든 의료·응급 표현에 대한 성능을 보증하지 않는다.

Session E2E·영상 landmark 추출·클라이언트 네트워크 시간은 **미측정**이다. 위 지연으로 문장 종료 후 1초 서비스 목표 달성을 선언하지 않는다. 모델은 OpenPose 특징으로 학습했고 노트북 카메라는 MediaPipe를 사용하므로 domain 차이를 확인해야 한다.

세 모델 최종 결정을 확정하려면 ST-GCN 정식 3-seed campaign 완료, 동일 표본·입력 실패 정책·decoder·장치의 비교, 새로운 signer/실제 MediaPipe 입력과 E2E 평가가 필요하다. 제공된 노션의 접근도 복구해 팀의 기존 선택·담당 이력과 대조한다. 이 문서는 미측정 값을 만들거나 ST-GCN 진단 성공을 가정하지 않는다.
