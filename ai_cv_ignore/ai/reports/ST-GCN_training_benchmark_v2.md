# ST-GCN 문장 gloss 인식 학습·검증·테스트 및 벤치마크 결과

- 완료 시각: **2026-10-27 17:29:59 KST**, 상태: `completed_with_input_failure`.
- 재개 전 보존 커밋: `8893eee`. 기존 실패 campaign과 모델 56개 파일 hash를 보존했다. 이전 기록의 checkpoint 복사본도 유지했다.
- 완료 후 기존 모델 **56개**의 SHA-256이 모두 동일함을 재확인했다.
- 모델: FP32 non-causal ST-GCN-CTC, canonical74 관절 유지, node width64, 4 ST blocks, kernel9, dilation1/2/4/8, RF121, global128/fusion256, LayerNorm, dropout0.3.
- `ST-GCN!!!.md`의 4블록/k9/RF121 구조와 고정 관절 graph를 사용했다. 데이터·학습 예산·checkpoint 선택·평가 계약은 기존 공통 benchmark와 같다.
- 입력: 자연 문장 전체 `[T,465]`, 출력: 한국어 표기 gloss 배열. 한국어 자유 문장 생성이나 causal streaming 결과가 아니다.
- 동일 정면 F source-backed closed 표본: {'train': 8262, 'val': 1181, 'test': 1187}; multi-gloss: {'train': 7637, 'val': 1091, 'test': 1099}.
- Train REAL01~16 중 06/08 제외, val REAL06/08, test REAL17/18. Scratch seeds 42/123/2026, split 고정.
- 기존 BiLSTM과 manifest·feature bytes·reference·50개 ID map·optimizer budget·decoder·선택 정책 일치를 검사했다.

## Validation 및 최종 test 품질

Levenshtein 정렬의 TP/FP/FN을 corpus로 합산하고 reference support가 있는 gloss들의 F1을 평균했다. seed별 지표의 평균±표본 표준편차(ddof=1)다.

| Split / Scope | Aligned token Macro F1 | Corpus gloss WER | Sentence exact match |
|---|---:|---:|---:|
| validation / closed_multi | 0.877307 ± 0.005069 | 0.092271 ± 0.001366 | 0.690498 ± 0.002946 |
| validation / closed_all | 0.870548 ± 0.005185 | 0.097757 ± 0.001651 | 0.688964 ± 0.001763 |
| validation / closed_single | 0.854515 ± 0.008732 | 0.329630 ± 0.016973 | 0.670370 ± 0.016973 |
| test / closed_multi | 0.852794 ± 0.007208 | 0.112647 ± 0.009149 | 0.636033 ± 0.020987 |
| test / closed_all | 0.851685 ± 0.007988 | 0.116068 ± 0.008433 | 0.643359 ± 0.017878 |
| test / closed_single | 0.825329 ± 0.041751 | 0.265152 ± 0.032804 | 0.734848 ± 0.032804 |

## Seed별 품질·속도·크기

CPU eager FP32, batch=1, 동시 요청 1, intra-op 4/inter-op 1. 같은 validation 실제 T 분포의 recognition p95를 독립 3 process에서 측정했다.

| Seed | Best/실행 epoch | Test multi F1 | Test multi WER | Recognition p50 / p95 ms | p95 process 범위 ms | Active params | 배포 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | 54/60 | 0.852933 | 0.115254 | 39.493 / 61.708 | 61.630–61.751 | 354,133 | 1.475 |
| 123 | 56/60 | 0.845517 | 0.120209 | 40.467 / 61.821 | 61.730–62.113 | 354,133 | 1.475 |
| 2026 | 51/60 | 0.859931 | 0.102477 | 40.368 / 62.204 | 61.683–62.248 | 354,133 | 1.475 |

## 측정 및 해석 범위

- AdamW lr 3e-4/weight decay 1e-4, batch 16, 최대 60 epoch/patience 10, clipping 1.0. augmentation·scheduler·사전학습 없음.
- 같은 train20의 진단 가중치에서 dropout/weight decay만 제거해 원래 greedy WER≤0.05 gate를 검증했다. 이 가중치는 정식 학습에 사용하지 않았다. 세 seed는 원래 dropout0.3/weight_decay1e-4로 처음부터 학습했다.
- 이전 400epoch 진단 실패·맞다 누락 2개와 재개/정규화 분리 기록은 v1 및 v2의 recovery-contract.json·gate.json에 보존했다. Best 선택은 multi-gloss val WER → 전체 val WER → 이른 epoch다.
- 모델별 validation에서 선택한 checkpoint·greedy decoder·seed 42 기본 배포 정책·측정 panel·기존 입력 실패 채점 규칙을 test 전에 동결했다.
- 각 길이 구간 warmup 20회/측정 100회, 독립 3 process. Model-only와 recognition은 별도 forward이며 raw trials·cold-start·RAM/VRAM을 보존했다.
- Recognition은 RAM feature 준비 이후 전송+forward+decode다. Session E2E·영상 landmark 추출·클라이언트 네트워크는 미측정(null)이며 1초 서비스 응답 보장으로 해석하지 않는다.
- 실제 TorchScript FP32를 export하고 여러 B/T에서 logits를 검증했으며, 유효 val/test 전체에서 eager와 gloss 배열이 같은지 확인했다.
- Parameter는 registered/trainable/active를 구분한다. 배포 MiB는 실제 export·어휘·전처리/decoder 파일의 bytes 합이며 training checkpoint와 RAM은 별도다.
- 동일 test 1,187개 중 `NIA_SL_SEN0734_REAL17_F`는 기존 FPS QA를 실패한 19-frame 불완전 원천이다. 해당 입력은 모델 추론 없이 빈 예측으로 전체 점수에 포함한다. 다른 각도 교체·삭제·QA 완화는 하지 않았다.
- 상태는 원천 입력 실패 1개를 포함한 완료다. 입력 정상만의 보조 점수·OOV/source 제외 coverage는 원본 metrics에 남는다. source가 없는 OOV 문장을 포함한 full-domain 성능은 측정하지 않았다.
- Test signer 2명, 제한된 조합·희소 gloss support, 과거 test 평가 이력이 있다. 새로운 signer·자연 문장 조합·MediaPipe·의료 도메인 일반화는 추가 독립 검증이 필요하다.
- 기존 BiLSTM·TCN 결과는 각각의 보고서에 보존했다. 입력·checkpoint·측정 환경을 확인한 비교와 실제 서비스 일반화는 구분한다.

## 산출물과 재개

- 실험 루트: `/home/modeep/aaa/sms_server/ai/artifacts/sentence-stgcn-benchmark-v2`
- 공통 데이터·feature(변경 없음): `/home/modeep/aaa/sms_server/ai/artifacts/sentence-benchmark-v1/data/`
- `runs/stgcn/seed-*`: best/last checkpoint, config·history·data audit·optimizer/RNG.
- `predictions/stgcn/seed-*/{val,test}`: 표본별 reference/prediction·S/D/I·scope F1·per-gloss·confusion.
- `latency/seed-*/process-*`: batch=1 raw trials와 process별 p50/p95·메모리·cold-start.
- `exports/stgcn/seed-*`: 실제 TorchScript·weights·어휘·runtime·size/hash 증거.
- `reports/summary.json`: 전체 seed 및 scope 평균/표준편차의 기계 판독 원본.
- 실행기: `ai/scripts/run_sentence_stgcn_campaign.py`. 완료 단계를 유지하고 미완료 학습은 last.pt의 epoch 경계에서 재개한다.
- 사전 선택 기본 배포 seed: **42**. test 결과로 seed를 재선택하지 않았다.

기본 checkpoint:

`/home/modeep/aaa/sms_server/ai/artifacts/sentence-stgcn-benchmark-v2/runs/stgcn/seed-42/best.pt`

기본 배포 artifact:

`/home/modeep/aaa/sms_server/ai/artifacts/sentence-stgcn-benchmark-v2/exports/stgcn/seed-42/model-scripted.pt`

## 학습 장치 기록

seed42 CPU, seed123 TITAN Xp 0, seed2026 TITAN Xp 1에서 FP32로 순차 학습했다. CPU/GPU 수치 연산 차이가 있을 수 있으며 세 seed의 학습 시간은 동일 장치 속도 비교로 해석하지 않는다. 품질 평가·모델 크기·latency는 모두 기존 CPU 환경에서 측정했다. 전환/호환성 증거는 protocol/training-hardware-transition.json 및 gpu-compatibility.json에 보존했다.
