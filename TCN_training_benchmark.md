# TCN 문장 gloss 인식 학습·검증·테스트 및 벤치마크 결과

- 완료 시각: **2026-10-24 03:24:43 KST**, 상태: `completed_with_input_failure`.
- 기존 코드 보존 커밋: `e7d0cdb`. 기존 모델 33개의 hash와 BiLSTM best 3개 복사본을 보존했다.
- 완료 후 기존 모델 **33개**의 SHA-256이 모두 동일함을 재확인했다.
- 모델: FP32 non-causal residual dilated TCN-CTC, width 256, 6 blocks, kernel 3, dilation 1/2/4/8/16/32, RF253, LayerNorm, dropout 0.3.
- `TCN!!!.md`의 실제 6/k3 구조를 선택했다. 공통 benchmark 문서의 4/k9 제안과 구분하며, 데이터·학습 예산·checkpoint 선택·평가 계약은 공통 규칙을 적용했다.
- 입력: 자연 문장 전체 `[T,465]`, 출력: 한국어 표기 gloss 배열. 한국어 자유 문장 생성이나 causal streaming 결과가 아니다.
- 동일 정면 F source-backed closed 표본: {'train': 8262, 'val': 1181, 'test': 1187}; multi-gloss: {'train': 7637, 'val': 1091, 'test': 1099}.
- Train REAL01~16 중 06/08 제외, val REAL06/08, test REAL17/18. Scratch seeds 42/123/2026, split 고정.
- 기존 BiLSTM과 manifest·feature bytes·reference·50개 ID map·optimizer budget·decoder·선택 정책 일치를 검사했다.

## Validation 및 최종 test 품질

Levenshtein 정렬의 TP/FP/FN을 corpus로 합산하고 reference support가 있는 gloss들의 F1을 평균했다. seed별 지표의 평균±표본 표준편차(ddof=1)다.

| Split / Scope | Aligned token Macro F1 | Corpus gloss WER | Sentence exact match |
|---|---:|---:|---:|
| validation / closed_multi | 0.993593 ± 0.006042 | 0.004732 ± 0.001985 | 0.984112 ± 0.005964 |
| validation / closed_all | 0.993504 ± 0.005715 | 0.004879 ± 0.001798 | 0.984476 ± 0.005104 |
| validation / closed_single | 0.990552 ± 0.009094 | 0.011111 ± 0.011111 | 0.988889 ± 0.011111 |
| test / closed_multi | 0.988789 ± 0.007732 | 0.012342 ± 0.002638 | 0.960874 ± 0.009500 |
| test / closed_all | 0.988410 ± 0.007177 | 0.012575 ± 0.002604 | 0.962089 ± 0.008916 |
| test / closed_single | 0.979854 ± 0.013117 | 0.022727 ± 0.011364 | 0.977273 ± 0.011364 |

## Seed별 품질·속도·크기

CPU eager FP32, batch=1, 동시 요청 1, intra-op 4/inter-op 1. 같은 validation 실제 T 분포의 recognition p95를 독립 3 process에서 측정했다.

| Seed | Best/실행 epoch | Test multi F1 | Test multi WER | Recognition p50 / p95 ms | p95 process 범위 ms | Active params | 배포 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | 25/35 | 0.994811 | 0.010952 | 6.113 / 7.052 | 7.019–7.188 | 2,501,845 | 9.646 |
| 123 | 6/16 | 0.980070 | 0.015385 | 6.137 / 7.103 | 6.998–7.154 | 2,501,845 | 9.646 |
| 2026 | 33/43 | 0.991486 | 0.010691 | 6.158 / 7.090 | 7.077–7.162 | 2,501,845 | 9.646 |

## 측정 및 해석 범위

- AdamW lr 3e-4/weight decay 1e-4, batch 16, 최대 60 epoch/patience 10, clipping 1.0. augmentation·scheduler·사전학습 없음.
- 실제 train 20문장 진단 overfit gate를 통과한 뒤 3-seed 학습했다. Best는 multi-gloss val WER → 전체 val WER → 이른 epoch로 골랐다.
- 모델별 validation에서 선택한 checkpoint·greedy decoder·seed 42 기본 배포 정책·측정 panel·기존 입력 실패 채점 규칙을 test 전에 동결했다.
- 각 길이 구간 warmup 20회/측정 100회, 독립 3 process. Model-only와 recognition은 별도 forward이며 raw trials·cold-start·RAM/VRAM을 보존했다.
- Recognition은 RAM feature 준비 이후 전송+forward+decode다. Session E2E·영상 landmark 추출·클라이언트 네트워크는 미측정(null)이며 1초 서비스 응답 보장으로 해석하지 않는다.
- 실제 TorchScript FP32를 export하고 여러 B/T에서 logits를 검증했으며, 유효 val/test 전체에서 eager와 gloss 배열이 같은지 확인했다.
- Parameter는 registered/trainable/active를 구분한다. 배포 MiB는 실제 export·어휘·전처리/decoder 파일의 bytes 합이며 training checkpoint와 RAM은 별도다.
- 동일 test 1,187개 중 `NIA_SL_SEN0734_REAL17_F`는 기존 FPS QA를 실패한 19-frame 불완전 원천이다. 해당 입력은 모델 추론 없이 빈 예측으로 전체 점수에 포함한다. 다른 각도 교체·삭제·QA 완화는 하지 않았다.
- 상태는 원천 입력 실패 1개를 포함한 완료다. 입력 정상만의 보조 점수·OOV/source 제외 coverage는 원본 metrics에 남는다. source가 없는 OOV 문장을 포함한 full-domain 성능은 측정하지 않았다.
- Test signer 2명, 제한된 조합·희소 gloss support, 과거 test 평가 이력이 있다. 새로운 signer·자연 문장 조합·MediaPipe·의료 도메인 일반화는 추가 독립 검증이 필요하다.
- 기존 BiLSTM의 결과는 별도 보고서에 보존했다. 이 실험은 TCN 3-seed 결과이며 ST-GCN까지 포함한 최종 모델 순위를 확정하지 않는다.

## 산출물과 재개

- 실험 루트: `/home/modeep/aaa/sms_server/ai/artifacts/sentence-tcn-benchmark-v1`
- 공통 데이터·feature(변경 없음): `/home/modeep/aaa/sms_server/ai/artifacts/sentence-benchmark-v1/data/`
- `runs/tcn/seed-*`: best/last checkpoint, config·history·data audit·optimizer/RNG.
- `predictions/tcn/seed-*/{val,test}`: 표본별 reference/prediction·S/D/I·scope F1·per-gloss·confusion.
- `latency/seed-*/process-*`: batch=1 raw trials와 process별 p50/p95·메모리·cold-start.
- `exports/tcn/seed-*`: 실제 TorchScript·weights·어휘·runtime·size/hash 증거.
- `reports/summary.json`: 전체 seed 및 scope 평균/표준편차의 기계 판독 원본.
- 실행기: `ai/scripts/run_sentence_tcn_campaign.py`. 완료 단계를 유지하고 미완료 학습은 last.pt의 epoch 경계에서 재개한다.
- 사전 선택 기본 배포 seed: **42**. test 결과로 seed를 재선택하지 않았다.

기본 checkpoint:

`/home/modeep/aaa/sms_server/ai/artifacts/sentence-tcn-benchmark-v1/runs/tcn/seed-42/best.pt`

기본 배포 artifact:

`/home/modeep/aaa/sms_server/ai/artifacts/sentence-tcn-benchmark-v1/exports/tcn/seed-42/model-scripted.pt`
