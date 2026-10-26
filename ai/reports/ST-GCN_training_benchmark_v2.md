# ST-GCN 문장 학습·테스트·벤치마크 v2 실행 기록

- 확인 시각: **2026-10-26 08:48:07 KST**
- 현재 상태: **`running`**, 단계: **`train-42`**
- 최종 완료 보고서가 아니다. 아래 상태와 단계는 실행기가 갱신하며 완료 후 실측 표로 대체한다.
- 보존 커밋: `8893eee`. 구조 정리 후 기존 모델 56개와 v1 실패 기록을 보존했다.
- 2026-10-25 인수인계의 폴더 이동을 반영했다. 원래 문서·테스트·보존 기록은 ai_cv_ignore에 있고 모델/데이터는 ai/artifacts에 유지한다.

- 원래 train20 진단 gate: **WER 0.000000**, recovery 1epoch, source 400epoch.
- 같은 표본·feature·reference·greedy·WER≤0.05 기준을 유지하고 진단에서만 dropout/weight decay를 제거했다. 진단 가중치는 정식 모델의 초기값으로 사용하지 않는다.

## 정식 학습과 평가

같은 F train/val/test=8,262/1,181/1,187, 50 gloss+blank, scratch seeds42/123/2026. ST-GCN node64·4blocks·k9/dilations1,2,4,8·RF121·global128/fusion256·dropout0.3.
AdamW lr3e-4/weight_decay1e-4, batch16, 최대60epoch/patience10. Multi val WER→전체 val WER→이른 epoch 선택. 기존 BiLSTM·TCN과 공통 데이터·학습/채점 계약을 유지한다.

| Seed | 저장된 epoch | Best multi val WER |
|---|---:|---:|
| 42 | 22 | 0.10883280757097792 |
| 123 | 0 | 미측정 |
| 2026 | 0 | 미측정 |

1. 진단 gate → 세 seed scratch 학습·val·실제 TorchScript/모델 크기 측정.
2. 학습 종료 후 독립 3process의 동일 batch1 latency panel에서 warmup20/측정100·p50/p95.
3. checkpoint/decoder/seed/측정 정책 동결 → 동일 test 모집단의 Macro F1/WER·recall·confusion.
4. 동일 export의 val/test gloss 배열 일치 검사와 최종 평균±표준편차 보고서.

기존 test 원천 불량1개는 삭제·교체하지 않고 공통 빈 출력 정책으로 포함한다. Session E2E·MediaPipe·의료 도메인 성능을 측정한 결과가 아니다.

## 상태와 재개

- 실험: `/home/modeep/aaa/sms_server/ai/artifacts/sentence-stgcn-benchmark-v2`
- 상태: `/home/modeep/aaa/sms_server/ai/artifacts/sentence-stgcn-benchmark-v2/protocol/status.json`
- 로그: `/home/modeep/aaa/sms_server/ai/artifacts/sentence-stgcn-benchmark-v2/reports`
- 실행기: `/home/modeep/aaa/sms_server/ai/scripts/run_sentence_stgcn_campaign.py`
- Epoch별 최신 기록은 runs/stgcn/seed-*/history.json, epoch 내 진행은 reports/train-*.log에서 확인한다.
- v1 결과·2026-10-25 기존 benchmark-evidence 스냅샷은 당시 기록으로 남기고 덮어쓰지 않는다.

## GPU 전환

seed42는 CPU에서 완료하고 best/last·optimizer/RNG를 보존한다. seed123은 TITAN Xp 0, seed2026은 TITAN Xp 1에서 순차 FP32 scratch 학습한다. 각 GPU의 실제 forward/CTC backward/optimizer 및 저장·재개 검증 통과가 필수다. GPU 진단 가중치는 정식 학습에 쓰지 않는다. 평가·export·latency는 기존 CPU 환경으로 유지한다.

RAM feature cache만 128개로 제한한다. 데이터·batch16·학습 예산·선택 정책은 같다. GPU 전환은 training-hardware-transition.json에 별도 기록하며 원래 공통 계약을 수정하지 않는다.
