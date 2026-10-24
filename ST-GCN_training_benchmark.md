# ST-GCN 문장 gloss 학습·검증·테스트 및 벤치마크 실행 기록

- 시작일: **2026-10-24 (Asia/Seoul)**.
- 상태: **독립 실행 작업 시작. 실제 20문장 overfit 검증 진행 중이며 정식 3-seed 학습·validation·test·벤치마크의 완료 보고서가 아니다.** 실제 최신 상태는 아래 `protocol/status.json`과 단계별 log에서 확인한다.
- 독립 작업: `sms-stgcn-campaign-20261024.service`. 2026-10-24 08:57 KST 시작을 확인했다. 대화 연결과 별개로 실행한다.
- 구현 커밋: `13a4dfd`.
- 진단 재시도·실패 상태 보완 커밋: `96c906d`. 마지막 작업 확인에서 독립 서비스는 active/running이며, **정식 3-seed 학습 전 overfit 진단이 진행 중**이었다. 현재 단계·epoch는 `protocol/status.json`과 `runs/diagnostic-overfit20-v2/history.json`이 원본이다.
- 보존 커밋: `5638819`. 기존 모델 **46개**의 SHA-256과 BiLSTM·TCN의 best checkpoint **6개** 복사본을 보존했다. 기존 코드·모델·데이터·결과는 삭제하거나 덮어쓰지 않는다.
- 구현: `ST-GCN!!!.md`의 canonical74 전체 관절·시간축을 유지하는 spatial graph/temporal convolution 교대 4블록, node64, temporal k9/dilation1,2,4,8, RF121, global128/fusion256, dropout0.3, channel LayerNorm.
- 모델: scratch ST-GCN-CTC, FP32, 50 gloss + blank. 활성 parameter **354,133개**를 모델 생성으로 확인했다. 학습된 모델의 배포 파일 크기·실측 지연·Macro F1은 아직 보고하지 않는다.
- 전체 AI 코드 테스트 **111개 통과**. 기존 BiLSTM/TCN 회귀, ST-GCN graph 의미·결측·padding·CTC·epoch 재개 동등성·가변 길이 TorchScript·실제 크기 측정기·입력 불량 보존 채점을 포함한다.
- 출력: 문장 전체 `[T,465]` → 순서와 반복을 유지한 한국어 표기 `predicted_glosses` 배열. 한국어 자유 문장 생성과 구분한다.

## 고정 데이터와 평가 규칙

기존 BiLSTM·TCN과 동일한 공통 manifest·NPZ bytes·50개 ID map을 사용한다. 정면 F source-backed closed 표본은 train **8,262**, val **1,181**, test **1,187**개이고, 두 gloss 이상은 각각 **7,637 / 1,091 / 1,099**개다. Train은 REAL01~16 중 REAL06/08 제외, val은 REAL06/08, test는 REAL17/18이다. 원천 데이터가 모두 다운로드됐다는 사실과 원천 품질 통과는 구분한다.

기존에 확인된 test `NIA_SL_SEN0734_REAL17_F`의 19-frame/FPS QA 실패 1개는 삭제·교체하지 않는다. 모델을 실행하지 않은 빈 예측으로 동일 reference 모집단에 포함하는 공통 정책을 적용한다. source가 없는 OOV까지 포함한 전체 도메인 성능은 주장하지 않는다.

## 실행 순서

1. 실제 train 20문장 overfit WER≤0.05 gate.
2. Seeds **42/123/2026**, AdamW lr3e-4/weight decay1e-4, batch16, 최대60epoch/patience10, clipping1.0. augmentation·scheduler·사전학습 없음.
3. multi-gloss val WER → 전체 val WER → 이른 epoch로 best 선택. val의 정렬 token Macro F1·WER·recall·confusion 산출.
4. 실제 FP32 TorchScript를 export하고 가변 B/T의 logits·decode 일치 및 활성 parameter·파일 bytes/hash 측정.
5. 학습과 겹치지 않는 독립 **3 process**, CPU4/intra-op·1/inter-op, batch1, 길이별 warmup20/측정100. Model-only·recognition p50/p95·raw trials·메모리 기록.
6. checkpoint·greedy decoder·seed42 기본 배포 정책·latency panel·입력 실패 정책을 고정한 뒤 test 평가.
7. 같은 export를 실제 유효 val/test에 재적용해 gloss 배열을 대조하고 최종 평균±표본 표준편차 보고서를 생성.

기본 CPU 환경의 예비 forward/backward는 batch16/T200 기준 약4.6초였다. 정식 3-seed 학습에는 긴 시간이 필요하며 최종 완료 시각을 보장하지 않는다. Epoch별 실제 시간·loss·val 지표와 best/last checkpoint를 저장하고 재개할 수 있다. Session E2E·MediaPipe·네트워크는 이번 recognition 지연에 포함하지 않는다.

첫 진단은 41epoch에서 CTC loss가 감소하던 중 decoded WER=1.0이 계속돼 patience40으로 중단됐다. 기록·체크포인트·기존 계약을 보존하고, 별도 `diagnostic-overfit20-v2`에서 진단 최대400epoch/patience400·train WER≤0.05 도달 즉시 종료로 재시도한다. 정식 학습의 최대60epoch/patience10과 모델·데이터·optimizer 설정은 바꾸지 않는다. 이 진단 예산 조정은 test를 열기 전에 수행했다.

## 산출물과 실행기

- 실행기: [run_sentence_stgcn_campaign.py](/home/modeep/aaa/sms_server/ai/scripts/run_sentence_stgcn_campaign.py)
- 실험 루트: `/home/modeep/aaa/sms_server/ai/artifacts/sentence-stgcn-benchmark-v1`
- 공통 입력: `/home/modeep/aaa/sms_server/ai/artifacts/sentence-benchmark-v1/data/sentences.jsonl`
- 상태: `protocol/status.json`; 단계별 로그: `reports/*.log`.
- 학습: `runs/diagnostic-overfit20/`(첫 실패 기록), `runs/diagnostic-overfit20-v2/`, `runs/stgcn/seed-{42,123,2026}/`.
- 평가: `predictions/stgcn/seed-*/{val,test}/`.
- 자원: `latency/seed-*/process-*/`, `exports/stgcn/seed-*/size.json`.
- 최종 집계: `reports/summary.json`. 완료 시 이 문서는 실측 결과 보고서로 갱신된다.

실행 명령:

```bash
cd /home/modeep/aaa/sms_server
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u ai/scripts/run_sentence_stgcn_campaign.py
```

완료 단계는 유지하고 미완료 학습은 `last.pt`의 완료 epoch 다음부터 재개한다. Source/계약 hash가 바뀌면 조용히 이어가지 않고 감사를 위해 중단한다. 학습 도중 소스를 변경하지 않는다. 진단·정식 학습·test 결과를 혼동하거나 미실행 단계를 성공으로 표시하지 않는다.
