# BiLSTM 문장 gloss 인식 학습·검증·테스트 및 벤치마크 결과

- 완료 시각: **2026-10-23 19:50:56 KST**. 최종 상태: `completed_with_input_failure`(원천 불완전 입력 1개 포함).
- 기존 코드 보존 커밋: `deb5df8`. 기존 14개 모델 hash 기록과 주요 baseline 복사본을 보존했다.
- 모델: FP32 2층 양방향 BiLSTM(hidden 256) + CTC, 새 50 gloss + blank, 정면 F, scratch.
- 출력: 한국어 자유 문장이 아닌 순서 있는 `predicted_glosses` 배열.
- REAL01~16 중 06/08 제외 train, REAL06/08 val, REAL17/18 test. 3 seeds=42/123/2026.
- Source-backed closed 표본 수: {'train': 8262, 'val': 1181, 'test': 1187}. 다중 gloss: {'train': 7637, 'val': 1091, 'test': 1099}.
- 본 결과는 318개 어휘 실험이나 TCN/ST-GCN 비교 결과가 아니다. source가 없는 OOV 문장까지 포함한 full-domain 성능은 측정하지 않았다.

## 최종 test 품질

동일한 reference scope에서 seed별 corpus 지표를 산출한 뒤 mean±sample std(ddof=1)를 계산했다.

| Scope | 정렬 token Macro F1 | Corpus gloss WER | 전체 gloss 배열 exact match |
|---|---:|---:|---:|
| closed_multi | 0.991443 ± 0.002097 | 0.012951 ± 0.002423 | 0.957537 ± 0.006950 |
| closed_all | 0.990536 ± 0.002996 | 0.013510 ± 0.001766 | 0.957877 ± 0.004378 |
| closed_single | 0.956288 ± 0.036441 | 0.037879 ± 0.036529 | 0.962121 ± 0.036529 |

Macro F1은 Levenshtein 정렬의 TP/FP/FN을 모든 문장에 합산한 뒤 reference support가 있는 gloss들의 F1을 평균한다. 반복·순서를 보존하고 epsilon은 macro에서 제외한다. fixed50 보조 지표, S/D/I, per-gloss 결과·confusion은 원본 metrics에 있다.

## Seed별 품질·자원

CPU eager FP32, batch 1, 동시 요청 1, intra-op 4/inter-op 1. 지연은 validation 실제 T 분포에서의 recognition(입력 전송+forward+decode)이다. 각 seed의 독립 3 process p95 중앙값과 범위를 표시한다.

| Seed | Best/실행 epoch | Test multi F1 | Test multi WER | Recognition p50 / p95 ms | p95 process 범위 ms | Active params | 배포 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | 20/30 | 0.992267 | 0.015645 | 8.205 / 10.744 | 10.302–10.902 | 3,084,757 | 11.841 |
| 123 | 35/45 | 0.993003 | 0.012256 | 8.205 / 10.722 | 10.689–10.764 | 3,084,757 | 11.841 |
| 2026 | 38/48 | 0.989059 | 0.010952 | 8.208 / 10.751 | 10.694–10.763 | 3,084,757 | 11.841 |

## 측정 범위와 한계

- hidden 256/2층/dropout .3, AdamW lr 3e-4/weight decay 1e-4, batch 16, 최대 60epoch/patience 10/clipping 1.0. augmentation·scheduler 없음.
- Best 선택은 multi-gloss val WER → 전체 val WER → 이른 epoch다. test 전에 checkpoint·greedy decoder·seed 정책·배포 export·측정 panel을 고정했다.
- CPU packed 경로 대신 padding을 유효 prefix 뒤로 보내는 방향별 oneDNN LSTM 경로를 사용했다. 원래 packed 경로와 logits·gradient 일치 테스트를 통과했다. 모델 구조·차원·전체 T는 유지했다.
- Feature는 train/val/test별 전체 문장 T를 유지한다. 데이터 사전 점검과 hash를 통과한 feature를 RAM cache로 재사용해 반복 디스크 읽기를 줄였다.
- 각 길이 구간 warmup 20회 뒤 100회 측정(가능하면 20개 unique 문장), 3개의 새 process. balanced panel과 실제 validation 분포 요청을 분리해 raw trials에 보존했다.
- model-only 지연은 별도의 forward로 측정했다. recognition timer가 앞선 model-only 출력을 재사용하지 않는다. 느린 정상값을 제거하지 않았다.
- Session E2E·클라이언트 네트워크·원본 영상의 landmark 추출 시간은 미측정(null)이다. recognition p95로 문장 종료 후 1초 서비스 목표 통과를 주장하지 않는다.
- 모델 크기는 registered/trainable/active parameter를 구별한다. 미사용 단어 classifier/attention은 active에서 제외하고, optimizer 없는 weights·실제 TorchScript·어휘/전처리/decoder 파일의 크기/hash를 저장했다.
- 동일 TorchScript 산출물을 유효 val/test 입력 전체에 재적용해 eager와 gloss 배열이 동일함을 확인했다. QA 입력 거부는 모델 추론 없이 동일한 빈 응답으로 채점한다. 크기 표의 배포 package에는 중복 audit용 inference-weights 파일을 넣지 않았다.
- 50개 vocabulary는 사용자에게 이미 선택·정리된 목록이다. 신규 데이터 기반 vocabulary 선정의 완전한 train-only 독립성이나 미검수 gloss의 의미 정확성을 새로 증명한 실험은 아니다.
- Test signer는 2명뿐이고 과거 단어 모델 실험에서 이 두 signer를 평가한 이력이 있다. 새로운 SMS 사용자와 MediaPipe domain에 대한 독립 검증이 필요하다.
- 원천 문장 MP4가 없어 실제 영상 overlay/의미 전수 검수와 MediaPipe 별도 domain 시험은 수행하지 않았다.

## 결과 파일

- 실험 루트: `/home/modeep/aaa/sms_server/ai/artifacts/sentence-benchmark-v1`
- `protocol/`: 공통 계약, 모델별 frozen protocol, campaign hash, 진행/완료 기록.
- `data/`: 전체 후보 inventory, source/OOV 제외 목록, 고정 manifest, feature와 receipt.
- `runs/bilstm/seed-*`: best.pt/last.pt, history, data audit, optimizer/RNG 재개 상태.
- `predictions/bilstm/seed-*/{val,test}`: 배열 예측, WER/F1, per-gloss CSV와 confusion.
- `latency/seed-*/process-*`: raw 요청 시간, 길이별/범위별 통계, cold-start·메모리·환경.
- `exports/bilstm/seed-*`: 실제 deployment 파일과 size/hash, export 일치 확인.
- `reports/summary.json`: 모든 seed 결과와 mean/std의 기계 판독 원본.
- 재개 실행기: `ai/scripts/run_sentence_bilstm_campaign.py`. 기존 완료 단계는 유지하며 미완료 학습은 last.pt의 epoch 경계에서 재개한다.

## 최종 테스트 입력 실패와 채점 정책

- 고정된 test 1,187개 중 `NIA_SL_SEN0734_REAL17_F` 한 개는 정면 19프레임/5.534초(3.433fps)로 기존 최소 8fps QA를 통과하지 못했다. 같은 촬영의 다른 각도는 166프레임이다.
- FPS 기준·모델 가중치·decoder·원래 manifest를 바꾸지 않았다. 테스트 추론 전에 원천 QA 증거와 별도 protocol amendment를 기록했다.
- 해당 표본을 삭제하거나 다른 각도로 대체하지 않았다. 실제 모델 추론은 1,186개이며 실패 1개는 `input_status=qa_rejected`, `predicted_glosses=[]`로 전체 1,187개 점수에 포함했다. 빈 배열은 입력 실패 채점 규칙이며 해당 데이터의 모델 예측 결과가 아니다.
- 위 주 표는 이 입력 실패의 삭제 오류까지 포함한다. 유효 입력만의 보조 결과는 각 metrics의 `valid_input_quality_scopes`에 별도로 있다.
- 입력 거부율은 1/1,187(약 0.084%)이다. 따라서 상태는 `completed_with_input_failure`이며, 모든 원천 입력이 정상인 완전한 시스템 시험이나 타 모델과의 최종 순위 확정으로 해석하지 않는다.
- 원천 정면 데이터 복구 후에는 별도의 test protocol/version으로 재평가해야 하며 이번 기록을 덮어쓰지 않는다.
- 증거: `protocol/test-input-fps-audit.json`, `protocol/test-input-rejections.json`, `protocol/test-input-policy-amendment.json`.

## 완료 후 재확인·사용할 모델

- 전체 AI 코드 테스트 **80개 통과**. 세 seed의 test 예측 JSONL에서 점수를 재계산해 저장 metrics와 완전히 일치함을 확인했다.
- 각 seed 모두 원래 test 1,187개 sample ID와 reference 배열을 보존했고, 모든 유효 예측은 고정 vocabulary의 gloss 배열이다. QA 입력 실패 1개는 명시적으로 빈 예측으로 채점했다.
- 기존 모델 14개 파일의 SHA-256은 개발 전 보존 기록과 모두 일치하며 누락된 파일이 없다.
- 독립 작업 `sms-bilstm-campaign-20261023.service`는 종료 코드 0으로 완료됐다. 더 이상 학습/벤치마크를 실행 중인 상태가 아니다.
- 대화 서버 재시작으로 버린 부분 epoch의 추가 시간은 `protocol/recovery-20261023.json`을 확인한다. history의 시간 합계는 완료된 epoch만 포함한다.
- 사전에 선택한 기본 배포 seed는 **42**다. test 결과를 보고 seed를 다시 고르지 않았다.

기본 checkpoint:

```text
/home/modeep/aaa/sms_server/ai/artifacts/sentence-benchmark-v1/runs/bilstm/seed-42/best.pt
```

활성 encoder+CTC head만 포함한 기본 배포 artifact:

```text
/home/modeep/aaa/sms_server/ai/artifacts/sentence-benchmark-v1/exports/bilstm/seed-42/model-scripted.pt
```

`sentence_session.py`는 checkpoint로부터 문장 전체 feature를 읽어 `predicted_glosses` 배열을 반환한다. TorchScript는 `[B,T,465]`와 lengths를 받아 `[B,T,51]` logits를 반환하므로, 같은 폴더의 vocabulary/decoder 계약으로 CTC decoding을 적용한다.
