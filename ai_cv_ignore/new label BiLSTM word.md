# 의미 정정 49-label BiLSTM 단어 모델 학습·시험 보고서

- 작성/갱신: 2026-10-20 20:50:20 KST
- 상태: **학습·독립 평가·원천 정리 완료**
- 목적: 문장 BiLSTM-CTC로 전이 가능한 단어 encoder baseline 확보.
- 기존 코드 보존 커밋: `528294a`. 기존 문장 개발 중인 변경과 사용자 작업은 보존했다.

## 1. 범위와 데이터 정정

이 모델은 고립 단어 구간에서 한국어 gloss 하나를 인식하는 BiLSTM-Attention이다. 자연스러운 문장 번역 모델 자체가 학습됐다는 뜻은 아니다.

| 제외 WORD ID | 기존 표기 | 제외 이유 |
|---|---|---|
| WORD0005 | 눈 | 내리는 눈(雪) |
| WORD1599 | 다리 | 건너는 다리(橋) |
| WORD2553 | 찔리다 | 양심에 찔리다 계열 |
| WORD2639 | 팔 | 숫자 8 |

올바른 `눈=WORD1372`, `찔리다=WORD2481`, `팔=WORD1147`은 유지했다. 신체 다리의 대체 데이터가 없어 `다리` label은 제외했다.
총 5,955개 중 360개 제외 → **5,595개, 49 labels, 64 WORD IDs**.

단어별 deterministic 전처리가 완료된 기존 common2d T45 특징을 재사용했다. 각 sample ID·WORD ID·signer·angle·label을 원천 manifest와 대조한 뒤 제외·재분할·ID 재매핑했다. 이전 학습 가중치는 사용하지 않았다.

| split | 원본 partition | signer | 표본 |
|---|---|---|---:|
| train | AI Hub Training | REAL01~16에서 REAL06/08 제외, 14명 | 4,335 |
| val | AI Hub Training | REAL06, REAL08 | 630 |
| test | AI Hub Validation | REAL17, REAL18 | 630 |

signer/group overlap 0, 각 split 49-class와 D/F/L/R/U coverage 확인, NaN/Inf 0. 이전 v1 checkpoint는 REAL17/18을 학습했으므로 초기값으로 사용하지 않았다.

## 2. 학습 설정

| 항목 | 설정 |
|---|---|
| 입력 | annotation crop + 앞뒤 4 frame context, T45, common2d 465차원 |
| 모델 | BiLSTM 2층, hidden=256, bidirectional + attention pooling |
| dropout / batch | 0.3 / 128 |
| optimizer | AdamW, lr 3e-4, weight decay 1e-4 |
| loss | inverse-sqrt class weight + CrossEntropy label smoothing 0.05 |
| scheduler / clip | cosine / gradient norm 1.0 |
| augmentation | train만 작은 좌표 jitter·희소/짧은 frame dropout, flip 없음 |
| 실행 | PyTorch 2.9.1+cpu, CPU thread 4, workers=0, seed42 |
| 선택 | 최대 60 epoch, val macro-F1 최대 checkpoint, patience 15 |

최종 test는 epoch·checkpoint·frame 길이 선택에 사용하지 않고 학습 종료 후 고정된 best checkpoint에 한 번 실행한다. T45/seed42 단일 baseline이며 다중 길이·3-seed 정식 benchmark는 수행하지 않았다.

현재/최종 완료 epoch: **60**, validation best epoch: **55**, best val macro-F1: **0.977411**.

## 3. 독립 평가 결과

| 지표 | train (augmentation off) | val | official test |
|---|---:|---:|---:|
| 표본 | 4335 | 630 | 630 |
| 정확도 | 0.999077 | 0.976190 | 0.980952 |
| macro precision | 0.999425 | 0.980887 | 0.983264 |
| macro recall | 0.999317 | 0.978571 | 0.981633 |
| macro-F1 | 0.999367 | 0.977411 | 0.980650 |
| CE loss | 0.053989 | 0.152716 | 0.132242 |
| ECE | 0.049222 | 0.069681 | 0.066247 |

고립 단어 accuracy/macro-F1은 문장 gloss WER·한국어 번역 성능과 별개다. 이전 50-class v1의 macro-F1 0.9711은 label 의미와 split이 달라 동일 조건 개선량으로 비교하지 않는다.

validation의 class recall 0.80 미달: 팔=0.60. 따라서 macro-F1 기준을 통과했어도 모든 class recall 기준까지 통과한 최종 배포 모델로 판정하지 않는다.

### 클래스별 확인

test recall 0.80 이상: **47/49 classes**. 미달 항목은 오류 분석 대상으로 남기며 test 결과에 맞춰 재학습하지 않았다.

| label | support | precision | recall | F1 |
|---|---:|---:|---:|---:|
| 두근거리다 | 10 | 1.0000 | 0.7000 | 0.8235 |
| 모르다 | 20 | 1.0000 | 0.7500 | 0.8571 |
| 목 | 10 | 1.0000 | 0.8000 | 0.8889 |
| 아프다 | 10 | 1.0000 | 0.9000 | 0.9474 |
| 알다 | 20 | 1.0000 | 0.9500 | 0.9744 |
| 병원 | 10 | 0.7692 | 1.0000 | 0.8696 |
| 가능 | 20 | 0.8696 | 1.0000 | 0.9302 |
| 괜찮다 | 10 | 0.9091 | 1.0000 | 0.9524 |
| 방금 | 10 | 0.9091 | 1.0000 | 0.9524 |
| 답답 | 10 | 0.9091 | 1.0000 | 0.9524 |

전체 49개 class와 sample별 truth/prediction은 아래 CSV에 보존했다. WORD ID별 분석에는 존재하지 않는 다른 class로 희석되는 macro-F1 대신 `per_word_id_target_recall.csv`의 target recall을 사용한다.

### signer·angle과 지연

| 구분 | 항목 | 표본 | 정확도 | macro-F1 |
|---|---|---:|---:|---:|
| signer | REAL17 | 315 | 0.9714 | 0.9700 |
| signer | REAL18 | 315 | 0.9905 | 0.9908 |
| angle | D | 126 | 0.9762 | 0.9787 |
| angle | F | 126 | 0.9921 | 0.9948 |
| angle | L | 126 | 0.9762 | 0.9730 |
| angle | R | 126 | 0.9841 | 0.9782 |
| angle | U | 126 | 0.9762 | 0.9760 |

CPU batch=1 모델 추론: p50 **3.11ms**, p95 **3.22ms**. 평가 프로세스 peak RSS 1209.4MiB. 영상 디코딩·MediaPipe·전처리·한국어 생성 시간은 포함하지 않는다.

### 주요 test 혼동

| 정답 → 예측 | 횟수 |
|---|---:|
| 두근거리다 → 병원 | 3 |
| 모르다 → 가능 | 3 |
| 모르다 → 급하다 | 1 |
| 모르다 → 혈액형 | 1 |
| 아프다 → 방금 | 1 |
| 알다 → 불가능 | 1 |
| 목 → 답답 | 1 |
| 목 → 괜찮다 | 1 |

## 4. 문장 모델의 초기 encoder로 사용하는 방법

`best.pt`의 LayerNorm/BiLSTM encoder를 CTC 모델로 전이하고 attention pooling·49-class head는 문장 예측에 사용하지 않는다. 문장용 per-frame CTC head는 새로 학습한다.
문장 vocabulary가 49개와 다르면 label ID를 억지로 맞추지 않고 encoder-only로 전이한다. 현재 문장 trainer의 strict label-map 검사는 별도 명시적 전이 옵션 보완이 필요하다.
문장 test signer는 이 checkpoint의 train/validation signer와 겹치지 않아야 한다. REAL17/18은 이 모델의 최종 시험에 한 번 사용했으므로, 이를 활용해 반복 개발할 경우 새로운 독립 holdout도 계획해야 한다.

encoder 전이 검사: 통과. 49/97/318개 gloss의 새 CTC head에 encoder 18개 parameter tensor가 정확히 전달됐고, 짧은 문장의 단독/혼합 batch 출력 차이는 6e-8 이하였다. CTC head 자체를 학습한 결과는 아니다.

unknown/background는 학습하지 않았다. 웹캠의 무동작·부분 수어 거절 성능, 실제 문장 번역, MediaPipe domain adaptation 성능은 이 실험으로 입증되지 않는다.

## 5. 단어 원천 데이터 정리

사용자 요청에 따라 REAL01 정면(F)을 확인용으로 보존한다. 원래 의미가 잘못된 WORD ID도 확인용 자료에는 남지만 49-class 학습에는 포함하지 않았다.

| 보존 항목 | 수량 |
|---|---:|
| REAL01 F 단어 영상 | 67개 |
| REAL01 F 단어 keypoint clip | 67개 |
| REAL01 F 단어 morpheme JSON | 3,000개 |
| 기존·새 모델 checkpoint, 라벨, manifest, 결과 | 보존 |
| 새 49-class train/val/test feature shard | 전부 보존 |
| REAL/SEN 문장 주석·keypoint·ZIP 및 CROWD 자료 | 전부 보존 |

정리 상태: **완료**.
대상: keypoint 5,888 clips, raw metadata 267,000 JSON, WORD ZIP 3개, 구형 shard 디렉터리 3개.
목록 기준 삭제 대상 파일 980,531개, 할당 크기 약 **22.81GiB**.
실제 파일시스템 여유 증가 **22.86GiB**, 정리 후 여유 **133.60GiB**.
보존 파일 11,321개의 크기·SHA-256을 삭제 후 다시 대조했다.

원천 정리는 되돌릴 수 없다. 원래의 전체 raw JSON/ZIP으로 전처리를 바꿔 재실험하려면 다시 다운로드해야 한다. 이번 baseline의 재학습·평가는 보존한 49-class feature shard로 가능하다. Git 커밋은 삭제한 원천 자료의 백업이 아니다.

## 6. 산출물과 재현

- [49-class feature·split·학습 signer metadata](</home/modeep/aaa/sms_server/ai/artifacts/word49-semantic-official-v1/features/metadata.json>)
- [정정 manifest](</home/modeep/aaa/sms_server/ai/artifacts/word49-semantic-official-v1/real49.official-test-v2.csv>)
- [의미 정정·특징 재사용 QA](</home/modeep/aaa/sms_server/ai/artifacts/word49-semantic-official-v1/preparation-report.json>)
- [선택된 best checkpoint](</home/modeep/aaa/sms_server/ai/artifacts/word49-semantic-official-v1/runs/bilstm-t45-seed42/best.pt>)
- [마지막 checkpoint](</home/modeep/aaa/sms_server/ai/artifacts/word49-semantic-official-v1/runs/bilstm-t45-seed42/last.pt>)
- [epoch 학습 기록](</home/modeep/aaa/sms_server/ai/artifacts/word49-semantic-official-v1/runs/bilstm-t45-seed42/history.json>)
- [학습 설정](</home/modeep/aaa/sms_server/ai/artifacts/word49-semantic-official-v1/runs/bilstm-t45-seed42/config.json>)
- [전체 class 결과](</home/modeep/aaa/sms_server/ai/artifacts/word49-semantic-official-v1/runs/bilstm-t45-seed42/test/per_class.csv>)
- [표본별 시험 예측](</home/modeep/aaa/sms_server/ai/artifacts/word49-semantic-official-v1/runs/bilstm-t45-seed42/test/predictions.csv>)
- [WORD ID별 target recall](</home/modeep/aaa/sms_server/ai/artifacts/word49-semantic-official-v1/runs/bilstm-t45-seed42/test/per_word_id_target_recall.csv>)
- [시험 confusion matrix](</home/modeep/aaa/sms_server/ai/artifacts/word49-semantic-official-v1/runs/bilstm-t45-seed42/test/confusion_matrix.png>)
- [삭제 전 보존 파일 해시](</home/modeep/aaa/sms_server/ai/artifacts/word49-semantic-official-v1/retained-files.csv>)
- [원천 삭제 실행 기록](</home/modeep/aaa/sms_server/ai/artifacts/word49-semantic-official-v1/cleanup-execution.json>)

학습 실행:

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.train \
  --data ai/artifacts/word49-semantic-official-v1/features \
  --output ai/artifacts/word49-semantic-official-v1/runs/bilstm-t45-seed42 \
  --model bilstm --epochs 60 --batch-size 128 --workers 0 --early-stopping 15 --seed 42 --device cpu
```

새로운 재학습은 기존 run을 덮어쓰지 않도록 output을 새 경로로 지정한다. test 재평가를 모델 선택에 반복 사용하지 않는다.

자동 검증: 40 passed in 5.09s. 의미 제외 목록·49개 vocabulary·평가 split 차단·표본별 예측·WORD ID target recall 검증 등을 포함한다.

선택 checkpoint SHA-256: `eed53965cf6edfb6b27eccafe297c2d6b4c5876c3c24ac4fc0edc4a417c0d048`.
입력 manifest SHA-256: `4d8d37a52ab0d5ab40c9ede346761f7b2f2a82b0e0bcf9556768dfe7560871f7`.
