# 50개 응급 수어 원천데이터 의미·촬영 조건 분석 보고서

- 작성일: 2026-10-07 (Asia/Seoul)
- 분석 대상: AI Hub `004.수어영상` REAL/WORD 50개 라벨 후보
- 현재 manifest: `/home/modeep/aaa/sms-data/manifests/real50.csv`
- 현재 선택 데이터: 5,955 samples / 50 labels / 68 WORD IDs / 18 signers / 5 angles
- 관련 문서: `how to train3.md`, `BiLSTM test.md`, `LSTM progess1.md`

## 1. 결론

현재 데이터는 **keypoint 기반 BiLSTM의 기본 학습에는 사용할 수 있지만, 의미 검수 없이 그대로 최종 모델을 만드는 것은 부적절하다.**

사용자가 국립국어원 한국수어사전과 원천 MP4를 직접 대조해 확인한 아래 4개 WORD ID는 응급 라벨과 의미가 다르므로 학습·validation·test에서 모두 제외해야 한다.

| 제외 WORD ID | 현재 AI Hub label | 실제 확인 내용 | 판정 |
|---|---|---|---|
| WORD0005 | 눈 | 내리는 눈(雪) | 제외 |
| WORD1599 | 다리 | 건너는 다리(橋), 표현도 약간 다름 | 제외 |
| WORD2553 | 찔리다 | 양심에 찔리다 계열 | 제외 |
| WORD2639 | 팔 | 숫자 8 | 제외 |

이 4개는 단순한 동작 변형이 아니라 동음이의어 또는 다른 의미에 가까운 **semantic label noise**다. 모델 성능이 높게 나오더라도 원하는 응급 의미를 학습한 것이 아니므로 유지할 근거가 없다.

다만 네 WORD ID를 제외하면 다음 문제가 생긴다.

- 총 360 samples가 제거된다.
- 5,955 samples에서 5,595 samples로 줄어든다.
- WORD ID는 68개에서 64개가 된다.
- `눈`, `찔리다`, `팔`은 올바른 다른 WORD ID가 남는다.
- `다리`는 WORD1599가 유일하므로 라벨 자체가 사라진다.
- 따라서 대체 가능한 올바른 `다리` 데이터를 확보하기 전에는 실제 학습 태스크가 **49-class**가 된다.

결합 수어와 자연스러운 손 위치·속도·방향 차이는 위 오라벨과 같은 문제로 취급하면 안 된다.

- WORD2110 `감염병 = 감염 + 병`은 목표 개념 전체를 표현하는 결합 수어이므로 우선 유지할 수 있다.
- WORD0026 `급하다 = 서두르다 + 다급하다`도 목표 출력이 “급하다”라는 응급 개념이면 유지할 수 있다.
- 다만 단일 동작과 결합 동작을 같은 label로 묶으면 한 class 안에 서로 다른 시간 패턴이 생기므로 WORD ID별 평가와 T45/T60 비교가 필요하다.
- 의미가 동일한 범위의 손 위치·속도·방향 차이는 실제 사용자 일반화를 위해 필요한 변이이므로 기본적으로 유지한다.

REAL01이 WORD1102~WORD1496 구간에서 안경을 벗고 배경 밝기가 바뀐 현상은 현재 AI Hub keypoint 모델에는 **낮은 위험**이다. 배경 픽셀은 모델 입력에 포함되지 않고 해당 구간 crop의 손·얼굴·몸 landmark mask가 모두 100% 유효했다. 그러나 이 결과는 landmark 좌표의 의미적 정확도까지 보증하지 않으며, RGB 또는 MediaPipe 모델에서는 조명·안경 변화가 detector domain shift를 만들 수 있으므로 별도 검증이 필요하다.

## 2. 분석 근거와 범위

이번 분석은 다음 근거를 결합했다.

1. 사용자가 국립국어원 한국수어사전과 실제 MP4를 비교한 의미 판정.
2. 현재 manifest의 label↔WORD ID↔signer↔angle 관계.
3. 실제 형태소 annotation의 `start/end` 길이.
4. 현재 T45 shard에 저장된 crop 길이와 landmark 유효률.
5. 기존 T45/seed42 validation의 class 및 WORD ID별 결과.

국립국어원 사전의 의미 판정은 사용자의 수동 검수를 신뢰 가능한 1차 판정으로 사용했다. AI Hub metadata에 기록된 label이 사전 의미보다 우선한다고 가정하지 않았다. 실제 좌표가 손 모양을 정확하게 따라가는지는 mask만으로 완전히 검증할 수 없으므로, 본 보고서는 의미 검수와 데이터 구조 분석을 중심으로 한다.

## 3. 관련 없는 WORD ID 4개의 영향

### 3.1 데이터 분포

네 WORD ID는 각각 아래와 같이 완전한 묶음으로 존재한다.

| WORD ID | samples | signers | angles | signer당 samples |
|---|---:|---:|---|---:|
| WORD0005 | 90 | 18 | D/F/L/R/U | 5 |
| WORD1599 | 90 | 18 | D/F/L/R/U | 5 |
| WORD2553 | 90 | 18 | D/F/L/R/U | 5 |
| WORD2639 | 90 | 18 | D/F/L/R/U | 5 |
| 합계 | 360 | 18 | 5 angles | 20 |

따라서 특정 signer만 제거되는 편향은 없다. 각 signer에서 정확히 20 samples씩 빠지며 각 angle에서 72 samples씩 빠진다.

전체 결과:

| 항목 | 제거 전 | 제거 후 |
|---|---:|---:|
| samples | 5,955 | 5,595 |
| labels | 50 | 49 |
| WORD IDs | 68 | 64 |
| angle당 samples | 1,191 | 1,119 |

`LSTM progess1.md`에서 권장한 official-test-v2 split에 적용하면 다음과 같다.

| split | 제거 전 | 제거되는 수 | 제거 후 |
|---|---:|---:|---:|
| train, 14 signers | 4,615 | 280 | 4,335 |
| validation, REAL06/08 | 670 | 40 | 630 |
| official test, REAL17/18 | 670 | 40 | 630 |

### 3.2 라벨별 대체 가능성

| 라벨 | 제외 대상 | 남는 WORD ID | 남는 samples | 판단 |
|---|---|---|---:|---|
| 눈 | WORD0005 | WORD1372 | 85 | 49/50 유지 가능, REAL09 표본 없음 |
| 다리 | WORD1599 | 없음 | 0 | 대체 데이터 전까지 라벨 제외 |
| 찔리다 | WORD2553 | WORD2481 | 90 | 유지 가능 |
| 팔 | WORD2639 | WORD1147 | 90 | 유지 가능 |

현재 보유한 전체 Training/Validation morpheme metadata를 다시 검색해도 `다리` label은 WORD1599만 확인됐다. 현재 내려받은 metadata 범위 안에서는 다른 `다리` WORD ID를 선택할 수 없다.

대응 우선순위:

1. WORD1599를 `다리`로 사용하지 않는다.
2. 우선 49-class로 학습 protocol을 정리한다.
3. 별도의 올바른 `다리(신체)` 수어 영상을 수집하거나 다른 승인 데이터셋에서 대체한다.
4. 대체 데이터가 다른 촬영·추출 source라면 source-domain validation을 통과한 후 50-class에 복귀한다.

라벨 수를 반드시 50으로 맞추기 위해 의미가 틀린 WORD1599를 남겨두는 선택은 금지한다.

### 3.3 기존 validation 점수가 오라벨을 발견하지 못한 이유

기존 T45/seed42 validation에서 잘못된 WORD ID도 높은 분류 정확도를 보였다.

| WORD ID | validation support | 기존 accuracy |
|---|---:|---:|
| WORD0005 | 15 | 1.0000 |
| WORD1599 | 15 | 1.0000 |
| WORD2553 | 15 | 1.0000 |
| WORD2639 | 15 | 0.8667 |

이는 데이터가 올바르다는 증거가 아니다. train과 validation에 같은 잘못된 label 규칙이 반복돼 모델이 그 규칙을 성공적으로 학습한 결과다. 즉 signer-disjoint split은 사람 누출을 막지만 **체계적인 의미 오라벨**은 탐지하지 못한다.

특히 `팔`은 다음과 같았다.

- 올바른 후보 WORD1147 validation accuracy: 0.4667.
- 잘못된 WORD2639 validation accuracy: 0.8667.
- 통합 `팔` class recall: 0.6667.

성능이 더 좋은 WORD ID를 남기는 식으로 선택하면 숫자 8을 “팔”이라고 더 잘 인식하는 모델이 될 수 있다. 의미 검수가 모델 점수보다 먼저다.

주의: 현재 `evaluate.py`의 WORD ID별 `macro_f1`은 한 WORD ID 안에 실제로 존재하지 않는 나머지 class까지 0으로 평균해 약 `0.02` 수준으로 희석된다. WORD ID 분석에서는 현재 `accuracy`는 참고할 수 있지만, 해당 `macro_f1`은 직접 비교 지표로 사용하면 안 된다. 후속 코드에서 support가 있는 class만 평균하거나 각 WORD ID의 target recall/accuracy를 별도로 출력해야 한다.

## 4. 결합 수어 분석

### 4.1 WORD2110 감염병

- 구성: `감염 + 병`의 결합.
- samples: 90.
- signers: 18명.
- angles: 5개.
- 해당 label의 다른 WORD ID: 없음.
- annotation 동작 길이: 최소 1.302초, 중앙값 1.591초, p95 2.181초, 최대 2.364초.
- 기존 validation accuracy: 1.0000, support 15.

판정: **유지 가능, compound flag 필요.**

`감염병` 전체 개념을 하나의 고립 구간으로 인식하는 서비스라면 두 수어의 결합 자체는 오라벨이 아니다. BiLSTM은 시간 순서를 처리할 수 있으므로 `감염→병` 전체 구간을 하나의 class로 학습할 수 있다.

주의점:

- crop이 두 구성 동작을 모두 포함해야 한다.
- T15처럼 너무 짧은 resampling은 경계와 순서를 손실할 수 있다.
- T45와 T60에서 class recall을 별도로 비교한다.
- 향후 continuous sign recognition에서는 하나의 gloss로 볼지 `감염`, `병` 두 gloss로 분해할지 별도 annotation 정책이 필요하다.

### 4.2 WORD0026 급하다

- 사용자 확인 구성: `서두르다 + 다급하다`의 결합.
- samples: 90.
- annotation 길이 중앙값: 1.668초.
- 같은 `급하다` label의 대체 WORD1111: 85 samples, 중앙값 1.004초.
- WORD1111에는 REAL09 표본이 없다.
- 기존 validation에서 두 WORD ID 모두 accuracy 1.0000, support 각 15.

WORD0026과 WORD1111을 같은 `급하다` label로 유지하면 하나의 class에 짧은 표현과 긴 결합 표현이 함께 들어가는 multi-modal class가 된다. 이것은 잘못이라기보다 서비스 정책의 문제다.

권장안:

- 두 표현 모두 실제로 응급 상황의 “급하다”로 받아들여진다면 같은 최종 label로 유지한다.
- manifest에 `variant_id=WORD0026/WORD1111`, `is_compound`를 보존한다.
- train sampler에서 두 variant 중 하나가 과도하게 우세하지 않게 한다.
- validation/test 결과를 label뿐 아니라 WORD ID별 target recall로 보고한다.
- 웹캠 UI는 두 variant를 모두 `급하다`로 표시한다.

만약 수어 전문가의 2차 검수에서 WORD0026이 목표 의미와 다르다고 판정되면 제외할 수 있다. 이 경우에도 WORD1111 85 samples가 남아 `급하다` label 자체는 유지되며, official-test-v2 기준으로 예상 분포는 train 65 / validation 10 / test 10이다.

### 4.3 고정 길이 resampling 영향

전체 target 구간 중앙값은 1.334초다.

- WORD2110 중앙값: 1.591초.
- WORD0026 중앙값: 1.668초.
- WORD1111 중앙값: 1.004초.

결합 수어는 평균보다 길다. 현재 전처리는 긴 sequence를 target frame 수로 시간 보간하므로 T45에서도 학습은 가능하지만, 빠른 손 전환이나 두 구성 수어 사이의 짧은 경계를 압축할 수 있다. 결합 수어 때문에라도 T15/T30/T45/T60 비교를 완료해야 하며, 전체 macro-F1만 보지 말고 WORD2110과 WORD0026 recall을 따로 본다.

## 5. 손 위치·속도·방향 차이

대부분의 MP4에서 국립국어원 사전과 비교해 손 위치, 속도, 방향이 조금씩 다른 것은 다음 두 경우로 나눠야 한다.

### 유지해야 하는 변이

- signer의 체형과 관절 가동 범위 차이.
- 자연스러운 수행 속도 차이.
- 의미를 바꾸지 않는 위치·궤적 차이.
- 같은 수어의 허용되는 변이 또는 지역·개인 변이.
- 카메라 각도에 따른 2D 투영 차이.

이 변이는 실사용 일반화에 도움이 된다. 현재 shoulder-centered normalization, hand-local feature, 속도 feature, signer-disjoint split은 이런 차이를 학습·평가하기 위한 구조다.

### 검수해야 하는 변이

- 방향이 바뀌면 주체·대상 또는 의미가 달라지는 방향성 동사.
- 손 모양 변화가 다른 어휘를 만드는 경우.
- 움직임 횟수나 반복 여부가 의미를 바꾸는 경우.
- 위치가 얼굴/가슴/팔 등 다른 조음 위치로 이동해 별도 수어가 되는 경우.
- 사전 표제어와 동음이의어인 경우.

따라서 “사전 영상과 픽셀 단위로 같지 않다”는 이유만으로 제거하면 안 된다. 의미가 유지되는지는 최소 두 명의 검수자 또는 수어 전문가가 확인하고, 불확실한 샘플은 삭제하지 말고 quarantine 상태로 둔다.

권장 semantic audit 필드:

```text
semantic_status: accepted | excluded | quarantine | compound | variant
semantic_reason
dictionary_gloss
reviewed_by
reviewed_at
variant_group
```

## 6. REAL01 WORD1102~WORD1496 촬영 조건 변화

### 6.1 영향 범위

현재 50-label 선택 데이터에서 이 숫자 범위에 들어가는 WORD ID는 24개다.

```text
WORD1102 답답
WORD1111 급하다
WORD1143 듣다
WORD1147 팔
WORD1152 아프다
WORD1171 떨다
WORD1185 알다
WORD1194 알다
WORD1210 얼굴
WORD1229 쓰러지다
WORD1249 머리
WORD1253 몸
WORD1254 두근거리다
WORD1276 임신
WORD1279 입
WORD1282 가능
WORD1342 왼쪽
WORD1343 오른쪽
WORD1358 떨다
WORD1372 눈
WORD1376 목
WORD1381 괜찮다
WORD1386 몸
WORD1496 병원
```

REAL01에서는 24 WORD IDs × 5 angles = 120 samples가 해당한다.

### 6.2 현재 keypoint 모델에 대한 영향

원본 annotation crop의 confidence mask를 직접 집계한 결과:

| 비교 집합 | clips | crop frames | left hand | right hand | face | body |
|---|---:|---:|---:|---:|---:|---:|
| REAL01, WORD1102~1496 | 120 | 5,095 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| REAL01, 그 밖의 WORD ID | 215 | 11,320 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| REAL02, 같은 WORD 범위 | 110 | 5,120 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| REAL03, 같은 WORD 범위 | 120 | 5,020 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

confidence threshold 0.05 기준으로 검출 누락은 관찰되지 않았다. 현재 모델에는 RGB 배경과 안경 픽셀 자체가 들어가지 않으므로 배경 밝기 변화는 직접적인 label 단서가 되지 않는다.

T45 shard에서 REAL01 해당 구간의 평균 hand/frame valid ratio가 0.9111이고 구간 밖이 0.9375였지만, 이는 해당 구간 crop 중앙값이 43 frames로 T45보다 짧아 뒤쪽 zero padding이 들어간 영향이 크다. 원본 crop mask는 100%였으므로 이 차이를 detector 실패라고 해석하면 안 된다.

판정: **현재 AI Hub keypoint BiLSTM에서는 유지 가능.**

### 6.3 남는 위험

- AI Hub confidence가 거의 모두 1이므로 mask 100%가 좌표 위치의 정확성을 보장하지 않는다.
- 안경 제거가 eyebrow/lip 좌표의 미세한 위치와 안정성에 영향을 줄 수 있다.
- 밝기 변화는 향후 로컬 MediaPipe의 face/hand detection confidence에 영향을 줄 수 있다.
- RGB 모델은 배경 밝기를 label shortcut으로 학습할 수 있다.
- 촬영 순서가 WORD ID 순서와 연결돼 있어 같은 구간의 조명 조건이 특정 label 집합과 상관될 수 있다.

후속 검증:

1. REAL01의 WORD1102 직전·구간 내부·WORD1496 직후 MP4에서 동일한 MediaPipe 버전으로 landmark를 다시 추출한다.
2. hand/face detection rate, jitter, frame dropout, shoulder-normalized coordinate 분포를 비교한다.
3. REAL01을 train에서 제외한 ablation과 포함한 baseline을 비교한다.
4. RGB 모델을 만들 경우 brightness/color augmentation을 train에만 적용한다.
5. signer/WORD ID별 촬영 session 또는 condition ID를 manifest에 기록한다.

## 7. 학습 가능성 최종 판정

| 항목 | 현재 판정 | 조치 |
|---|---|---|
| 4개 의미 불일치 WORD ID | 사용 불가 | 모든 split에서 제외 |
| 다리 label | 사용 불가 | 대체 데이터 전까지 49-class |
| 눈 WORD1372 | 사용 가능 | REAL09 누락 및 split count 확인 |
| 찔리다 WORD2481 | 사용 가능 | 유지 |
| 팔 WORD1147 | 사용 가능하지만 난도 높음 | confusion 및 keypoint overlay 검수 |
| 감염병 WORD2110 결합 수어 | 조건부 사용 가능 | compound flag, T45/T60 비교 |
| 급하다 WORD0026 결합 수어 | 조건부 사용 가능 | WORD1111과 variant별 평가 |
| 자연스러운 위치·속도 차이 | 권장 | 의미 동일성만 검수 |
| REAL01 안경·조명 변화 | keypoint 모델에서 사용 가능 | MediaPipe/RGB 전환 전 domain audit |

즉, 현재 데이터의 핵심 문제는 영상 품질보다 **label 의미 정합성**이다. 잘못된 4개 WORD ID를 제거하고 결합·variant 정보를 보존하면 keypoint BiLSTM 학습을 계속할 수 있다.

## 8. 권장 데이터 버전과 구현 변경

원본 디렉터리에서 파일을 삭제하지 않는다. manifest 단계에서 제외하고 이유를 기록한다.

권장 파일:

```text
/home/modeep/aaa/sms-data/manifests/semantic-exclusions-v1.csv
/home/modeep/aaa/sms-data/manifests/real49.semantic-v1.csv
/home/modeep/aaa/sms-data/manifests/real49.semantic-official-test-v2.csv
```

`semantic-exclusions-v1.csv` 예시:

```csv
word_id,current_label,status,reason
WORD0005,눈,excluded,내리는 눈(雪)
WORD1599,다리,excluded,건너는 다리(橋)
WORD2553,찔리다,excluded,양심에 찔리다 계열
WORD2639,팔,excluded,숫자 8
```

필요한 코드 변경:

1. `build_manifest.py`에 WORD ID allow/deny audit 파일 입력을 추가한다.
2. 제외된 row 수와 이유를 summary에 기록한다.
3. 라벨 목록을 하드코딩된 50개 조건에서 분리해 49-class도 명시적으로 허용한다.
4. `dataset_partition`을 추가해 AI Hub Training과 Validation을 보존한다.
5. official-test-v2 split을 적용한다.
6. WORD ID별 평가는 support가 있는 target metric으로 수정한다.
7. compound/variant field를 shard까지 보존한다.
8. semantic manifest hash와 exclusion-list hash를 checkpoint에 저장한다.

기존 `real50.csv`, `common2d-t45-v2`, `bilstm-common2d-t45-seed42-cpu-v2`는 삭제하지 않고 오라벨 발견 전 baseline으로 보존한다. 새 결과와 같은 이름으로 덮어쓰지 않는다.

## 9. 재학습 순서

1. 네 WORD ID를 quarantine/exclusion list에 등록한다.
2. 49-class label list와 semantic manifest를 만든다.
3. official-test-v2 기준으로 train 4,335 / val 630 / test 630을 검증한다.
4. split별 49 class coverage를 확인한다.
5. 각 angle, signer, WORD ID count와 leakage를 확인한다.
6. T15/T30/T45/T60 shard를 새 이름으로 만든다.
7. seed 42/123/2026으로 validation benchmark를 수행한다.
8. 전체 macro-F1 외에 variant/compound target recall을 비교한다.
9. frame length와 학습 protocol을 동결한다.
10. REAL17/18 official test를 한 번 평가한다.
11. 올바른 `다리(신체)` 데이터를 확보하면 기존 49-class 결과와 섞지 말고 새 50-class data version으로 다시 학습한다.

최종 test 전 필수 acceptance 조건:

- semantic exclusion 4 WORD IDs가 train/val/test 어디에도 없음.
- `다리`가 0 sample인 상태로 50-class label map에 남아 있지 않음.
- signer/utterance group overlap 0.
- validation/test augmentation 없음.
- WORD2110과 WORD0026 전체 동작 crop 누락 없음.
- 모든 유지 class에 validation/test support 존재.

## 10. 추가 수동 검수 권장 목록

우선순위는 다음과 같다.

1. 같은 label에 여러 WORD ID가 연결된 모든 항목.
2. 현재 `팔`처럼 WORD ID별 성능 차이가 큰 항목.
3. 방향성 의미가 있을 가능성이 높은 `왼쪽`, `오른쪽`, `돕다`.
4. 결합 수어 `감염병`, `급하다`.
5. REAL01 촬영 조건 변화 범위 24 WORD IDs.
6. 기존 confusion 우선 항목 `팔`, `왼쪽`, `가능`, `불가능`.

수동 검수는 `accepted/excluded/quarantine/compound/variant` 중 하나로 상태를 남기고, 원본 파일을 직접 삭제하지 않는다. 그래야 이후 사전 해석이 바뀌거나 전문가 검수가 추가됐을 때 데이터 버전을 재현할 수 있다.
