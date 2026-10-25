# SMS BiLSTM 벤치마크 실행 가이드

작성 기준: 2026-09-27  
참고 문서: `how many.md`, `how to train.md`, `how to combinate.md`, `explain.md`  
대상 구현: `ai/src/cv_pipeline`

## 0. 이 문서의 목적

이 문서는 SMS의 현재 모델인 `GlossLSTM`을 **50개 고립 수어 단어를 분류하는 BiLSTM baseline**으로 검증하기 위해 실제로 해야 할 일을 순서대로 정리한다.

이번 벤치마크가 답해야 할 질문은 다음과 같다.

1. 보지 못한 수어자에게도 50개 단어를 구분하는가?
2. AI Hub OpenPose 키포인트로 학습한 모델이 MediaPipe 웹캠 입력에서도 동작하는가?
3. 단어가 정확히 잘린 clip과 실제 streaming window 사이의 성능 차이는 얼마인가?
4. unknown/background 입력을 잘못 50개 단어로 인식하는 비율은 얼마인가?
5. 15프레임이 충분한가, 아니면 30/45프레임이 필요한가?
6. 정확도뿐 아니라 실제 기기에서 지연시간과 메모리가 허용 가능한가?

이번 단계에서는 다음을 하지 않는다.

- 문장 2,000개를 2,000-class로 분류하지 않는다.
- 지문자 800개와 지숫자 200개를 현재 모델에 합치지 않는다.
- 3,000개 단어 전체로 바로 확장하지 않는다.
- AI Hub 2.63 TB 전체 MP4를 먼저 다운로드하지 않는다.
- validation/test 결과를 보면서 계속 test 조건을 수정하지 않는다.

## 1. 먼저 알아야 할 현재 상태

### 1.1 현재 모델은 이미 BiLSTM이다

`ai/src/cv_pipeline/model.py`의 `GlossLSTM`은 기본값이 `bidirectional=True`다. 따라서 이름은 `GlossLSTM`이지만 실제 기본 모델은 다음 구조다.

```text
[B, T, 529]
  → LayerNorm
  → 2-layer BiLSTM(hidden=256)
  → temporal attention pooling
  → Dropout
  → 50/51-class classifier
```

이번 벤치마크 결과에는 모델명을 반드시 다음처럼 기록한다.

```text
BiLSTM-Attention, 2 layers, hidden 256, bidirectional=True
```

단순히 `LSTM`이라고 기록하면 이후 단방향 LSTM 및 TCN과의 비교가 모호해진다.

### 1.2 현재 입력 특징

기본 입력은 74개 landmark를 15프레임으로 맞춘 `[15,529]` 배열이다.

| 구성 | 차원 |
|---|---:|
| 74점 × xyz | 222 |
| 74점 × 1차 속도 | 222 |
| landmark 유효성 mask | 74 |
| 손·얼굴 기하 특징 | 11 |
| 합계 | 529 |

74점은 왼손 21, 오른손 21, 눈썹·입술 20, 상체 12점이다.

### 1.3 현재 코드를 바로 본실험에 쓰면 안 되는 이유

다음 항목은 본실험 전에 보완해야 한다.

- 실제 AI Hub OpenPose JSON을 canonical 형식으로 바꾸는 adapter가 없다.
- AI Hub의 세 번째 값은 confidence인데 현재 내부 좌표의 세 번째 값은 z다.
- OpenPose 얼굴 70점과 MediaPipe Face Mesh 인덱스는 호환되지 않는다.
- `split_manifest.py`는 signer만 보며 실사-가상 파생 관계를 묶지 않는다.
- checkpoint가 validation macro-F1이 아니라 accuracy 기준으로 선택된다.
- test split을 평가하고 결과를 저장하는 명령이 없다.
- unknown/background 데이터와 거부율 평가가 없다.
- shard loader가 `feature_version` 일치를 검사하지 않는다.
- 15프레임이 하드코딩되어 길이 ablation을 할 수 없다.

이 항목을 고치지 않고 나온 숫자는 “BiLSTM 성능”보다 데이터 변환과 평가 누수의 영향을 더 크게 받을 수 있다.

## 2. 벤치마크 범위 고정

### 2.1 클래스 범위

1차 benchmark는 다음 두 단계로 나눈다.

| 단계 | 클래스 | 목적 |
|---|---:|---|
| B0 | 단어 10개 | 파이프라인 및 overfit 검증 |
| B1 | 단어 50개 + unknown/background | 정식 BiLSTM baseline |

B1에서 50개 target gloss와 `unknown`을 하나의 고정 label 목록으로 만든다.

```text
ai/data/target_glosses_50.txt
```

선정 기준은 다음과 같다.

- 서비스 빈도·핵심성 35%
- 시각적 구별 가능성 20%
- 데이터 품질·완전성 20%
- 사용자 행동 완결성 15%
- 한손/양손·방향·얼굴 표현의 다양성 10%
- 비슷한 수형이나 궤적을 가진 hard-negative 쌍 최소 10쌍 포함

정확한 label은 annotation 목록을 확보한 뒤 농인 연구자 또는 수어 전문가와 확인한다.

### 2.2 표본 수

50개 단어의 실촬영 데이터는 이론적으로 다음과 같다.

```text
50단어 × 20명 × 5각도 = 5,000클립
```

수어자 분할은 14/3/3명을 권장한다.

| split | 수어자 | 클래스당 실사 clip | 전체 target clip |
|---|---:|---:|---:|
| train | 14 | 약 70 | 약 3,500 |
| validation | 3 | 약 15 | 약 750 |
| test | 3 | 약 15 | 약 750 |

가상 데이터는 존재하는 클래스에 한해 train에만 넣는다. validation과 test의 공식 점수는 REAL 데이터만 사용한다.

### 2.3 unknown/background 구성

초기 unknown 표본은 target 실사 clip 수의 20~50%를 목표로 한다.

- 선택되지 않은 AI Hub 단어 중 target과 유사한 hard negative
- 무동작과 대기 자세
- 단어 시작·종료 전이
- 부분 단어 또는 잘린 window
- 얼굴 만지기, 옷 정리 등 일반 동작
- 손이 화면 밖으로 나가거나 landmark가 심하게 누락된 입력

선택 밖 2,950개 단어를 모두 하나의 unknown 클래스로 넣지 않는다. 층화 표본으로 시작하고 첫 모델이 실제로 오인식한 샘플을 hard-negative mining으로 추가한다.

## 3. 데이터 다운로드 순서

전체 데이터가 아니라 다음 순서로 받는다.

1. 최신 설명서, 샘플 데이터, AI Hub 파일 트리.
2. 형태소/비수지 annotation과 파일 메타데이터.
3. B0 10단어의 정면(F) 키포인트.
4. B1 50단어의 정면(F) 키포인트.
5. 같은 50단어의 5각도 키포인트.
6. 동일 sample 일부의 원본 MP4. MediaPipe/OpenPose 비교용이다.
7. 벤치마크에서 필요성이 확인된 경우에만 추가 영상.

원본, 중간 결과, 파생 데이터, 실행 결과를 분리한다.

```text
data-root/
├─ raw/          # AI Hub 원본 ZIP/JSON/MP4, 읽기 전용
├─ staging/      # 압축 해제 및 변환 작업
├─ manifests/    # split 전후 manifest, label 목록
├─ derived/      # canonical landmark와 NPZ shard
└─ runs/         # checkpoint, metrics, 환경 정보
```

API key와 개인정보가 포함된 원본 경로는 Git에 넣지 않는다.

## 4. 본실험 전에 구현할 항목

### P0-1. AI Hub OpenPose adapter

실제 JSON을 다음 내부 표현으로 변환한다.

```text
xyz:             [T,74,3]
landmark_mask:   [T,74]
```

변환 규칙은 다음과 같다.

- OpenPose `(x,y,confidence)`에서 x/y만 좌표로 사용.
- x는 영상 폭, y는 영상 높이로 나눠 정규화.
- z는 0으로 채움.
- confidence 임계값 미만은 `landmark_mask=0`.
- BODY_25 pose를 내부 상체 12점 의미 순서로 재배열.
- OpenPose 얼굴 70점에서 눈썹·입술 20점을 의미 기준으로 선택.
- 손 21점의 좌우와 mirror 여부를 영상 overlay로 검증.
- 빈 `people`, 다중 person, 누락 프레임을 명시적으로 처리.

OpenPose와 MediaPipe 특징은 별도 버전을 사용한다.

```text
openpose74-v1
mediapipe74-v2
```

### P0-2. manifest 확장

manifest에 다음 열을 사용한다.

```text
path,label,signer_id,split,source_type,sample_id,
angle,capture_type,utterance_group,feature_source
```

- `utterance_group`: 같은 발화의 5개 시점과 파생 synthetic을 묶는다.
- `capture_type`: REAL/SYN/CROWD 구분.
- `feature_source`: openpose/mediapipe 구분.
- `angle`: F/U/D/R/L 구분.

자동 검증에서 다음 상황이면 즉시 실패시킨다.

- 한 signer가 둘 이상의 split에 존재.
- 한 `utterance_group`이 둘 이상의 split에 존재.
- validation/test에 SYN이 존재.
- 어떤 target class가 train/validation/test 중 하나에 없음.
- 중복 `sample_id`가 존재.

### P0-3. 전처리 파라미터화

`target_frames`를 CLI에서 지정할 수 있도록 바꾼다. 최소 다음 세 가지 shard를 별도 디렉터리에 만든다.

```text
derived/bilstm-t15/
derived/bilstm-t30/
derived/bilstm-t45/
```

서로 다른 길이의 shard를 같은 폴더에 섞지 않는다. `labels.json`에 다음 정보를 저장한다.

```json
{
  "feature_version": "openpose74-v1",
  "target_frames": 30,
  "feature_dim": 529,
  "label_to_id": {}
}
```

### P0-4. 학습 및 평가 기능

`train.py`에 다음 기능이 필요하다.

- `--bidirectional`을 명시적으로 기록.
- best checkpoint를 `val_macro_f1` 기준으로 선택.
- optimizer와 scheduler state를 저장해 resume 지원.
- epoch별 wall-clock time과 peak GPU memory 기록.
- class별 precision/recall/F1 저장.
- seed와 모든 hyperparameter를 config로 저장.

별도 `evaluate.py`에서 다음을 출력한다.

- loss, top-1 accuracy, macro-F1.
- 클래스별 precision/recall/F1/support.
- confusion matrix.
- signer별·각도별·feature source별 점수.
- unknown false accept rate와 target false reject rate.
- confidence 및 calibration 결과.
- batch=1 latency p50/p95와 peak memory.

### P0-5. dataset 검증

`NPZShardDataset`은 shard를 열 때 다음을 검사해야 한다.

- 모든 shard의 `feature_version` 일치.
- `target_frames`와 feature dimension 일치.
- label ID 범위.
- NaN/Inf 부재.
- sample/signature 누수 검사에 필요한 메타데이터 존재.

## 5. 데이터 QA Gate

### Gate A - 10개 파일 시각 검증

무작위가 아니라 다음 조건을 포함해 최소 10개를 overlay한다.

- 정면/좌/우/상/하 각도.
- 한손/양손 수어.
- 손이 얼굴을 가리는 동작.
- 손이 서로 교차하는 동작.
- 얼굴과 손이 가까운 동작.

통과 조건:

- 좌우 손이 바뀌지 않음.
- 손가락 point 순서가 올바름.
- 어깨 중심과 크기 정규화가 안정적임.
- 얼굴 20점이 실제 눈썹·입술을 가리킴.
- confidence가 z로 들어가지 않음.

### Gate B - 통계 검증

전처리 report에 다음을 저장한다.

- 클래스·signer·angle별 sample 수.
- 왼손/오른손/양 어깨 검출률.
- 유효 frame 비율.
- 제외 sample 수와 사유.
- clip 길이의 최소/중앙/p95/최대.
- 좌표 범위와 비정상 jump 비율.

유효 프레임 5개 미만, label 불일치, timestamp 역전, 심한 좌우 swap은 제외한다.

### Gate C - B0 overfit

10클래스의 수백 sample로 작은 train subset을 만든다.

통과 조건:

- train accuracy 95% 이상.
- loss가 안정적으로 감소.
- 한 클래스만 반복 예측하지 않음.
- 작은 subset의 sample을 수동 확인했을 때 label과 예측이 일치.

이 단계가 실패하면 모델 크기를 키우지 않는다. 데이터 변환, label map, mask, normalization을 먼저 확인한다.

## 6. 정식 BiLSTM 실험 설계

### 6.1 고정 기본값

```text
model:              BiLSTM + attention
hidden_size:        256
num_layers:         2
dropout:            0.3
bidirectional:      true
optimizer:          AdamW
learning_rate:      3e-4
weight_decay:       1e-4
loss:               CrossEntropy + label_smoothing 0.05
gradient_clip:      1.0
epochs:             최대 60
early_stopping:     val_macro_f1 patience 10
batch_size:         128, 메모리 부족 시 조정
checkpoint metric:  val_macro_f1
```

하나의 결과만 만들지 않고 seed `42`, `123`, `2026`을 사용한다. 최종값은 평균±표준편차로 보고한다.

### 6.2 실험 순서

한 번에 여러 변수를 바꾸지 않는다.

| ID | 목적 | frames | 입력 | unknown | 비고 |
|---|---|---:|---|---|---|
| E0 | 코드 정상 동작 | 15 | REAL/F | 없음 | B0 10단어 |
| E1 | 현재 baseline 재현 | 15 | REAL/5각도 | 포함 | B1 50단어 |
| E2 | 시간 길이 비교 | 30 | E1과 동일 | 포함 | 주 비교 |
| E3 | 시간 길이 비교 | 45 | E1과 동일 | 포함 | 장동작 확인 |
| E4 | synthetic 효과 | E1~E3 최적 | train에 SYN 추가 | 포함 | REAL-only 평가 |
| E5 | feature domain | 최적 | MediaPipe 추출 subset | 포함 | OpenPose와 A/B |
| E6 | 서비스 fine-tuning | 최적 | 팀 웹캠 데이터 | 포함 | 독립 사용자 test |

E1~E3 결과로 frame 수를 고른 뒤 나머지 실험을 진행한다. 15프레임을 기본 진리로 취급하지 않는다.

### 6.3 권장 실행 형태

현재 명령은 보완 전 기준 예시다. 구현 후 실제 옵션 이름에 맞춰 README와 함께 고정한다.

```bash
python -m cv_pipeline.split_manifest \
  ai/data/manifest.50.csv \
  ai/data/manifest.50.split.csv \
  --seed 42 --val-ratio 0.15 --test-ratio 0.15

python -m cv_pipeline.build_shards \
  --manifest ai/data/manifest.50.split.csv \
  --output-dir /data/derived/bilstm-t30 \
  --job-id 00000 \
  --label-list ai/data/target_glosses_50.txt \
  --target-frames 30

python -m cv_pipeline.train \
  --data /data/derived/bilstm-t30 \
  --output /data/runs/bilstm-t30-seed42 \
  --epochs 60 \
  --batch-size 128 \
  --lr 3e-4 \
  --hidden-size 256 \
  --num-layers 2 \
  --seed 42 \
  --bidirectional

python -m cv_pipeline.evaluate \
  --data /data/derived/bilstm-t30 \
  --checkpoint /data/runs/bilstm-t30-seed42/best.pt \
  --split test \
  --output /data/runs/bilstm-t30-seed42/test
```

`--target-frames`, `--bidirectional`, `evaluate`는 현재 코드에 없으므로 먼저 구현해야 한다.

## 7. 두 종류의 평가를 분리한다

### 7.1 Oracle clip benchmark

정확히 한 단어로 잘린 clip을 분류한다. 모델 자체의 고립 단어 분류 능력을 측정한다.

필수 지표:

- top-1 accuracy.
- macro-F1 평균±표준편차.
- 클래스별 recall.
- confusion matrix.
- signer별·angle별 macro-F1.

### 7.2 Streaming benchmark

실제 웹캠처럼 무동작, 전이, 부분 동작과 target 단어가 이어지는 영상에서 평가한다.

필수 지표:

- target event recall.
- 분당 false activation 수.
- unknown false accept rate.
- target false reject rate.
- 중복 출력 횟수.
- 검출 지연시간.
- 단어 시작/끝 위치별 오류.

Oracle clip accuracy가 높아도 streaming 성능이 낮을 수 있다. 두 점수를 하나로 합치지 않는다.

## 8. MediaPipe/OpenPose domain gap 실험

AI Hub 제공 키포인트로 학습하고 서비스에서는 MediaPipe를 쓰면 좌표 체계와 검출 오류 분포가 다르다. 같은 MP4 subset에서 두 extractor를 비교한다.

권장 최소 subset:

```text
50단어 × 3 signer × 1~2각도 = 150~300클립
```

비교 항목:

- 손별 landmark 검출률.
- left/right swap 비율.
- 좌표 jitter.
- 얼굴 landmark 유효률.
- 같은 checkpoint의 OpenPose 입력과 MediaPipe 입력 성능 차이.

실험 결과에 따라 다음 중 하나를 선택한다.

1. 공통 2D canonical 좌표로 정규화하고 혼합 학습.
2. MediaPipe로 재추출한 팀 데이터로 fine-tuning.
3. extractor별 입력 adapter 또는 normalization 분리.
4. domain gap이 너무 크면 서비스 extractor 자체를 재검토.

OpenPose와 MediaPipe 데이터를 아무 표시 없이 하나의 shard에 섞지 않는다.

## 9. 실제 SMS 데이터 수집과 fine-tuning

AI Hub 데이터는 길찾기·교통·주소와 스튜디오 환경 중심이다. SMS의 목표 표현이나 실제 카메라 환경이 다르면 별도 데이터가 필요하다.

50단어 파일럿 권장안:

- 한국수어 사용자 15~20명.
- 1인당 3개 세션.
- 단어당 세션별 3회 이상.
- 서로 다른 거리·조명·배경.
- 안경, 긴소매, 손 가림과 프레임 이탈 조건 포함.
- 학습에 쓰지 않을 5명 이상을 최종 test 전용으로 보존.
- target뿐 아니라 무동작·일반 제스처·transition도 촬영.

학습 순서:

```text
AI Hub REAL 데이터 사전학습
  → 팀 데이터 train/validation 저학습률 fine-tuning
  → 팀 독립 signer test 1회 평가
```

fine-tuning 시작 learning rate는 `1e-4` 이하에서 검토한다. test 수어자는 checkpoint 선택이나 threshold 조정에 사용하지 않는다.

## 10. 성능 수용 기준

초기 go/no-go 목표는 다음과 같이 둔다. 실제 위험도와 사용자 요구에 따라 확정한다.

| 항목 | 초기 목표 |
|---|---:|
| REAL signer-disjoint oracle macro-F1 | ≥ 0.90 |
| 클래스별 recall | 원칙적으로 ≥ 0.80 |
| unknown false accept rate | ≤ 5% |
| 각도별 macro-F1 최대 편차 | ≤ 10%p |
| 팀 웹캠 데이터 성능 하락 | AI Hub REAL test 대비 ≤ 10%p |
| seed 안정성 | 평균과 표준편차 함께 보고 |
| latency | 목표 기기의 p95 예산 이내 |

목표를 통과하지 못했을 때는 평균 accuracy만 보고 확장하지 않는다. 실패 class, signer, angle, landmark 누락, clip 길이를 교차 분석한다.

## 11. 결과 기록 형식

각 run 디렉터리에 다음을 남긴다.

```text
runs/bilstm-t30-seed42/
├─ config.json
├─ environment.json
├─ labels.json
├─ split_summary.json
├─ preprocessing_report.json
├─ history.json
├─ best.pt
├─ last.pt
└─ test/
   ├─ metrics.json
   ├─ per_class.csv
   ├─ per_signer.csv
   ├─ per_angle.csv
   ├─ confusion_matrix.csv
   ├─ confusion_matrix.png
   ├─ calibration.json
   └─ latency.json
```

최종 benchmark 표는 다음 형식을 사용한다.

| Run | Frames | Data | Macro-F1 | Accuracy | Unknown FAR | p95 latency | Params | Peak memory |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| E1 | 15 | REAL |  |  |  |  |  |  |
| E2 | 30 | REAL |  |  |  |  |  |  |
| E3 | 45 | REAL |  |  |  |  |  |  |
| E4 | 최적 | REAL+SYN train |  |  |  |  |  |  |
| E5 | 최적 | MediaPipe subset |  |  |  |  |  |  |
| E6 | 최적 | SMS fine-tuned |  |  |  |  |  |  |

## 12. 오류 분석 체크리스트

오분류마다 가능한 원인을 태깅한다.

- [ ] target 단어끼리 수형이 비슷함.
- [ ] 움직임 방향이 반대인데 혼동함.
- [ ] 손 위치는 같고 얼굴 표현만 다름.
- [ ] 왼손/오른손이 뒤바뀜.
- [ ] 손이 얼굴 또는 반대 손에 가려짐.
- [ ] 손가락 landmark가 누락됨.
- [ ] clip 앞뒤 transition을 단어로 오인식함.
- [ ] 단어 전체가 window에 들어오지 않음.
- [ ] 특정 signer 또는 angle에서만 실패함.
- [ ] OpenPose에서는 성공하고 MediaPipe에서는 실패함.
- [ ] confidence가 높지만 틀린 과신 예측임.

오류 원인별 다음 조치도 미리 정한다.

| 오류 | 우선 조치 |
|---|---|
| 부분 동작·transition 오인식 | temporal crop + background/transition 보강 |
| 장동작 손실 | frame 수 증가 또는 multi-scale temporal 입력 |
| 특정 signer 실패 | 실제 사용자 데이터 확대, signer augmentation |
| 각도 실패 | 5각도 균형, view augmentation/정규화 |
| 손가락 세부 구분 실패 | 손 중심 특징 또는 RGB hand crop branch 검토 |
| 얼굴 표현 실패 | 얼굴 상대 기하 특징과 비수지 label 검토 |
| MediaPipe에서만 실패 | extractor domain fine-tuning 또는 adapter 수정 |

## 13. TCN/ST-GCN과 비교하기 위해 동결할 것

BiLSTM benchmark가 끝나면 다음 항목은 그대로 동결한다.

- target 50개와 unknown 정의.
- train/validation/test manifest.
- signer와 `utterance_group` 분할.
- canonical landmark 및 mask.
- 선택된 frame 수.
- augmentation과 random seed 목록.
- epoch/early stopping 규칙.
- metric 계산 코드.
- latency 측정 장비와 방법.

TCN과 ST-GCN은 같은 canonical 데이터와 split을 사용하되 구조에 맞는 tensor 형태로 변환한다. ST-GCN에 `[T,529]` flatten feature를 그대로 넣지 않는다. 모델별 parameter 수는 가능한 한 ±15% 범위로 맞추고, hyperparameter 탐색 횟수도 같게 제한한다.

## 14. 작업 순서 요약

```text
1. AI Hub 최신 sample/annotation/keypoint 확보
2. 50개 target gloss + unknown 정의
3. OpenPose→canonical adapter 구현
4. 영상 overlay 및 데이터 통계 QA
5. signer + utterance group split 구현
6. target_frames와 feature metadata 파라미터화
7. macro-F1 checkpoint 및 test evaluator 구현
8. B0 10클래스 overfit gate 통과
9. E1/E2/E3로 15/30/45프레임 비교
10. 3개 seed로 정식 BiLSTM 결과 확정
11. synthetic 효과와 MediaPipe domain gap 측정
12. SMS 실사용 데이터 fine-tuning 및 독립 test
13. manifest·전처리·평가법 동결
14. 동일 조건으로 TCN/ST-GCN benchmark 진행
```

## 15. 최종 완료 조건

다음 산출물이 모두 있어야 BiLSTM benchmark가 완료된 것으로 본다.

- [ ] 확정된 50개 gloss와 선정 근거.
- [ ] unknown/background 정의 및 표본 목록.
- [ ] 검증된 OpenPose adapter와 golden test fixture.
- [ ] signer/group 누수가 없는 고정 manifest.
- [ ] 15/30/45프레임 비교 결과.
- [ ] 3-seed 평균±표준편차.
- [ ] REAL-only oracle test 결과.
- [ ] streaming test 결과.
- [ ] unknown false accept 결과.
- [ ] signer/angle/class별 분석.
- [ ] MediaPipe/OpenPose domain gap 결과.
- [ ] 목표 기기 batch=1 p50/p95 latency.
- [ ] 실패 사례 영상 또는 sample ID 목록.
- [ ] TCN/ST-GCN 비교에 재사용할 동결된 benchmark protocol.

## 최종 판단 원칙

BiLSTM의 역할은 최종 모델임을 미리 증명하는 것이 아니라 **SMS 문제의 신뢰할 수 있는 기준점**을 만드는 것이다. 높은 clip accuracy만으로 성공이라고 판단하지 않는다. 보지 못한 수어자, unknown 동작, 실제 MediaPipe 웹캠과 streaming 조건까지 통과해야 유효한 baseline이다.

이 benchmark가 완료된 뒤에야 TCN과 ST-GCN의 성능 차이를 모델 구조의 효과로 해석할 수 있다.
