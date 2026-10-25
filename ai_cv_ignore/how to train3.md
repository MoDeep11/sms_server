# SMS 수어 AI 학습 인수인계 및 전체 벤치마크 실행 계획

작성일: 2026-10-02  
대상 저장소: `/home/modeep/aaa/sms_server`  
데이터 루트: `/home/modeep/aaa/sms-data`  
현재 목표: 응급상황용 `50개 고립 수어 gloss + unknown/background` 인식  
현재 기준 모델: `BiLSTM-Attention, 2 layers, hidden=256, bidirectional=True`

이 문서는 지금까지 수행한 다운로드·선별 작업과 실제 데이터 상태를 다음 Codex가 재확인 없이 이어받을 수 있도록 정리하고, 고립 단어 BiLSTM 학습, 모델 벤치마크, MediaPipe 파인튜닝, 연속 문장 학습, 최종 성능 평가까지의 실행 순서를 정의한다.

관련 문서:

- `prompt.md`: 프로젝트 전체 인수인계 문맥.
- `how to train.md`: 2.63TB 전체 데이터에서 선택 다운로드하는 전략.
- `how many.md`: 50→300→500 gloss 확장과 문장·지수어 분리 원칙.
- `biLSTM.md`: 기존 BiLSTM benchmark 초안.
- `how to trian2.md`: 실제 AI Hub JSON을 확인한 뒤 작성한 canonical/MediaPipe 호환 개편 계획.
- `how to benchmark and make a sequence.md`: 파인튜닝 전후 benchmark와 고립/연속수어 태스크 구분.

파일명 `how to trian2.md`의 `trian` 오타는 기존 사용자가 지정한 이름이므로 임의로 삭제하거나 이름을 바꾸지 않는다.

---

## 0. 가장 중요한 결론

현재 keypoint 다운로드는 사실상 완료됐지만, **현재 저장소 코드로 바로 정식 학습을 시작하면 안 된다.** 먼저 실제 AI Hub OpenPose frame JSON을 공통 2D canonical landmark로 변환하는 adapter와 형태소 `start/end` 기반 crop을 구현해야 한다.

전체 작업 순서:

```text
데이터 무결성 복구(REAL10 5 clip)
  → AI Hub OpenPose adapter
  → MediaPipe와 공유하는 common2d canonical schema
  → 형태소 start/end 기반 수어 구간 crop
  → 18 signer의 고정 12/3/3 split
  → 15/30/45/60 frame shard
  → 10-class overfit gate
  → 50-class BiLSTM benchmark
  → unknown/background 포함 51-class benchmark
  → 동일 MP4 MediaPipe zero-shot 평가
  → 동일 조건 MediaPipe/SMS fine-tuning
  → isolated word spotting
  → 별도 문장 데이터로 CTC 연속수어 학습
```

모델 구조 비교는 AI Hub 원본 조건에서 파인튜닝 전에 먼저 수행한다. 최종 배포 모델 결정은 동일한 MediaPipe/SMS 데이터로 공정하게 파인튜닝한 뒤 다시 비교해 결정한다. 두 결과를 섞어 하나의 점수로 보고하지 않는다.

단어 모델과 문장 모델은 별도 태스크다.

```text
고립 단어: 잘린 한 구간 → gloss 1개 → CrossEntropy
연속 문장: 경계 없는 긴 영상 → gloss sequence → CTC/RNN-T/sequence decoder
```

문장 2,000개를 2,000-class softmax로 학습하지 않는다.

---

## 1. 지금까지 수행한 작업

### 1.1 AI Hub 데이터 선택

AI Hub `004.수어영상`, datasetKey `103`에서 다음 데이터를 사용했다.

- REAL/WORD Training morpheme: fileKey `39601`.
- REAL/WORD Validation morpheme: fileKey `39478`.
- REAL/WORD Training keypoint: REAL01~REAL16, fileKey `39600`, `39602`~`39616`.
- REAL/WORD Validation keypoint: REAL17~REAL18가 함께 든 fileKey `39479`.

전체 MP4, 문장(SEN), SYN, CROWD는 현재 고립 단어 정식 학습 데이터에 포함하지 않았다.

### 1.2 50개 target gloss

확정 목록:

```text
/home/modeep/aaa/sms-data/manifests/word-first-MVP.txt
```

빈 줄을 제외하면 정확히 50개다.

```text
구급차 병원 의사 간호사 환자 돕다 제발 급하다 입원 치료
가능 불가능 알다 모르다 듣다 수어 통역사 어떻게 괜찮다 방금
아프다 통증 숨차다 답답 두근거리다 쓰러지다 떨다 상처 골절 화상
찔리다 붓다 중독 당뇨병 감염병 머리 목 몸 팔 다리
눈 입 얼굴 오른쪽 왼쪽 임신 혈액형 체온 나빠지다 회복
```

### 1.3 keypoint 선택 다운로드 방식

AI Hub Shell은 단어별 다운로드를 지원하지 않고 fileKey ZIP 전체를 내려준다. 각 signer ZIP에서 target 50개에 해당하는 clip만 Python `zipfile`로 직접 선택 추출했다.

선택 도구:

```text
/home/modeep/aaa/sms-data/scripts/select_keypoints_from_zip.py
```

주의: 이 스크립트는 저장소 밖 데이터 폴더에 있고 Git으로 관리되지 않는다. 다음 Codex는 내용을 백업하거나 저장소의 재현 가능한 CLI로 옮겨야 한다. 현재 확인된 버전은 morpheme 경로가 `train`으로 고정돼 있을 수 있으므로 validation 재현에는 `--metadata-split` 또는 경로 자동 감지가 필요하다.

### 1.4 실제 데이터 디렉터리

```text
/home/modeep/aaa/sms-data/
├─ manifests/
│  ├─ word-first-MVP.txt
│  ├─ word-labels.txt
│  └─ word-label-counts.txt
├─ raw/
│  ├─ metadata/
│  │  ├─ train/morpheme/01~16/
│  │  └─ validation/morpheme/17~18/
│  └─ keypoints-selected/
│     ├─ REAL01/
│     ├─ ...
│     └─ REAL18/
├─ staging/
│  └─ keypoint-real10/.../10_real_word_keypoint.zip
└─ scripts/
   └─ select_keypoints_from_zip.py
```

keypoint clip 구조:

```text
REAL02/02/NIA_SL_WORD1102_REAL02_L/
  NIA_SL_WORD1102_REAL02_L_000000000000_keypoints.json
  NIA_SL_WORD1102_REAL02_L_000000000001_keypoints.json
  ...
```

---

## 2. 현재 데이터 검증 결과

2026-10-02 실제 파일시스템 검사값:

| 항목 | 값 |
|---|---:|
| selected keypoint 용량 | 약 10GB |
| metadata 용량 | 약 1.1GB |
| signer 디렉터리 | 18개 (`REAL01`~`REAL18`) |
| 실제 선택 clip 디렉터리 | 5,950개 |
| 예상 target clip | 5,955개 |
| frame JSON 파일 | 721,135개 |
| target gloss | 50개 |
| target과 연결된 WORD ID | 68개 |
| 클래스별 원래 annotation 수 | 85~265개 |

signer별 선택 clip:

| signer | clip 수 |
|---|---:|
| REAL01 | 335 |
| REAL02 | 330 |
| REAL03~08 | 각 335 |
| REAL09 | 265 |
| REAL10 | 330, 예상보다 5개 부족 |
| REAL11~18 | 각 335 |

REAL02의 330과 REAL09의 265는 morpheme 원본 기준 정상이다. REAL10의 330은 복구가 필요한 데이터 연결 오류다.

### 2.1 최우선 복구 항목: REAL10 WORD1536 5각도

누락 clip:

```text
NIA_SL_WORD1536_REAL10_D
NIA_SL_WORD1536_REAL10_F
NIA_SL_WORD1536_REAL10_L
NIA_SL_WORD1536_REAL10_R
NIA_SL_WORD1536_REAL10_U
```

label은 `붓다`다.

morpheme 파일과 `metaData.name`에는 잘못된 중간 `_U`가 포함돼 있다.

```text
NIA_SL_WORD1536_REAL10_U_D
NIA_SL_WORD1536_REAL10_U_F
NIA_SL_WORD1536_REAL10_U_L
NIA_SL_WORD1536_REAL10_U_R
NIA_SL_WORD1536_REAL10_U_U
```

하지만 남아 있는 ZIP 내부 keypoint 이름은 정상이다.

```text
NIA_SL_WORD1536_REAL10_D
NIA_SL_WORD1536_REAL10_F
NIA_SL_WORD1536_REAL10_L
NIA_SL_WORD1536_REAL10_R
NIA_SL_WORD1536_REAL10_U
```

남아 있는 ZIP:

```text
/home/modeep/aaa/sms-data/staging/keypoint-real10/
  004.수어영상/1.Training/라벨링데이터/REAL/WORD/
  10_real_word_keypoint.zip
```

다음 Codex는 adapter/manifest에서 morpheme 전체 stem을 신뢰하지 말고 다음 semantic field를 파싱해 canonical sample ID를 재구성해야 한다.

```text
word_id = WORD1536
signer_id = REAL10
angle = 파일명 마지막 token D/F/L/R/U
canonical sample_id = NIA_SL_{word_id}_{signer_id}_{angle}
```

5개 keypoint를 복구해 전체 clip 디렉터리가 5,955개가 된 것을 확인한 뒤 REAL10 ZIP을 삭제한다. 이 작업을 끝내기 전에는 ZIP을 지우지 않는다.

검증 목표:

```bash
find /home/modeep/aaa/sms-data/raw/keypoints-selected \
  -type d -name 'NIA_SL_WORD*_REAL??_?' | wc -l
# expected: 5955
```

### 2.2 형태소와 시간 구간 통계

target 50개 annotation에서 확인한 실제 수치:

| 통계 | target 수어 구간 | 전체 영상 |
|---|---:|---:|
| 최소 | 0.335초 | 2.234초 |
| 중앙값 | 1.334초 | 3.934초 |
| p95 | 2.49초 | 5.434초 |
| 최대 | 3.637초 | 8.334초 |

전체 영상을 그대로 15프레임으로 줄이면 neutral 구간이 target보다 길고, 반복·방향·손가락 변화를 잃는다. 형태소 JSON의 `start/end` crop은 선택 기능이 아니라 필수다.

### 2.3 중복 gloss와 WORD ID

같은 gloss가 여러 WORD ID에 연결된다. 예:

```text
돕다       WORD2388, WORD2389, WORD2390
가능       WORD1282, WORD2492, WORD2493
급하다     WORD0026, WORD1111
쓰러지다   WORD0571, WORD1229
중독       WORD1569, WORD2007
몸         WORD1253, WORD1386
눈         WORD0005, WORD1372
체온       WORD0288, WORD2573
회복       WORD0057, WORD0965
```

총 50 gloss가 68 WORD ID에 연결된다. `label`과 `word_id`를 모두 manifest와 평가 결과에 보존한다. 정면 MP4 시각 검수 전에는 자동 병합·삭제하지 않는다.

---

## 3. 현재 서버와 실행 제약

2026-10-02 확인값:

```text
CPU: Intel Core i7-7800X, 12 logical CPUs
RAM: 15GiB, available 약 11GiB
Swap: 2GiB
Disk: 228GB total, 80GB used, 137GB available
Python: 3.10.12
GPU: nvidia-smi가 NVIDIA driver와 통신하지 못함
```

이 서버에서 가능한 일:

- JSON parser/manifest 구현.
- QA와 overlay 준비.
- canonical 변환과 shard build.
- 단위 테스트.
- 작은 10-class CPU smoke/overfit.

현재 상태에서 권장하지 않는 일:

- 60 epoch × 3 seed 정식 BiLSTM benchmark.
- T15/T30/T45/T60 전체 grid.
- 여러 모델의 공정한 latency 비교.

정식 학습 전 `nvidia-smi` 문제를 해결하거나 derived shard만 12~24GB GPU 호스트로 전송한다. 원본 721,135개 JSON을 GPU 호스트로 옮길 필요는 없다.

RAM이 15GiB이므로 150만 파일 ZIP 전체를 한 번에 풀거나 모든 JSON을 메모리에 적재하지 않는다. clip 단위 streaming parse와 1~2 preprocessing worker부터 시작한다.

---

## 4. 현재 코드 상태와 바로 학습하면 안 되는 이유

핵심 경로:

```text
ai/src/cv_pipeline/
├─ canonical_json.py
├─ extract_mediapipe.py
├─ preprocess.py
├─ split_manifest.py
├─ build_shards.py
├─ dataset.py
├─ model.py
├─ train.py
├─ export.py
└─ session.py
```

### 4.1 구현된 부분

- `GlossLSTM`은 2-layer BiLSTM + temporal attention이다.
- `[B,T,F]`와 frame mask를 입력으로 받을 수 있다.
- AdamW, cosine scheduler, AMP, gradient clipping이 있다.
- NPZ shard iterable loader가 있다.
- checkpoint와 ONNX export 골격이 있다.
- MediaPipe Holistic 영상 추출 골격이 있다.

### 4.2 정식 학습 전 반드시 수정할 부분

- 실제 AI Hub frame directory parser가 없다.
- `people` object와 flat 2D/3D array를 읽지 못한다.
- 현재 `FEATURE_VERSION="mp74-v1"`은 MediaPipe 인덱스 의미다.
- AI Hub confidence와 z를 분리하지 못한다.
- AI Hub BODY_25와 MediaPipe Pose를 semantic mapping하지 않는다.
- 형태소 start/end crop이 없다.
- `target_frames`가 shard CLI로 전달되지 않아 사실상 15 고정이다.
- manifest에 word_id, angle, utterance_group, start/end가 없다.
- best checkpoint가 `val_accuracy` 기준이다.
- test evaluator, early stopping, resume, calibration, unknown 평가가 없다.
- `export.py` dummy sequence가 15프레임으로 고정돼 있다.
- `session.py`도 15-frame/5-hop과 threshold 0.60을 고정 가정한다.

현재 코드로 얻은 결과는 데이터 변환 오류와 split 누수 영향을 분리할 수 없으므로 공식 benchmark로 보고하지 않는다.

---

## 5. 공통 landmark 아키텍처

상세 내용은 `how to trian2.md`를 따르며 핵심 결정은 다음과 같다.

### 5.1 첫 feature는 common 2D

AI Hub는 2D `(x,y,confidence)`와 카메라 기반 3D를 제공한다. MediaPipe z는 AI Hub 3D와 의미·단위가 다르다.

따라서 첫 정식 버전:

```text
schema_version = canonical74-common2d-v1
primary input = x, y, landmark mask
AI Hub 3D = 보존하되 첫 공통 모델에서 제외
MediaPipe z = 보존하되 첫 공통 모델에서 제외
```

MediaPipe normalized x/y는 영상 width/height를 곱해 pixel-equivalent 좌표로 바꾼 뒤 AI Hub와 동일한 shoulder normalization을 적용한다.

### 5.2 canonical 74점

```text
left hand       21
right hand      21
eyebrows/lips   20
common body     12
total           74
```

body 12 semantic order:

```text
left_shoulder, right_shoulder,
left_elbow, right_elbow,
left_wrist, right_wrist,
left_hip, right_hip,
nose, left_eye, right_eye,
neck_or_shoulder_midpoint
```

OpenPose와 MediaPipe 숫자 인덱스를 직접 공유하지 않고 source adapter가 위 semantic 순서로 변환한다.

### 5.3 feature 구성 원칙

첫 baseline은 다음 정보를 사용한다.

- body-relative normalized xy.
- first-order velocity.
- landmark validity mask.
- 각 손의 wrist-relative/palm-scaled local xy.
- hand-to-face, hand-to-hand, shoulder angle 등 소수 geometry feature.

feature dimension은 builder가 계산해 metadata에 기록하며 문서 숫자를 하드코딩하지 않는다.

---

## 6. 구현 단계 P0: 데이터 복구·QA

### P0-1. REAL10 5 clip 복구

앞서 설명한 malformed morpheme stem을 semantic parsing으로 보정하고 WORD1536의 D/F/L/R/U를 ZIP에서 추출한다.

통과 조건:

```text
18 signer directories
5,955 clip directories
morpheme target set - keypoint sample set = empty
keypoint sample set - morpheme target set = empty
```

### P0-2. 실제 parser golden fixture

실제 JSON의 축소·비식별 fixture를 `ai/tests/fixtures`에 만든다.

검증:

- face2d = 70×3.
- pose2d = 25×3.
- hand left/right2d = 21×3.
- 3D 배열 stride=4.
- `people`가 object인 경우.
- 누락/빈 people 처리.
- frame index numeric sort.
- confidence가 z에 들어가지 않음.

### P0-3. overlay 검수

최소 10개 clip에서 다음을 포함한다.

- D/F/L/R/U.
- 한손/양손.
- 손 교차.
- 손이 얼굴을 가림.
- 얼굴 가까이에서 수행하는 수어.

확인:

- anatomical left/right.
- BODY_25 mapping.
- MediaPipe pose mapping.
- eyebrow/lip mapping.
- 형태소 start/end가 실제 동작과 일치.

overlay를 확인하지 않고 mapping을 확정하지 않는다.

---

## 7. 구현 단계 P1: manifest와 고정 split

### 7.1 manifest 필드

```text
keypoint_dir
morpheme_path
label
word_id
signer_id
angle
split
sample_id
utterance_group
source_type
feature_source
start_sec
end_sec
duration_sec
fps
schema_version
```

식별자:

```text
sample_id       = NIA_SL_WORD1102_REAL02_L
utterance_group = WORD1102_REAL02
```

같은 signer와 같은 utterance_group의 5각도는 무조건 같은 split에 둔다.

### 7.2 signer-disjoint 12/3/3

실제 데이터에는 18 signer가 있다. seed 42로 한 번 생성하고 파일로 고정할 후보 split:

```text
test:  REAL05, REAL13, REAL14
val:   REAL06, REAL08, REAL10
train: REAL01, REAL02, REAL03, REAL04, REAL07, REAL09,
       REAL11, REAL12, REAL15, REAL16, REAL17, REAL18
```

이 목록은 첫 정식 학습 전에 data coverage report를 확인한 뒤 `split-v1.json`으로 동결한다. 이후 seed 42/123/2026 모델 실험에서도 데이터 split은 변경하지 않는다.

필수 assert:

- signer 교집합 없음.
- utterance_group 교집합 없음.
- 50 class가 train/val/test 모두에 존재.
- validation/test에 synthetic 없음.
- sample_id 중복 없음.
- 모든 path 존재.
- word_id, angle, feature_source 누락 없음.

---

## 8. 구현 단계 P2: annotation crop과 shard

### 8.1 frame crop

AI Hub는 30fps다.

```text
start_frame = floor(start_sec × 30)
end_frame   = ceil(end_sec × 30)
```

기본 positive crop은 start/end에 앞뒤 3~6프레임 context를 추가한다. context 크기는 validation에서 비교한다.

한 clip에서 파생할 수 있는 데이터:

```text
oracle positive: start~end + context
partial positive: target의 70~100% 포함
transition negative: target 경계를 일부만 포함
background: start 전/end 후 neutral frame
```

### 8.2 frame 길이 실험

실제 target 중앙 길이가 약 40프레임이므로 T45가 주 후보지만 미리 확정하지 않는다.

```text
T15: 기존 코드 비교용
T30: 1초 입력
T45: 중앙 길이 보존 주 후보
T60: 긴 수어와 반복 확인
```

각 길이는 별도 derived 디렉터리를 사용한다.

```text
derived/common2d-t15/
derived/common2d-t30/
derived/common2d-t45/
derived/common2d-t60/
```

### 8.3 shard metadata

```json
{
  "schema_version": "canonical74-common2d-v1",
  "feature_version": "common2d74-v1",
  "target_frames": 45,
  "feature_dim": 0,
  "source_fps": 30,
  "split_version": "real18-signer-12-3-3-v1",
  "label_to_id": {}
}
```

실제 `feature_dim`은 builder가 기록한다. dataset loader는 모든 shard의 schema/frame/dim/label map 일치를 검사한다.

sample metadata:

```text
sample_id, utterance_group, label_id, word_id,
signer_id, angle, feature_source,
original_frame_count, cropped_frame_count,
valid_frame_ratio, left_hand_valid_ratio, right_hand_valid_ratio
```

### 8.4 QA report

shard build 후 다음을 저장한다.

- label/signer/angle/WORD ID별 sample 수.
- 수어 구간과 전체 clip 길이 분포.
- 손별 검출률.
- 양 어깨 검출률.
- 제외 sample 수와 이유.
- 좌표 범위와 비정상 jump.
- NaN/Inf.
- keypoint frame 수와 `duration×30` 차이.

유효 frame 5개 미만은 제외하되, class/split 누락이 발생하면 build를 실패시킨다.

---

## 9. BiLSTM 고립 단어 학습법

### 9.1 모델 정의

보고서 명칭:

```text
BiLSTM-Attention, 2 layers, hidden=256, bidirectional=True
```

구조:

```text
[B,T,F]
  → LayerNorm
  → 2-layer BiLSTM(hidden=256, bidirectional)
  → mask-aware temporal attention
  → dropout 0.3
  → classifier
```

고립 단어 전체 구간을 입력으로 받는 offline benchmark에서는 BiLSTM이 미래 프레임을 부정하게 보는 것이 아니다. 프레임 즉시 출력이나 causal streaming 모델과 비교할 때는 별도 task로 구분한다.

### 9.2 학습 기본값

```text
optimizer:          AdamW
learning_rate:      3e-4
weight_decay:       1e-4
loss:               CrossEntropy + label_smoothing 0.05
gradient_clip:      1.0
batch_size:         128, GPU 메모리에 따라 64/32
epochs:             최대 60
early_stopping:     val_macro_f1 patience 10
checkpoint metric:  val_macro_f1
dropout:            0.3
hidden_size:        256
num_layers:         2
seeds:              42, 123, 2026
```

class별 수가 최대 3배 차이 나므로 train에는 다음 중 하나를 고정해 사용한다.

1. gloss-balanced sampler 권장.
2. sampler 구현이 어렵다면 inverse-sqrt class weight.

validation/test는 원래 분포를 유지한다.

### 9.3 학습 augmentation

train에만 적용:

- temporal stretch/compress.
- random temporal crop.
- frame drop.
- 짧은 연속 frame dropout.
- small coordinate jitter.
- hand/face group dropout.
- 일부 손가락 point dropout.
- small scale/translation.

좌우 flip은 방향성과 anatomical handedness를 바꾸므로 기본 금지한다.

### 9.4 Gate B0: 10-class overfit

50-class 전에 실제 10개 gloss의 수백 sample로 수행한다.

통과 조건:

```text
train accuracy ≥ 95%
loss 안정적 감소
한 class로 collapse하지 않음
label/prediction 수동 표본 일치
```

실패 시 hidden size를 키우지 말고 parser, crop, mask, label mapping을 수정한다.

### 9.5 정식 BiLSTM 실험

| ID | classes | frames | 데이터 | 목적 |
|---|---:|---:|---|---|
| E0 | 10 | 30 | REAL/F | overfit gate |
| E1 | 50 | 15 | REAL/5-angle | 기존 길이 기준 |
| E2 | 50 | 30 | 동일 | 길이 비교 |
| E3 | 50 | 45 | 동일 | 주 후보 |
| E4 | 50 | 60 | 동일 | 긴 동작 확인 |
| E5 | 51 | 최적 | REAL + unknown/background | 서비스 기준 |
| E6 | 51 | 최적 | group-aware feature | 표현 개선 |
| E7 | 51 | 최적 | MediaPipe/SMS fine-tune | 배포 후보 |

E1~E4는 같은 split과 seed를 사용하고 frame 길이만 바꾼다. 최적 frame 길이를 고른 뒤 unknown과 architecture를 비교한다.

---

## 10. unknown/background와 word spotting

50-class closed-set 모델은 어떤 입력에도 50개 중 하나를 내므로 서비스에 사용할 수 없다.

### 10.1 현재 target clip에서 생성

- start 이전 neutral.
- end 이후 neutral.
- target이 절반 이하만 보이는 crop.
- 시작/종료 transition.
- landmark group이 오래 사라진 window.

### 10.2 AI Hub 비대상 단어

2,950개 전체를 하나의 unknown으로 넣지 않는다. 초기에는 target train sample의 20~30%를 층화 추출한다.

- target과 유사한 손 모양/위치.
- 의료와 비슷하지만 50개 밖인 단어.
- 첫 모델이 높은 confidence로 오인식한 hard negative.

현재 선택 keypoint에는 target만 있으므로 비대상 unknown은 아직 없다. 필요성이 확인되면 fileKey ZIP을 재다운로드해 작은 목록만 선택 추출한다.

### 10.3 실제 웹캠 background

- 무동작.
- 얼굴/머리 만지기.
- 옷 정리.
- 일반 제스처.
- 손 프레임 이탈.
- 카메라 접근/이탈.
- 여러 사람 등장.

51-class 모델의 softmax threshold는 validation에서 결정한다. 현재 `session.py`의 0.60을 고정 진리로 사용하지 않는다.

word spotting 평가:

- target event recall.
- 분당 false activation.
- 중복 출력 수.
- 검출 지연.
- partial-window 오인식률.

---

## 11. BiLSTM 성능 평가

### 11.1 독립 test evaluator

best checkpoint를 test split에서 정확히 한 번 평가한다.

필수 출력:

```text
loss
top-1 accuracy
macro precision/recall/F1
per-class metrics
confusion matrix
per-signer macro-F1
per-angle macro-F1
per-WORD-ID metrics
confidence histogram
expected calibration error
unknown FAR
target FRR
batch=1 p50/p95 latency
peak memory
```

3개 seed의 평균±표준편차를 보고한다. 가장 좋은 seed 하나만 보고하지 않는다.

### 11.2 초기 수용 기준

```text
REAL signer-disjoint oracle macro-F1 ≥ 0.90
class recall 원칙적으로 ≥ 0.80
unknown false accept rate ≤ 5%
angle별 macro-F1 최대 편차 ≤ 10%p
실제 웹캠 성능 하락 ≤ AI Hub REAL test 대비 10%p
```

이는 보장치가 아니라 초기 go/no-go 기준이다. 응급 서비스의 위험도와 사용자 시험을 통해 강화해야 한다.

### 11.3 결과 디렉터리

```text
runs/bilstm-common2d-t45-seed42/
├─ config.json
├─ environment.json
├─ labels.json
├─ split.json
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
   ├─ per_word_id.csv
   ├─ confusion_matrix.csv
   ├─ confusion_matrix.png
   ├─ calibration.json
   └─ latency.json
```

---

## 12. 모델 벤치마킹과 파인튜닝 시점

### 12.1 파인튜닝 전 benchmark

BiLSTM, residual TCN, ST-GCN을 다음 조건으로 비교한다.

- 동일한 50/51 labels.
- 동일한 manifest와 split.
- 동일한 canonical common2d.
- 동일한 target frames.
- 동일한 augmentation.
- 동일한 seed와 early stopping budget.
- 동일한 metric code.

이 단계는 구조 자체의 AI Hub 성능을 비교한다.

### 12.2 MediaPipe zero-shot

같은 MP4 150~300개를 AI Hub keypoint와 MediaPipe로 각각 처리한다. 학습하지 않고 같은 checkpoint로 두 feature source를 평가한다.

측정:

- 손별 detection rate.
- left/right swap.
- point jitter.
- canonical trajectory distance.
- source별 macro-F1 차이.

### 12.3 동일 조건 파인튜닝 후 benchmark

각 모델을 같은 MediaPipe/SMS train/validation 데이터와 같은 budget으로 파인튜닝한다. 파인튜닝 후 순위가 바뀔 수 있으므로 최종 배포 결정은 이 결과와 streaming 결과를 함께 본다.

최종 표:

| Model | AI Hub F1 | MP zero-shot F1 | fine-tuned F1 | Unknown FAR | streaming false/min | p95 latency |
|---|---:|---:|---:|---:|---:|---:|
| BiLSTM | | | | | | |
| TCN | | | | | | |
| ST-GCN | | | | | | |

---

## 13. MediaPipe/SMS 파인튜닝 방법

### 13.1 동일 canonical 사용

```text
AI Hub adapter ─┐
                ├─ CanonicalSequence ─ shared preprocess ─ model
MediaPipe adapter┘
```

학습과 실시간 서비스가 전처리 코드를 복사해 따로 유지하지 않도록 한다. checkpoint/ONNX에 schema version, frame 수, feature dimension, normalization을 포함한다.

### 13.2 데이터 분할

실제 SMS 데이터는 사람 단위로 분리한다.

권장 50단어 파일럿:

- 한국수어 사용자 15~20명.
- 1인당 3개 session.
- 단어당 session별 3회 이상.
- 거리·조명·배경 다양화.
- 안경, 긴소매, 가림, 프레임 이탈 포함.
- 학습에 쓰지 않는 최소 5명을 최종 test로 보존.

카메라·장소·session 파생 sample이 split을 넘지 않도록 group ID를 둔다.

### 13.3 학습 순서

```text
AI Hub pretrain checkpoint
  → MediaPipe/SMS train으로 lr≤1e-4 fine-tune
  → SMS validation으로 checkpoint/threshold 결정
  → 독립 SMS signer test 1회
```

초기에는 classifier head와 마지막 temporal layer만 3~5 epoch 학습한 뒤 전체 encoder를 낮은 learning rate로 unfreeze하는 방법을 비교할 수 있다.

catastrophic forgetting을 막기 위해 AI Hub와 SMS batch를 혼합하거나 AI Hub replay를 유지한다. 예:

```text
SMS : AI Hub = 1:1 또는 1:2
```

비율은 validation에서 정하고 모든 모델에 동일하게 적용한다.

### 13.4 파인튜닝 평가

반드시 세 점수를 분리한다.

```text
AI Hub test before fine-tune
AI Hub test after fine-tune
SMS independent test after fine-tune
```

SMS 성능이 올랐지만 AI Hub가 크게 무너지면 domain overfit을 의심한다.

---

## 14. 문장 학습은 별도 태스크

### 14.1 현재 문장 데이터 상태

현재 다운로드 완료 데이터는 REAL/WORD 50개 target keypoint다. REAL/SEN keypoint와 응급 문장 영상은 현재 학습 데이터 루트에 준비되지 않았다.

따라서 현재 데이터만으로 자연스러운 문장 인식기를 학습할 수 없다. 단어 clip을 이어 붙여 만든 synthetic sequence는 코드 smoke test에는 쓸 수 있지만 실제 coarticulation 성능을 증명하지 못한다.

### 14.2 단어 사이에 항상 공백이 있지 않음

자연 수어에서는 다음이 발생한다.

- 앞 수어의 종료 자세가 다음 수어 시작으로 이어짐.
- 두 수어 사이 movement epenthesis.
- hold 삭제와 동화.
- 양손의 비동기 전환.
- 얼굴·머리·몸의 비수지 표현이 여러 gloss에 걸쳐 지속.

pause, hold, final lengthening, head/face cue가 경계를 도울 수 있지만 모든 단어 사이의 의무적인 띄어쓰기가 아니다. isolated classifier의 sliding window만으로 자연 문장을 안정적으로 분절한다고 가정하지 않는다.

### 14.3 잘못된 문장 학습

```text
문장 영상 → 2,000개 sentence ID 중 하나
```

이 방식은 정해진 문장을 암기하고 새로운 단어 조합을 읽지 못하므로 금지한다.

### 14.4 권장 연속수어 모델

```text
frame/canonical features
  → pretrained temporal encoder
  → per-frame gloss logits + blank
  → CTC decoding
  → gloss sequence
  → 별도 gloss-to-Korean translation
```

offline 문장 인식 baseline은 BiLSTM-CTC를 사용할 수 있다. 실시간 causal 요구가 확정되면 unidirectional LSTM, causal TCN 또는 RNN-T를 비교한다.

isolated classifier head는 버리고, common2d group encoder와 temporal encoder 가중치를 초기값으로 재사용한다.

### 14.5 문장 데이터 준비

AI Hub 문장 데이터 사용 전 확인:

- sentence annotation이 gloss sequence를 제공하는가.
- gloss spelling이 word-first vocabulary와 일치하는가.
- start/end 또는 형태소 정렬 품질.
- signer와 angle.
- 50/500 gloss vocabulary coverage.
- 길찾기·교통 도메인이 응급 표현에 얼마나 맞는가.

응급 문장은 실제 한국수어 전문가와 별도로 수집하는 것이 우선이다.

파일럿 권장:

```text
50 gloss를 활용한 100~300개의 자연스러운 응급 utterance 유형
15~20 signer
여러 session과 반복
gloss sequence annotation
선택적으로 gloss boundary annotation
비수지 표현 annotation
```

utterance를 문장 class로 취급하지 않는다. 동일 gloss 조합과 새로운 조합을 모두 평가할 수 있게 template/composition split을 별도로 둔다.

### 14.6 문장 split

두 평가를 분리한다.

1. unseen signer: 문장은 보았지만 사람은 보지 못함.
2. unseen composition: 학습에 없던 gloss 조합.

동일 signer가 train/val/test에 나타나지 않게 한다. 거의 같은 문장 변형은 `utterance_group`으로 묶는다.

### 14.7 문장 학습 지표

```text
Gloss WER = (substitution + deletion + insertion) / reference gloss count
substitution rate
deletion rate
insertion rate
boundary F1, boundary annotation이 있을 때
end-to-end latency
```

한국어 생성기를 붙인 뒤에는 chrF/BLEU를 보조로 사용하되, 응급 의미 보존과 농인/통역사 사람 평가를 우선한다. gloss 인식 오류와 번역 오류를 분리해 보고한다.

---

## 15. 단계별 제품 로드맵

### M1 — 고립 단어

```text
입력: 버튼 또는 정확히 잘린 한 단어
출력: 50 gloss + reject
평가: macro-F1, unknown FAR, signer/angle robustness
```

### M1.5 — target word spotting

```text
입력: 긴 영상
출력: 50개 target event
평가: event recall, false activation/min, latency
```

### M2 — 제한된 응급 연속수어

```text
입력: 자연스러운 짧은 응급 수어 문장
출력: 50-gloss sequence
모델: pretrained encoder + CTC
평가: gloss WER
```

### M3 — 확대 연속수어

```text
500 gloss + 조건을 통과한 1,000개 이상 문장
CTC/Transformer/RNN-T 비교
gloss-to-Korean 모듈 연결
```

### M4 — 지문자/지숫자

CROWD 800/200 항목을 현재 50-class 모델에 합치지 않는다. primitive character/number sequence를 위한 손 중심 CTC branch로 별도 설계한다.

---

## 16. 목표 CLI

아래는 구현 후 목표 형태이며 현재 코드에는 아직 없는 옵션이 포함된다.

```bash
python -m cv_pipeline.build_manifest \
  --morpheme-root /home/modeep/aaa/sms-data/raw/metadata \
  --keypoint-root /home/modeep/aaa/sms-data/raw/keypoints-selected \
  --labels /home/modeep/aaa/sms-data/manifests/word-first-MVP.txt \
  --output /home/modeep/aaa/sms-data/manifests/real50.csv

python -m cv_pipeline.split_manifest \
  /home/modeep/aaa/sms-data/manifests/real50.csv \
  /home/modeep/aaa/sms-data/manifests/real50.split.csv \
  --train-signers 12 --val-signers 3 --test-signers 3 --seed 42 \
  --split-output /home/modeep/aaa/sms-data/manifests/split-v1.json

python -m cv_pipeline.build_shards \
  --manifest /home/modeep/aaa/sms-data/manifests/real50.split.csv \
  --output-dir /home/modeep/aaa/sms-data/derived/common2d-t45 \
  --label-list /home/modeep/aaa/sms-data/manifests/word-first-MVP.txt \
  --target-frames 45 \
  --schema-version canonical74-common2d-v1 \
  --workers 2

python -m cv_pipeline.train \
  --data /home/modeep/aaa/sms-data/derived/common2d-t45 \
  --output /home/modeep/aaa/sms-data/runs/bilstm-t45-seed42 \
  --epochs 60 --batch-size 128 --lr 3e-4 \
  --hidden-size 256 --num-layers 2 --bidirectional \
  --early-stopping 10 --checkpoint-metric val_macro_f1 \
  --seed 42

python -m cv_pipeline.evaluate \
  --data /home/modeep/aaa/sms-data/derived/common2d-t45 \
  --checkpoint /home/modeep/aaa/sms-data/runs/bilstm-t45-seed42/best.pt \
  --split test \
  --output /home/modeep/aaa/sms-data/runs/bilstm-t45-seed42/test
```

문장 목표 CLI:

```bash
python -m cv_pipeline.train_ctc \
  --data /home/modeep/aaa/sms-data/derived/sentence-common2d \
  --encoder-checkpoint /home/modeep/aaa/sms-data/runs/bilstm-t45-seed42/best.pt \
  --output /home/modeep/aaa/sms-data/runs/ctc-emergency-seed42 \
  --seed 42

python -m cv_pipeline.evaluate_ctc \
  --data /home/modeep/aaa/sms-data/derived/sentence-common2d \
  --checkpoint /home/modeep/aaa/sms-data/runs/ctc-emergency-seed42/best.pt \
  --split test
```

---

## 17. 테스트 계획

### Unit tests

- flat array stride parsing.
- BODY_25 semantic mapping.
- Face70 semantic mapping.
- MediaPipe semantic mapping.
- confidence와 mask.
- numeric frame sort.
- malformed REAL10 sample ID normalization.
- start/end frame crop.
- target_frames 15/30/45/60.
- shard metadata mismatch failure.
- signer/group leakage failure.
- macro-F1 calculation.
- checkpoint resume.
- CTC blank/repeat decoding.

### Integration tests

- 실제 REAL02 clip 하나 → canonical → shard → model forward.
- 10-class small manifest → overfit 95%.
- checkpoint → ONNX → PyTorch logits 근접.
- 같은 MP4의 AI Hub/MediaPipe common2d 생성.
- streaming neutral → target → neutral 시나리오.

### Data assertions

```text
target labels = 50
WORD IDs = 68
signers = 18
clip directories = 5955, REAL10 복구 후
split overlap = 0
NaN/Inf = 0
every class exists in train/val/test
```

---

## 18. 다음 Codex의 우선 작업 순서

1. 이 문서, `prompt.md`, `how to trian2.md`, 실제 keypoint 샘플을 읽는다.
2. dirty/untracked 파일을 삭제·reset하지 않는다.
3. REAL10 WORD1536 5각도 naming mismatch를 golden test로 만들고 keypoint를 복구한다.
4. `canonical_schema.py`와 `aihub_openpose_adapter.py`를 구현한다.
5. 실제 10개 clip overlay를 생성해 left/right, body, face mapping을 검증한다.
6. `build_manifest.py`를 구현해 5,955개 sample과 68 WORD ID를 재현한다.
7. 12/3/3 signer split과 leakage assert를 구현하고 split을 동결한다.
8. start/end crop과 target_frames를 구현한다.
9. shard metadata validation과 QA report를 구현한다.
10. 10-class overfit gate를 통과한다.
11. macro-F1 checkpoint, early stopping, resume, evaluator를 구현한다.
12. GPU 환경에서 T15/T30/T45/T60, 3-seed BiLSTM benchmark를 수행한다.
13. unknown/background와 word spotting 평가를 추가한다.
14. 동일 MP4 MediaPipe A/B와 SMS fine-tuning을 수행한다.
15. 별도 문장 데이터가 준비된 뒤 CTC 연속수어 branch를 구현한다.

---

## 19. 완료 정의

### 고립 단어 benchmark 완료

- [ ] REAL10 누락 5개 복구, 총 5,955 clip.
- [ ] 검증된 AI Hub→canonical adapter.
- [ ] 검증된 MediaPipe→canonical adapter.
- [ ] signer/group 누수 없는 고정 split.
- [ ] annotation start/end crop.
- [ ] T15/T30/T45/T60 비교.
- [ ] 3-seed 평균±표준편차.
- [ ] REAL-only independent test.
- [ ] unknown FAR/target FRR.
- [ ] class/signer/angle/WORD ID 분석.
- [ ] MediaPipe zero-shot domain gap.
- [ ] 동일 조건 fine-tuning 결과.
- [ ] streaming false activation과 latency.
- [ ] ONNX export 및 전처리 일치.

### 문장 benchmark 완료

- [ ] 응급 문장의 gloss sequence annotation.
- [ ] signer-disjoint 및 unseen-composition split.
- [ ] isolated encoder transfer baseline.
- [ ] CTC blank/repeat decoding.
- [ ] gloss WER와 S/D/I 보고.
- [ ] boundary/latency 평가.
- [ ] gloss 인식과 한국어 생성 오류 분리.
- [ ] 실제 농인 사용자 및 수어 전문가 평가.

---

## 20. 최종 원칙

- 데이터 파서와 split이 검증되기 전에 모델 크기를 키우지 않는다.
- AI Hub 3D와 MediaPipe z를 같은 좌표처럼 섞지 않는다.
- `label`만 남기지 말고 WORD ID를 보존한다.
- clip accuracy 하나로 서비스 가능성을 선언하지 않는다.
- 파인튜닝 전 benchmark와 파인튜닝 후 deployment benchmark를 모두 남긴다.
- isolated word와 continuous sentence의 점수를 직접 비교하지 않는다.
- 문장은 sentence ID 분류가 아니라 gloss sequence 인식으로 학습한다.
- test signer를 checkpoint, threshold, frame 길이 결정에 사용하지 않는다.
- 자연스러운 한국수어와 응급 의미의 적합성은 농인 연구자/수어 통역사 검토 없이 확정하지 않는다.

신뢰할 수 있는 순서는 다음과 같다.

```text
데이터 무결성
  → landmark 의미 정합성
  → 시간 구간 정합성
  → 누수 없는 평가
  → BiLSTM baseline
  → unknown/streaming
  → MediaPipe fine-tuning
  → 모델 비교
  → 연속수어 CTC
  → 한국어 생성
```
