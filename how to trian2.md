# AI Hub keypoint 기반 학습 파이프라인 개편 계획

작성일: 2026-10-01  
대상 데이터: AI Hub `004.수어영상` REAL/WORD 50개 응급상황 gloss  
대상 코드: `ai/src/cv_pipeline`  
목표: AI Hub keypoint로 학습하고 MediaPipe 웹캠 입력으로 서비스 가능한 `50 gloss + unknown/background` 모델 구축

## 0. 결론

현재 코드는 MediaPipe landmark 배열을 전제로 만든 74점 전처리와 BiLSTM 학습 골격은 갖고 있지만, 내려받은 AI Hub keypoint를 그대로 학습에 사용할 수 없다. 가장 큰 원인은 다음 네 가지다.

1. AI Hub의 OpenPose 계열 landmark 의미와 MediaPipe landmark 인덱스가 다르다.
2. AI Hub 3D와 MediaPipe z는 좌표계와 단위가 달라 직접 혼합할 수 없다.
3. 형태소 JSON의 `start/end`를 사용하지 않으면 전체 2~8초 클립의 무동작 구간까지 단어 입력으로 학습한다.
4. 현재 15프레임 고정, validation accuracy checkpoint, signer-only manifest만으로는 신뢰할 수 있는 성능 비교와 서비스 전이를 검증할 수 없다.

1차 정식 모델은 두 extractor에서 공통으로 만들 수 있는 **2D 의미 기반 canonical skeleton**을 사용한다.

```text
AI Hub frame JSON                    MediaPipe webcam/video
  OpenPose 2D + confidence             MediaPipe normalized xy + presence
            │                                      │
            └──── source-specific adapter ─────────┘
                              │
                 canonical74-common2d-v1
               xy + confidence + validity mask
                              │
          동일한 중심·크기·손 로컬 좌표·시간 전처리
                              │
            group-aware BiLSTM-Attention baseline
                              │
          50 gloss + unknown/background + reject
```

AI Hub가 제공하는 카메라 기반 3D는 버리지 않고 원본/중간 산출물에 보존하되, 첫 공통 모델의 입력에는 넣지 않는다. 2D baseline과 MediaPipe 전이 성능이 확립된 뒤 `aihub3d-v1`, `mediapipe3d-v1`을 분리된 실험으로 비교한다.

## 1. 실제 데이터에서 확인된 사실

### 1.1 선정 데이터 규모

`/home/modeep/aaa/sms-data/manifests/word-first-MVP.txt`의 실제 라벨을 형태소 JSON 전체와 대조한 결과는 다음과 같다.

| 항목 | 확인값 |
|---|---:|
| target gloss | 50 |
| target과 연결된 WORD ID | 68 |
| 전체 target clip | 5,955 |
| REAL signer | 18명 (`REAL01`~`REAL18`) |
| 한 clip의 각도 | D/F/L/R/U |
| 클래스별 clip 수 | 85~265 |
| 수어 구간 길이 | 최소 0.335초 / 중앙값 1.334초 / p95 2.49초 / 최대 3.637초 |
| 전체 영상 길이 | 최소 2.234초 / 중앙값 3.934초 / p95 5.434초 / 최대 8.334초 |

같은 gloss가 여러 WORD ID에 연결된 사례가 있다.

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

이들은 동일 의미의 수어 변이형일 수도 있고, 동형 라벨 또는 구축 과정의 중복일 수도 있다. `label`만 저장하지 말고 `word_id`를 manifest와 평가 결과에 반드시 보존한다. 각 WORD ID의 정면 샘플을 시각 검수하기 전에는 자동 병합이나 삭제를 하지 않는다.

### 1.2 실제 keypoint JSON 형식

각 clip은 프레임별 JSON 디렉터리로 제공된다.

```text
NIA_SL_WORD1102_REAL02_L/
  NIA_SL_WORD1102_REAL02_L_000000000000_keypoints.json
  NIA_SL_WORD1102_REAL02_L_000000000001_keypoints.json
  ...
```

프레임 JSON의 핵심 구조는 다음과 같다.

```text
version: 1.3
people: object
  face_keypoints_2d:       70 × (x,y,confidence)
  pose_keypoints_2d:       25 × (x,y,confidence)
  hand_left_keypoints_2d:  21 × (x,y,confidence)
  hand_right_keypoints_2d: 21 × (x,y,confidence)
  face_keypoints_3d:       70 × (x,y,z,confidence)
  pose_keypoints_3d:       25 × (x,y,z,confidence)
  hand_left_keypoints_3d:  21 × (x,y,z,confidence)
  hand_right_keypoints_3d: 21 × (x,y,z,confidence)
camparam:
  Intrinsics
  CameraMatrix
  Distortion
```

주의할 점:

- 현재 샘플의 `people`은 list가 아니라 object다.
- 2D 배열 stride는 3이고, 3D 배열 stride는 4다.
- 2D confidence를 z로 사용하면 안 된다.
- AI Hub 3D는 카메라 보정 기반 좌표이고 MediaPipe z는 동일한 물리 좌표가 아니다.
- 파일명의 12자리 frame index로 정렬해야 한다. 문자열 정렬만 우연히 맞는 것에 의존하지 않는다.

### 1.3 형태소 annotation을 이용한 시간 crop

형태소 JSON은 다음 정보를 제공한다.

```json
{
  "metaData": {
    "name": "NIA_SL_WORD0001_REAL01_D.mp4",
    "duration": 4.867
  },
  "data": [{
    "start": 1.743,
    "end": 3.103,
    "attributes": [{"name": "고민"}]
  }]
}
```

따라서 target 입력은 전체 clip이 아니라 우선 다음 구간으로 만들어야 한다.

```text
start_frame = floor(start_seconds × 30)
end_frame   = ceil(end_seconds × 30)
positive    = [start_frame - context, end_frame + context]
```

기본 context 후보는 앞뒤 각각 3~6프레임(0.1~0.2초)이며, 고정값으로 확정하지 않고 validation ablation으로 선택한다. start 이전과 end 이후 프레임은 background/transition 생성에 활용한다.

## 2. 현재 코드의 핵심 문제

### 2.1 `preprocess.py`

현재 `FEATURE_VERSION = "mp74-v1"`은 MediaPipe 인덱스를 canonical 정의처럼 사용한다.

- 얼굴 인덱스가 MediaPipe Face Mesh 전용이다.
- `UPPER_POSE = range(11, 23)`은 MediaPipe Pose 전용이다.
- OpenPose BODY_25를 여기에 넣으면 관절 의미가 달라진다.
- z와 confidence의 의미가 분리되지 않는다.
- `target_frames=15` 기본값이 `build_shards.py`에서 CLI로 노출되지 않는다.
- 손 모양을 위한 wrist-relative 좌표가 없고 전신 정규화 좌표만 사용한다.

### 2.2 `canonical_json.py`

현재 자체 중간 포맷만 읽고, 실제 AI Hub 프레임 디렉터리를 읽지 못한다.

```json
{"frames": [{"left_hand": [], "right_hand": [], "face": [], "pose": []}]}
```

실제 데이터의 flat array, frame directory, `people` object, 빈 frame, confidence, 2D/3D를 처리하는 adapter가 필요하다.

### 2.3 `build_shards.py`

- `aihub_keypoint_dir` source type이 없다.
- 형태소 start/end crop을 하지 않는다.
- angle, word_id, utterance_group, feature_source가 shard에 없다.
- feature version 외에 frame 수와 feature dimension을 검증하지 않는다.
- 실패를 기록하지만 실패율과 클래스 누락에 따른 build 중단 기준이 없다.

### 2.4 `split_manifest.py`

- signer만 분리하며 실제 18명 데이터에 대한 고정 protocol이 없다.
- 같은 `WORD ID + signer`의 5각도를 명시적 utterance group으로 검증하지 않는다.
- 같은 gloss의 여러 WORD ID 분포가 split별로 유지되는지 확인하지 않는다.
- 원래 AI Hub Training/Validation 구분이 signer-disjoint 평가를 보장한다고 가정할 수 없다.

### 2.5 `dataset.py`, `train.py`

- 모든 shard의 schema 일치 검사가 없다.
- best checkpoint가 `val_accuracy` 기준이다.
- early stopping과 완전한 resume이 없다.
- class imbalance와 다중 WORD ID로 인해 일부 gloss가 2~3배 더 많이 학습된다.
- 별도 test evaluator와 class/signer/angle/WORD ID별 오류 분석이 없다.
- unknown false accept와 streaming 평가는 없다.

### 2.6 학습과 서비스 입력 불일치

학습은 clip 전체를 고정 길이로 축약하지만 서비스는 sliding window를 사용한다. 현재 상태에서는 시작 자세, 부분 수어, 종료 transition도 무조건 50개 중 하나로 예측할 가능성이 높다.

## 3. 목표 canonical schema

### 3.1 좌표 정책

첫 정식 feature version은 다음과 같이 정의한다.

```text
canonical schema: canonical74-common2d-v1
primary axes:     image-plane x, y
z:                공통 모델에는 사용하지 않음
confidence:       별도 배열로 보존
validity mask:    confidence/presence에서 별도 생성
left/right:       촬영 화면 기준이 아니라 수어자의 해부학적 좌/우
```

AI Hub x/y는 pixel 좌표를 유지한다. MediaPipe x/y는 영상 폭·높이를 곱해 pixel-equivalent 좌표로 바꾼다. 이후 두 source 모두 같은 shoulder-centered normalization을 적용한다. MediaPipe normalized x와 y를 그대로 사용하면 화면 종횡비 때문에 AI Hub pixel 좌표와 축 비율이 달라질 수 있으므로 금지한다.

### 3.2 74점 의미 순서

74점 수를 유지하되 landmark 의미를 extractor 독립적으로 다시 정의한다.

| canonical index | 구성 | 개수 |
|---:|---|---:|
| 0~20 | anatomical left hand | 21 |
| 21~41 | anatomical right hand | 21 |
| 42~61 | eyebrows 8 + outer lips 12 | 20 |
| 62~73 | common body anchors | 12 |

body 12점 순서는 다음으로 고정한다.

```text
0 left_shoulder
1 right_shoulder
2 left_elbow
3 right_elbow
4 left_wrist
5 right_wrist
6 left_hip
7 right_hip
8 nose
9 left_eye
10 right_eye
11 neck_or_shoulder_midpoint
```

AI Hub BODY_25 후보 매핑:

```text
left shoulder=5, right shoulder=2
left elbow=6,    right elbow=3
left wrist=7,    right wrist=4
left hip=12,     right hip=9
nose=0, left eye=16, right eye=15, neck=1
```

MediaPipe Pose 후보 매핑:

```text
left shoulder=11, right shoulder=12
left elbow=13,    right elbow=14
left wrist=15,    right wrist=16
left hip=23,      right hip=24
nose=0, left eye=2, right eye=5
neck=양 어깨 중점
```

이 매핑은 코드에 넣기 전에 AI Hub 정면·좌·우 영상 overlay와 MediaPipe overlay로 검증한다. 특히 AI Hub `hand_left`, `hand_right`가 인물 기준인지 화면 기준인지 5각도 모두 확인한다.

### 3.3 얼굴 20점

얼굴은 인덱스 숫자를 공유하려 하지 말고 semantic name을 먼저 정의한다.

```text
left_brow_outer / left_brow_mid_outer / left_brow_mid_inner / left_brow_inner
right_brow_inner / right_brow_mid_inner / right_brow_mid_outer / right_brow_outer
mouth_left / upper_left_outer / upper_mid_left / upper_mid_right / upper_right_outer
mouth_right / lower_right_outer / lower_mid_right / lower_mid_left / lower_left_outer
upper_lip_center / lower_lip_center
```

AI Hub Face70에서는 eyebrow 17~26과 outer mouth 48~59를 의미에 맞게 선택한다. MediaPipe에서는 현재 후보 인덱스를 출발점으로 사용하되, canonical semantic 순서와 동일한지 overlay로 확정한다.

```text
MediaPipe eyebrow 후보: 70,63,105,66,296,334,293,300
MediaPipe lip 후보:     61,146,91,181,17,405,321,375,291,308,324,78
```

### 3.4 canonical frame 자료구조

adapter 출력은 모델 feature가 아니라 extractor-neutral landmark여야 한다.

```text
xy:               float32 [T,74,2]
confidence:       float32 [T,74]
landmark_mask:    float32 [T,74]
frame_index:      int64   [T]
timestamp_sec:    float32 [T]
source:           aihub_openpose | mediapipe
schema_version:   canonical74-common2d-v1
```

AI Hub 3D와 MediaPipe z는 선택적으로 별도 key에 저장한다.

```text
source_xyz:       optional [T,74,3]
source_3d_type:   aihub_camera3d | mediapipe_relative3d
```

서로 다른 `source_3d_type`을 공통 feature에 조용히 섞지 않는다.

## 4. 공통 전처리 설계

### 4.1 결측 처리

- confidence가 threshold 미만이면 mask=0.
- 손 또는 얼굴 group 전체가 사라진 frame을 별도 QA 항목으로 기록.
- 짧은 내부 결측은 선형 보간 후보, 긴 결측은 0 + mask 유지.
- leading/trailing 결측을 무조건 forward-fill하지 않는다.
- 원본 mask는 보간 이후에도 1로 바꾸지 않는다.

threshold는 AI Hub와 MediaPipe에서 따로 측정하되 최종 mask 의미는 동일하게 만든다. AI Hub confidence가 대부분 1이라면 confidence 자체를 모델 feature로 넣을 때 source 식별 신호가 될 수 있으므로, 첫 baseline은 mask를 주로 사용하고 raw confidence는 QA용으로 보존한다.

### 4.2 공간 정규화

공통 정규화 순서:

1. 유효한 양 어깨 중점을 원점으로 이동.
2. 양 어깨 거리를 scale로 사용.
3. 한쪽 어깨가 없으면 최근 유효 scale/center를 제한적으로 사용.
4. 손 global 좌표는 body-relative 좌표로 유지.
5. 손 모양용으로 각 손을 wrist 원점, palm 크기 기준으로 별도 정규화.
6. shoulder angle, hand-to-face 거리 등 필요한 global 관계는 별도 geometry feature로 유지.

손을 wrist-relative로만 바꾸면 얼굴이나 몸에 대한 손 위치를 잃고, body-relative 좌표만 사용하면 손가락 모양이 작게 표현된다. 두 표현을 함께 사용한다.

### 4.3 시간 crop과 길이

형태소 start/end를 사용해 oracle positive를 만든다. 전체 clip과 target crop을 모두 metadata에 기록한다.

```text
oracle crop:       start~end + 작은 context
partial positive:  target의 70~100%를 포함하는 random crop
transition:        target 경계 일부만 포함
background:        start 이전, end 이후 neutral 구간
```

실제 target 구간 중앙값이 1.334초이고 p95가 2.49초이므로 15프레임은 기본값으로 너무 짧다. 다음 길이를 동일 split에서 비교한다.

| 실험 | target frames | 목적 |
|---|---:|---|
| T15 | 15 | 기존 코드 비교 기준 |
| T30 | 30 | 약 1초 표현 |
| T45 | 45 | 중앙 길이 보존 주 후보 |
| T60 | 60 | 긴 동작과 반복 표현 확인 |

고정 길이 export가 필요하면 시간축 interpolation을 사용하되 mask와 confidence는 nearest-neighbor로 맞춘다. 장기적으로는 padding + packed sequence 또는 mask-aware temporal model도 비교한다.

### 4.4 augmentation

MediaPipe 서비스 환경을 모사하는 augmentation을 train에만 적용한다.

- time stretch/compress
- frame drop 및 짧은 연속 frame 누락
- point jitter
- 손 group 또는 일부 손가락 landmark dropout
- 얼굴 landmark dropout
- scale/translation의 작은 변화
- 시작/종료 temporal crop
- 좌우 손 교차·가림을 모사한 confidence/mask 저하

좌우 flip은 방향성 gloss와 anatomical handedness를 바꾸므로 기본 금지한다. flip-safe label 목록을 수어 전문가가 승인한 경우에만 label별로 적용한다.

## 5. 데이터 manifest와 split

### 5.1 manifest schema

최소 필드:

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

권장 식별자:

```text
sample_id       = NIA_SL_WORD1102_REAL02_L
utterance_group = WORD1102_REAL02
```

같은 `utterance_group`의 D/F/L/R/U는 반드시 같은 split에 있어야 한다.

### 5.2 실제 18 signer split

문서상 20명과 달리 현재 REAL/WORD morpheme에는 `REAL01~REAL18`의 18명이 확인됐다. 따라서 기존 14/3/3이 아니라 다음을 기본 protocol로 사용한다.

```text
12 train / 3 validation / 3 test
```

split은 seed 42로 한 번 생성해 파일로 고정하고, 모델 seed 42/123/2026 실험에서 split을 다시 섞지 않는다. test signer는 threshold, frame 길이, 모델 선택에 사용하지 않는다.

split 생성 시 검증:

- signer 교집합 없음.
- utterance_group 교집합 없음.
- 50개 class가 모든 split에 존재.
- 각 WORD ID의 split별 존재와 표본 수 기록.
- D/F/L/R/U 각도별 표본 수 기록.
- `REAL09`의 적은 표본 수가 특정 split 성능을 왜곡하지 않는지 확인.

### 5.3 class balance

50개 gloss가 68개 WORD ID에 연결되어 클래스별 clip 수가 85~265로 약 3배 차이 난다.

우선순위:

1. gloss-balanced batch 또는 epoch sampling.
2. 불가능하면 inverse-sqrt class-weighted cross entropy.
3. WORD ID별 성능을 별도 보고해 다수 variant가 쉬운 표본만 늘리는지 확인.
4. validation/test는 원래 분포를 유지하고 re-sampling하지 않음.

## 6. unknown/background 설계

현재 선택 다운로드에는 target 50개만 있어 closed-set 학습이 된다. 서비스에서는 unknown이 필수다.

### 6.1 target clip에서 생성

- 형태소 start 이전 neutral 구간.
- end 이후 neutral 구간.
- target이 30~50%만 들어간 잘린 window.
- landmark가 장시간 누락된 window.
- 단어 사이 자세 전환.

### 6.2 비대상 AI Hub 단어

나머지 2,897개를 전부 unknown으로 받지 않는다. target 학습량의 20~30%부터 시작한다.

- target과 손 모양·위치가 유사한 hard negative.
- 일반 동작과 감정 표현.
- 의료와 유사하지만 50개 범위 밖인 단어.
- 첫 모델이 높은 confidence로 오인식한 단어.

아직 다운로드가 진행 중이면 keypoint ZIP 선택 추출 도구에 `unknown-word-ids.txt` 옵션을 추가해 signer당 일정 수를 함께 보존한다. 이미 처리한 signer는 hard-negative 목록이 확정된 뒤 필요한 경우에만 재다운로드한다.

### 6.3 실제 웹캠 background

AI Hub neutral만으로는 부족하다.

- 가만히 있기
- 얼굴·머리 만지기
- 옷 정리
- 일반 대화 제스처
- 손이 프레임 밖에 있음
- 카메라 접근/이탈
- 다른 사람 또는 여러 사람이 보임

실서비스 threshold는 validation의 unknown false accept/target false reject trade-off로 결정한다. `0.60` 같은 고정 상수를 사전 확정하지 않는다.

## 7. 모델 아키텍처 계획

### 7.1 B0: 공통 2D flat BiLSTM baseline

현재 모델을 최소 변경해 parser와 전처리를 먼저 검증한다.

```text
canonical common2d feature
  → LayerNorm
  → 2-layer BiLSTM(hidden=256)
  → temporal attention
  → dropout
  → 51-class head
```

고정 기본값:

```text
optimizer:       AdamW
learning rate:   3e-4
weight decay:    1e-4
label smoothing: 0.05
gradient clip:   1.0
batch size:      128, GPU에 따라 조정
max epochs:      60
early stopping:  val macro-F1 patience 10
seeds:           42, 123, 2026
```

### 7.2 B1: group-aware BiLSTM

flat feature가 안정화되면 landmark group별 encoder를 추가한다.

```text
left hand global/local ─ hand encoder(shared weights) ┐
right hand global/local ──────────────────────────────┤
face ─ face encoder                                  ├─ fusion
body ─ body encoder                                  ┘
                         → BiLSTM → attention → classifier
```

목적:

- 손가락 모양과 손의 전신 상대 위치를 함께 보존.
- face/body 결측이 손 feature를 과도하게 교란하지 않도록 분리.
- MediaPipe의 group 단위 검출 실패를 mask-aware gate로 처리.

B1은 B0와 동일 manifest, split, frame 길이, augmentation에서만 비교한다.

### 7.3 B2: Residual TCN 비교

실시간성과 긴 sequence 처리를 위해 동일 feature로 경량 residual TCN을 비교한다. ST-GCN은 canonical topology와 edge 정의가 검증된 후 별도 단계에서 `[B,C,T,V]` 입력으로 구현한다. flatten `[T,F]`를 ST-GCN에 그대로 넣지 않는다.

Transformer는 5,955 clip 규모의 첫 isolated benchmark에서 우선순위가 낮다. 연속수어 또는 데이터 확대 단계에서 검토한다.

## 8. MediaPipe 호환성 확보 절차

### 8.1 동일 canonical adapter 사용

AI Hub와 MediaPipe adapter는 landmark를 수집하는 부분만 다르고, 그 이후 정규화·feature 생성 코드는 완전히 공유해야 한다.

```text
AI Hub adapter ─┐
                ├─ CanonicalSequence ─ common preprocess ─ model
MediaPipe adapter┘
```

학습 코드와 `session.py`가 서로 다른 전처리 구현을 복사해서 갖지 않게 한다. export artifact에 다음 metadata를 포함한다.

```text
schema_version
feature_version
target_frames
feature_dim
label_to_id
normalization parameters
confidence/mask policy
model arguments
```

### 8.2 MediaPipe domain augmentation

AI Hub keypoint는 스튜디오 환경이고 confidence가 지나치게 깨끗할 수 있다. MediaPipe에서 발생하는 jitter, hand loss, face loss, left/right swap 후보를 train augmentation으로 모사한다.

단, 임의 augmentation만으로 호환성을 선언하지 않는다.

### 8.3 동일 MP4 A/B 데이터

최소 다음 원본 MP4를 별도로 확보한다.

```text
50 gloss × 3 signer × 1~2 angle = 150~300 clips
```

같은 frame에서 AI Hub keypoint와 MediaPipe를 추출해 비교한다.

- canonical point별 평균 거리.
- 손 검출률과 group dropout.
- left/right swap 비율.
- wrist trajectory 상관.
- 얼굴/pose 유효률.
- 동일 checkpoint의 extractor별 macro-F1 차이.

이 A/B 결과 없이 “MediaPipe와 호환된다”고 판단하지 않는다.

### 8.4 실제 서비스 fine-tuning

최종 순서:

```text
AI Hub common2d pretraining
  → 동일 MP4 MediaPipe subset calibration/fine-tuning
  → SMS 웹캠 데이터 저학습률 fine-tuning
  → 독립 농인 signer test
```

fine-tuning learning rate는 `1e-4` 이하에서 검토한다. test signer는 threshold 결정에 사용하지 않는다.

## 9. 학습·평가 protocol

### 9.1 데이터 gate

Gate A — parser golden test:

- 실제 frame JSON의 2D/3D stride 검증.
- hands 21, face 70, pose 25 확인.
- frame index 정렬 확인.
- 빈/누락 frame 처리.
- NaN/Inf와 좌표 jump 검사.

Gate B — overlay:

- D/F/L/R/U 모두 확인.
- 해부학적 left/right 확인.
- 얼굴 eyebrow/lip 위치 확인.
- BODY_25와 MediaPipe pose 의미 확인.
- annotation start/end가 실제 수어 구간과 맞는지 확인.

Gate C — 10-class overfit:

- 수백 sample에서 train accuracy 95% 이상.
- 한 클래스만 반복 예측하지 않음.
- 실패 시 모델 확장보다 adapter/label/crop 수정 우선.

### 9.2 정식 실험

| ID | 내용 |
|---|---|
| E0 | 10 gloss, common2d, T30 overfit |
| E1 | 50 gloss REAL, T15 flat BiLSTM |
| E2 | E1과 동일, T30 |
| E3 | E1과 동일, T45 |
| E4 | E1과 동일, T60 |
| E5 | 최적 길이 + unknown/background |
| E6 | group-aware BiLSTM |
| E7 | Residual TCN |
| E8 | 동일 MP4 MediaPipe A/B |
| E9 | SMS 웹캠 fine-tuning |

### 9.3 필수 지표

Oracle clip:

- top-1 accuracy
- macro-F1 평균±표준편차
- 클래스별 precision/recall/F1
- signer별, angle별, WORD ID별 macro-F1
- confusion matrix
- expected calibration error

Unknown/reject:

- unknown false accept rate
- target false reject rate
- threshold별 FAR/FRR curve

Streaming:

- event recall
- 분당 false activation
- 중복 출력 수
- 시작/종료 검출 지연
- partial window 오인식률

성능/배포:

- batch=1 latency p50/p95
- peak CPU/GPU memory
- ONNX와 PyTorch 출력 오차

초기 go/no-go 기준:

```text
REAL signer-disjoint oracle macro-F1 ≥ 0.90
class recall 원칙적으로 ≥ 0.80
unknown false accept rate ≤ 5%
angle별 macro-F1 최대 편차 ≤ 10%p
MediaPipe/SMS 웹캠 성능 하락 ≤ AI Hub test 대비 10%p
```

## 10. 파일별 구현 변경 계획

| 파일 | 변경 내용 |
|---|---|
| `canonical_schema.py` 신규 | 74점 semantic name, extractor별 mapping, schema version |
| `aihub_openpose_adapter.py` 신규 | frame directory 로딩, 2D/3D parsing, confidence/mask, frame 정렬 |
| `extract_mediapipe.py` | normalized xy를 pixel-equivalent로 변환, common body/face mapping, anatomical left/right 검증 |
| `preprocess.py` | common2d 정규화, hand-local feature, 결측 보간, target_frames 파라미터화 |
| `build_manifest.py` 신규 | morpheme/keypoint join, label/WORD ID/signer/angle/start/end 생성 |
| `split_manifest.py` | signer + utterance_group 고정 split, 누수 assert, 18명 12/3/3 지원 |
| `build_shards.py` | `aihub_keypoint_dir` 입력, annotation crop, schema metadata, QA report |
| `dataset.py` | shard schema 검증, NaN/label 범위 검증, train augmentation |
| `model.py` | flat baseline 유지 후 group-aware encoder 추가 |
| `train.py` | macro-F1 checkpoint, early stopping, resume, class balance, config/environment 저장 |
| `evaluate.py` 신규 | test, per-class/signer/angle/WORD ID, unknown, calibration, latency |
| `export.py` | schema/preprocess metadata 포함, dynamic batch 검증 |
| `session.py` | 학습과 동일 preprocess 사용, reject/debounce/state machine |
| `tests/fixtures` | 실제 형식을 축소·비식별화한 golden frame/clip fixture |

## 11. shard metadata 계약

각 shard와 `labels.json`에는 최소 다음이 있어야 한다.

```json
{
  "schema_version": "canonical74-common2d-v1",
  "feature_version": "common2d74-v1",
  "target_frames": 45,
  "feature_dim": 0,
  "source_fps": 30,
  "label_to_id": {},
  "split_version": "real18-signer-12-3-3-v1"
}
```

`feature_dim`은 구현 후 실제 builder가 계산해 기록하며 문서 숫자를 하드코딩하지 않는다. 모든 shard에서 metadata가 일치하지 않으면 dataset load를 실패시킨다.

sample metadata:

```text
sample_id
utterance_group
label_id
word_id
signer_id
angle
feature_source
original_frame_count
cropped_frame_count
valid_frame_ratio
left_hand_valid_ratio
right_hand_valid_ratio
```

## 12. 제안 CLI

구현 완료 후 목표 실행 형태:

```bash
python -m cv_pipeline.build_manifest \
  --morpheme-root /home/modeep/aaa/sms-data/raw/metadata \
  --keypoint-root /home/modeep/aaa/sms-data/raw/keypoints-selected \
  --labels /home/modeep/aaa/sms-data/manifests/word-first-MVP.txt \
  --output /home/modeep/aaa/sms-data/manifests/real50.csv

python -m cv_pipeline.split_manifest \
  /home/modeep/aaa/sms-data/manifests/real50.csv \
  /home/modeep/aaa/sms-data/manifests/real50.split.csv \
  --train-signers 12 --val-signers 3 --test-signers 3 --seed 42

python -m cv_pipeline.build_shards \
  --manifest /home/modeep/aaa/sms-data/manifests/real50.split.csv \
  --output-dir /home/modeep/aaa/sms-data/derived/common2d-t45 \
  --label-list /home/modeep/aaa/sms-data/manifests/word-first-MVP.txt \
  --target-frames 45 \
  --schema-version canonical74-common2d-v1

python -m cv_pipeline.train \
  --data /home/modeep/aaa/sms-data/derived/common2d-t45 \
  --output /home/modeep/aaa/sms-data/runs/common2d-t45-seed42 \
  --epochs 60 --batch-size 128 --seed 42 \
  --early-stopping 10 --checkpoint-metric val_macro_f1

python -m cv_pipeline.evaluate \
  --data /home/modeep/aaa/sms-data/derived/common2d-t45 \
  --checkpoint /home/modeep/aaa/sms-data/runs/common2d-t45-seed42/best.pt \
  --split test \
  --output /home/modeep/aaa/sms-data/runs/common2d-t45-seed42/test
```

위 옵션은 목표 인터페이스이며 현재 코드에는 아직 모두 구현되어 있지 않다.

## 13. 구현 순서와 완료 조건

### P0 — 실제 parser와 QA

1. `canonical_schema.py` 작성.
2. AI Hub frame parser 작성.
3. REAL02의 10개 clip으로 golden fixture와 통계 검사.
4. D/F/L/R/U overlay로 left/right, face, body mapping 승인.

완료 조건: 실제 JSON을 추측 없이 읽고, confidence가 z에 들어가지 않으며, 74점 의미가 overlay와 일치한다.

### P1 — manifest와 annotation crop

1. 50 label, 68 WORD ID, 18 signer를 manifest로 생성.
2. start/end와 30fps frame index를 join.
3. 12/3/3 signer split 고정.
4. 누수와 클래스 누락 검사.

완료 조건: 5,955개 target clip의 포함/제외 이유를 재현할 수 있다.

### P2 — common2d shard

1. T15/T30/T45/T60 파라미터화.
2. QA report와 실패 목록 생성.
3. schema/frame/dim 검증을 dataset에 추가.

완료 조건: 모든 shard가 동일 계약을 갖고 10-class overfit이 95% 이상이다.

### P3 — 정식 학습·평가

1. macro-F1 checkpoint와 early stopping.
2. class balance와 3 seeds.
3. 독립 test evaluator.
4. unknown/background 데이터 추가.

완료 조건: REAL-only test와 unknown 지표가 재현 가능한 run 디렉터리에 남는다.

### P4 — MediaPipe 전이

1. 공통 semantic adapter 완성.
2. 동일 MP4 150~300개 A/B.
3. MediaPipe missing/jitter augmentation 조정.
4. SMS 웹캠 fine-tuning과 독립 signer test.

완료 조건: AI Hub test뿐 아니라 MediaPipe 및 실제 웹캠 성능 하락과 latency를 수치로 보고한다.

### P5 — 모델 비교와 배포

1. group-aware BiLSTM.
2. residual TCN.
3. 동일 protocol에서 성능·지연 비교.
4. ONNX export와 session preprocessing 일치 검사.

완료 조건: 모델 구조 이외의 데이터/split/metric 차이가 없는 공정한 비교 결과를 만든다.

## 14. 즉시 적용할 의사결정

1. 지금 내려받는 AI Hub 2D/3D 원본 JSON은 모두 보존한다.
2. 첫 학습 feature는 `common 2D`로 고정하고 AI Hub 3D와 MediaPipe z를 섞지 않는다.
3. 형태소 `start/end` crop 없이 shard를 만들지 않는다.
4. 15프레임만으로 본실험하지 않고 30/45/60을 비교한다.
5. 실제 확인된 18 signer에 맞춰 12/3/3 split을 사용한다.
6. label뿐 아니라 WORD ID를 끝까지 보존한다.
7. target만 받은 현재 상태를 최종 데이터로 보지 않고 unknown/background를 추가한다.
8. AI Hub accuracy만으로 서비스 가능성을 선언하지 않고 같은 MP4 및 웹캠 MediaPipe 평가를 필수로 한다.

## 15. 최종 판단

좋은 성능을 얻기 위한 우선순위는 모델을 크게 만드는 것이 아니다.

```text
정확한 landmark 의미 매핑
  → annotation 기반 시간 crop
  → signer/group 누수 없는 split
  → common 2D와 MediaPipe 결측을 반영한 augmentation
  → unknown/streaming 평가
  → 그 다음 모델 구조 비교
```

현재 BiLSTM은 충분히 유효한 기준 모델이다. 먼저 AI Hub와 MediaPipe가 같은 의미의 74점을 만들고 같은 전처리를 거치도록 보장해야 이후의 정확도 차이를 모델 성능으로 해석할 수 있다.
