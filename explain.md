# SMS Server 코드 설명서

이 문서는 현재 저장소의 코드를 처음 보는 개발자가 **각 파일이 왜 존재하는지**, **함수와 클래스가 무엇을 하는지**, **전체 데이터가 어떻게 흐르는지** 이해할 수 있도록 정리한 문서다.

> 현재 구현의 중심은 `ai/src/cv_pipeline`의 수어 단어(gloss) 분류 학습 파이프라인이다. 백엔드는 애플리케이션 시작점과 데이터베이스 엔티티까지 만들어진 초기 골격이며, 실제 API·WebSocket·gRPC 서비스는 아직 구현되지 않았다.

## 1. 프로젝트 전체 구조

```text
sms_server/
├─ ai/                         수어 영상 전처리, 모델 학습, 추론 관련 Python 코드
│  ├─ src/app/                 AI 애플리케이션 진입점
│  ├─ src/cv_pipeline/         수어 CV 파이프라인 핵심 코드
│  ├─ tests/                   전처리와 모델 단위 테스트
│  ├─ data/                    manifest 예시
│  └─ notebooks/               Google Colab 실행 노트북
├─ backend/                    Kotlin/Spring Boot 백엔드
│  └─ src/main/kotlin/...      애플리케이션과 JPA 엔티티
├─ contracts/proto/            백엔드와 AI 서버가 공유할 protobuf 계약
├─ docker-compose.yml          백엔드와 AI 컨테이너 실행 정의
└─ Makefile                    자주 쓰는 명령의 단축 이름
```

큰 흐름은 다음과 같다.

```text
원본 영상 / 랜드마크 JSON / NPZ
  → 74개 핵심 랜드마크로 통일
  → 15 프레임 × 529 특징으로 전처리
  → train/val/test NPZ shard 생성
  → GlossLSTM 학습
  → PyTorch 체크포인트(.pt)
  → ONNX 모델 내보내기
  → 실시간 프레임을 겹치는 윈도우로 분류
```

여기서 **gloss**는 수어의 한 단어 또는 의미 단위를 가리키는 라벨이다.

---

## 2. AI 코드

### `ai/src/cv_pipeline/__init__.py`

`cv_pipeline` 패키지의 공개 인터페이스를 정한다.

- `GlossLSTM`: 수어 gloss 분류 모델.
- `FEATURE_VERSION`: 전처리 특징 형식의 버전.
- `preprocess_sequence`: 랜드마크 시퀀스를 모델 입력으로 바꾸는 함수.
- `__all__`: 외부에서 `cv_pipeline`을 import할 때 공식적으로 노출할 이름을 명시한다.

### `ai/src/cv_pipeline/preprocess.py`

가장 핵심적인 전처리 파일이다. 서로 다른 길이와 일부 누락된 랜드마크 데이터를 항상 `[15, 529]` 형태의 모델 입력으로 바꾼다.

#### 상수

- `FEATURE_VERSION = "mp74-v1"`: 현재 특징 형식의 버전이다. 랜드마크 순서나 특징 구성이 바뀌면 버전을 올려야 기존 데이터와 섞이는 일을 막을 수 있다.
- `N_LANDMARKS = 74`: 프레임마다 사용하는 랜드마크 수다.
- `N_COORDS = 3`: 각 랜드마크의 `x, y, z` 좌표 수다.
- `LEFT_HAND`, `RIGHT_HAND`: 양손 각각 21개 포인트를 사용한다.
- `EYEBROWS`: 얼굴 랜드마크 중 눈썹 8개 인덱스다.
- `LIPS`: 입술 12개 인덱스다.
- `UPPER_POSE`: 어깨부터 손가락까지 상체 pose 12개 인덱스다.

총합은 `왼손 21 + 오른손 21 + 눈썹 8 + 입술 12 + 상체 12 = 74`개다.

#### `ProcessedSequence`

전처리 결과를 묶는 불변 dataclass다.

- `features`: 모델 입력. 기본값 기준 `[15, 529]`.
- `frame_mask`: 각 프레임이 실제 데이터인지 padding인지 나타내는 `[15]` 배열.
- `landmark_mask`: 각 프레임의 74개 점이 실제 검출됐는지 나타내는 `[15, 74]` 배열.

#### `assemble_74(left_hand, right_hand, face, pose)`

MediaPipe 형식의 한 프레임을 고정된 `[74, 3]` 좌표 배열로 조립한다.

1. 왼손, 오른손, 얼굴, 상체에서 필요한 인덱스만 선택한다.
2. 값이 없거나 유효하지 않은 점은 좌표를 `0`으로 둔다.
3. 실제 값이 있는 점은 validity mask를 `1`로 표시한다.
4. 각 그룹을 정해진 순서로 이어 붙인다.

반환값은 `(좌표 [74,3], 유효성 마스크 [74])`다. 좌표가 실제로 0인 경우와 검출 실패로 0인 경우를 mask로 구분한다.

#### `_impute(sequence, valid)`

누락된 랜드마크를 직전 프레임의 같은 랜드마크 좌표로 채운다. 첫 프레임부터 누락된 점은 이전 값이 없으므로 0으로 남는다. 함수 이름 앞의 `_`는 이 모듈 내부에서만 쓰는 보조 함수라는 뜻이다.

#### `_normalize(sequence, valid)`

촬영 위치와 사람 크기의 영향을 줄인다.

- 양 어깨의 중간점을 좌표 원점으로 사용한다.
- 양 어깨 사이 거리를 크기 기준으로 사용한다.
- 어깨가 검출되지 않은 프레임에서는 마지막으로 계산한 중심과 크기를 재사용한다.
- 누락된 랜드마크는 정규화 이후 다시 0으로 만든다.

즉, 카메라 안에서 사람이 조금 이동하거나 가까워져도 비슷한 특징값을 갖도록 한다.

#### `_fit_length(values, target_frames)`

가변 길이 시퀀스를 기본 15프레임으로 맞춘다.

- 입력이 비어 있으면 전체가 0인 배열을 반환한다.
- 15프레임보다 짧으면 뒤를 0으로 padding한다.
- 15프레임보다 길면 전체 구간에서 균등한 위치를 뽑아 축소한다.
- 연속값 좌표는 선형 보간하고, boolean 또는 mask 값은 가장 가까운 프레임을 선택한다.

코드상 `len(values) <= target_frames` 조건 뒤의 `len(values) == target_frames` 분기는 도달하지 않지만 결과 동작에는 문제가 없다.

#### `_engineered_features(xyz)`

좌표만으로 모델이 배우기 어려운 손·얼굴의 기하 특징 11개를 계산한다.

- 양손 내부의 대표 포인트 거리 8개.
- 왼쪽 눈썹 평균 높이 1개.
- 오른쪽 눈썹 평균 높이 1개.
- 입 너비 1개.

#### `preprocess_sequence(xyz, landmark_mask, target_frames=15)`

외부에서 사용하는 전처리 대표 함수다.

1. 입력 shape이 좌표 `[T,74,3]`, mask `[T,74]`인지 검사한다.
2. 누락 좌표를 `_impute`로 보완한다.
3. 어깨 중심과 너비로 `_normalize`한다.
4. `_fit_length`로 15프레임에 맞춘다.
5. 프레임 간 1차 속도를 계산한다.
6. 기하 특징을 계산한다.
7. 좌표, 속도, 유효성, 기하 특징을 합친다.

프레임당 특징 수는 다음과 같다.

```text
좌표       74 × 3 = 222
속도       74 × 3 = 222
유효성     74         74
기하 특징             11
------------------------
합계                  529
```

### `ai/src/cv_pipeline/canonical_json.py`

AI Hub 등의 원본 형식에 직접 의존하지 않는 중간 JSON을 읽는다.

#### `load_canonical_json(path)`

다음과 같은 `frames` 배열을 기대한다.

```json
{
  "frames": [
    {
      "left_hand": [[0.1, 0.2, 0.0]],
      "right_hand": [],
      "face": [],
      "pose": []
    }
  ]
}
```

각 프레임을 `assemble_74`에 전달하고 최종적으로 좌표 `[T,74,3]`과 mask `[T,74]`를 반환한다. `frames`가 없거나 비어 있으면 잘못된 입력으로 처리한다.

AI Hub 릴리스마다 JSON 구조가 달라질 수 있으므로, 원본 데이터를 이 canonical 형식으로 바꾸는 어댑터는 별도로 만들어야 한다.

### `ai/src/cv_pipeline/extract_mediapipe.py`

영상 파일에서 MediaPipe Holistic 랜드마크를 추출한다. MediaPipe 자체를 학습하는 파일은 아니며, 이미 학습된 MediaPipe를 특징 추출기로 사용한다.

#### `_as_array(landmarks)`

MediaPipe 결과 객체의 `.landmark` 목록을 NumPy `[N,3]` 배열로 변환한다. 값이 없거나 예상 속성이 없으면 `None`을 반환한다.

#### `extract_video(video_path, target_fps=15.0)`

1. optional dependency인 MediaPipe를 로드한다.
2. OpenCV로 영상을 연다.
3. 원본 FPS를 기준으로 약 15 FPS에 해당하는 프레임만 선택한다.
4. BGR 영상을 RGB로 변환한 뒤 MediaPipe Holistic에 넣는다.
5. 양손·얼굴·pose 결과를 `assemble_74`로 통일한다.
6. 모든 프레임을 쌓아 좌표와 mask 배열로 반환한다.

영상이 열리지 않으면 `FileNotFoundError`, 디코딩 가능한 프레임이 없으면 `ValueError`를 발생시킨다.

#### `main()`

명령행에서 이 기능을 실행하는 진입점이다.

```bash
python -m cv_pipeline.extract_mediapipe input.mp4 output.npz --fps 15
```

결과 NPZ에는 `xyz`, `landmark_mask`, `feature_version`이 저장된다.

### `ai/src/cv_pipeline/split_manifest.py`

데이터 누수를 막기 위해 같은 사람이 train과 validation/test에 동시에 들어가지 않도록 manifest를 나눈다.

#### `main()`

1. 입력 CSV를 읽는다.
2. `signer_id`별로 행을 그룹화한다.
3. seed를 사용해 signer 목록을 재현 가능하게 섞는다.
4. signer 단위로 test, validation, train을 배정한다.
5. 각 행에 `split` 열을 추가해 새 CSV로 저장한다.

최소 한 명씩 val/test에 넣으며, 세 split을 모두 만들 수 없을 정도로 signer가 적으면 오류를 발생시킨다. 비율은 signer 수 기준이므로 실제 영상 수의 비율은 정확히 같지 않을 수 있다.

### `ai/src/cv_pipeline/build_shards.py`

manifest에 적힌 원본 데이터를 전처리하고, 학습이 빠르게 읽을 수 있는 압축 NPZ shard 묶음으로 만든다.

#### `REQUIRED_COLUMNS`

manifest에 반드시 필요한 열이다.

- `path`: 원본 파일 경로.
- `label`: gloss 이름.
- `signer_id`: 수어 수행자 ID.
- `split`: `train`, `val`, `test` 중 하나.
- `source_type`: 입력 형식.

#### `_load(row)`

`source_type`에 따라 입력 로더를 선택한다.

- `canonical_json`: `load_canonical_json` 사용.
- `video`: `extract_video`로 영상에서 직접 추출.
- `landmarks_npz`: 이미 추출된 `xyz`, `landmark_mask`를 읽음.
- 그 외 값: 지원하지 않는 형식으로 오류 처리.

#### `_write_shard(output_dir, split, job_id, index, records)`

메모리에 모인 sample들을 하나의 압축 NPZ로 쓴다. 저장 항목은 다음과 같다.

- `features`: `[샘플 수, 15, 529]`.
- `frame_mask`: `[샘플 수, 15]`.
- `labels`: 정수 클래스 ID.
- `signer_ids`, `sample_ids`: 추적과 품질 검사용 메타데이터.
- `feature_version`: 전처리 버전.

파일명은 `{job_id}-shard-{index}.npz` 형식이다. `job_id` 덕분에 큰 manifest를 여러 작업으로 나누어 처리할 수 있다.

#### `build(manifest, output_dir, samples_per_shard, job_id, label_list=None)`

shard 생성의 전체 흐름을 관리한다.

1. manifest 열을 검증한다.
2. label 이름을 정수 ID로 바꿀 `label_to_id`를 만든다.
3. 기존 `labels.json`이 있으면 기존 매핑을 재사용한다.
4. 고정 label 목록이 주어졌다면 목록의 순서를 클래스 ID로 사용한다.
5. 기존 출력 폴더와 feature 버전 또는 label 매핑이 다르면 중단한다.
6. 각 원본을 로드하고 `preprocess_sequence`를 적용한다.
7. usable frame이 5개 미만이면 실패 항목으로 기록한다.
8. split별 buffer가 shard 크기에 도달할 때마다 NPZ로 저장한다.
9. 마지막 잔여 sample을 저장한다.
10. 실패한 파일과 오류를 `failures-{job_id}.json`에 기록한다.

개별 파일 오류를 잡아서 기록하고 다음 sample로 계속 진행하므로, 수 시간 걸리는 전처리 작업이 한 파일 때문에 모두 중단되지 않는다.

#### `main()`

`build()`를 CLI에서 호출한다. 기본 shard 크기는 2,048 sample이다.

### `ai/src/cv_pipeline/dataset.py`

NPZ shard를 PyTorch 학습용 스트림으로 읽는다.

#### `NPZShardDataset.__init__(root, split, shuffle=False, seed=42)`

선택한 split 폴더에서 `*-shard-*.npz` 파일을 찾는다. 파일이 없으면 빠르게 실패시켜 잘못된 데이터 경로를 알려준다.

#### `set_epoch(epoch)`

epoch 번호를 저장한다. shuffle seed에 epoch를 섞기 때문에 매 epoch 순서는 달라지면서도 같은 seed에서는 실행을 재현할 수 있다.

#### `__iter__()`

실제 학습 sample을 하나씩 생성한다.

- DataLoader worker가 여러 개면 shard 목록을 worker끼리 나눠 중복 로딩을 막는다.
- shuffle 설정이면 shard 순서와 shard 내부 sample 순서를 모두 섞는다.
- NumPy 배열을 PyTorch tensor로 바꾼다.
- `(features, frame_mask, label)`을 yield한다.

`IterableDataset`을 사용하므로 전체 데이터를 RAM에 한 번에 올리지 않는다.

### `ai/src/cv_pipeline/model.py`

수어 동작 시퀀스를 gloss 클래스로 분류하는 신경망이다.

#### `GlossLSTM.__init__(...)`

모델 계층을 구성한다.

- `LayerNorm`: 529개 입력 특징의 스케일을 안정화한다.
- `LSTM`: 시간 순서에 따른 손과 얼굴 움직임을 인코딩한다.
- `bidirectional=True`: 앞→뒤와 뒤→앞 문맥을 모두 사용한다.
- `attention`: 15프레임 중 분류에 중요한 프레임에 더 큰 가중치를 준다.
- `head`: attention으로 합친 표현을 최종 gloss별 점수(logit)로 변환한다.

양방향 LSTM이면 출력 폭은 `hidden_size × 2`다. LSTM이 한 층이면 PyTorch LSTM 내부 dropout을 0으로 설정한다.

#### `GlossLSTM.forward(x, frame_mask=None)`

입력과 출력 흐름은 다음과 같다.

```text
[B, 15, 529]
  → LayerNorm
  → BiLSTM
  → 프레임별 attention 점수
  → padding 프레임 점수를 -10000으로 차단
  → softmax 가중 평균
  → Linear
  → [B, 클래스 수] logits
```

반환값은 확률이 아니라 logits이다. 학습에서는 `CrossEntropyLoss`가 logits를 사용하고, 실시간 추론에서는 별도로 `softmax`를 적용한다.

### `ai/src/cv_pipeline/train.py`

shard 데이터를 읽어 `GlossLSTM`을 학습하고 체크포인트와 학습 기록을 저장한다.

#### `seed_everything(seed)`

Python `random`, NumPy, PyTorch CPU와 CUDA 난수 seed를 맞춰 재현성을 높인다.

#### `evaluate(model, loader, device, num_classes)`

gradient 계산 없이 validation 데이터를 평가한다.

- 평균 cross entropy loss.
- 전체 정확도.
- 클래스별 F1을 동일 비중으로 평균한 macro-F1.

confusion matrix를 직접 만든 뒤 클래스별 precision과 recall을 계산한다. sample 수가 적은 클래스도 동일한 비중을 가지므로 불균형 데이터 평가에 accuracy보다 유용하다.

#### `main()`

학습 전체를 수행한다.

1. 인자를 읽고 seed를 설정한다.
2. `labels.json`에서 클래스 매핑을 읽는다.
3. train/val `NPZShardDataset`과 DataLoader를 만든다.
4. 첫 batch에서 입력 특징 수를 알아낸다.
5. CUDA가 있으면 GPU, 없으면 CPU를 선택한다.
6. `GlossLSTM`을 만든다.
7. fine-tuning이면 초기 체크포인트를 읽고 label 매핑이 같은지 확인한다.
8. AdamW optimizer, cosine learning-rate scheduler, label smoothing loss를 만든다.
9. CUDA에서는 mixed precision과 `GradScaler`를 사용한다.
10. 매 epoch 학습 후 validation을 평가한다.
11. 항상 `last.pt`, 최고 validation accuracy일 때 `best.pt`를 저장한다.
12. epoch별 지표를 `history.json`에 저장한다.

gradient norm을 `1.0`으로 clipping해 LSTM 학습 중 gradient 폭주를 완화한다.

체크포인트에는 모델 weight뿐 아니라 모델 생성 인자, label 정보, 해당 epoch 지표가 함께 들어 있어 나중에 같은 구조를 복원할 수 있다.

### `ai/src/cv_pipeline/export.py`

PyTorch 체크포인트를 다른 런타임에서도 실행할 수 있는 ONNX 파일로 변환한다.

#### `main()`

1. `.pt` 체크포인트를 CPU로 읽는다.
2. 저장된 `model_args`로 동일한 `GlossLSTM`을 만든다.
3. weight를 복원하고 평가 모드로 전환한다.
4. shape을 알려주기 위한 dummy 입력을 만든다.
5. ONNX opset 17로 export한다.

batch 축만 동적이므로 batch 크기는 바꿀 수 있지만 입력 시퀀스 길이는 현재 15프레임으로 고정된다.

### `ai/src/cv_pipeline/session.py`

화면의 시작/종료 버튼으로 문장 경계를 정하고, 그 사이 들어오는 실시간 랜드마크를 gloss 목록으로 바꾸는 상태 관리 코드다.

#### `GlossPrediction`

추론 결과 하나를 표현한다.

- `gloss`: 예측한 단어 이름.
- `confidence`: softmax 확률.
- `window_index`: 결과 순서를 나타내는 인덱스.

#### `ControlledGlossSession`의 주요 필드

- `model`: 학습된 PyTorch 모델.
- `id_to_label`: 정수 클래스 ID에서 gloss 문자열로 가는 매핑.
- `confidence_threshold`: 기본 0.60 미만 예측은 버린다.
- `window_frames`: 한 번 추론할 프레임 수, 기본 15.
- `hop_frames`: 다음 추론까지 새로 받을 프레임 수, 기본 5.
- `active`: 현재 세션이 시작됐는지 표시한다.
- `_xyz`, `_mask`: 세션 중 누적한 프레임.
- `_predictions`: 채택된 예측 목록.

#### `start()`

세션을 활성화하고 이전 프레임, mask, 예측을 모두 비운다. UI의 “문장 시작” 동작에 해당한다.

#### `push(xyz, landmark_mask)`

프레임 하나를 세션에 넣고 필요할 때만 추론한다.

1. 세션이 비활성이면 아무것도 하지 않는다.
2. 프레임을 buffer에 추가한다.
3. 15프레임이 모이기 전에는 기다린다.
4. 이후에는 5프레임마다 최근 15프레임으로 추론한다.
5. 최고 confidence가 threshold보다 낮으면 버린다.
6. 직전 결과와 같은 gloss면 중복 추가하지 않는다.
7. 중복 gloss의 새 confidence가 더 높다면 기존 결과를 교체한다.

`@torch.inference_mode()`로 gradient 기록을 끄기 때문에 실시간 추론 시 메모리와 연산을 줄인다.

#### `stop()`

세션을 비활성화하고 지금까지 채택된 예측의 복사본을 반환한다. UI의 “문장 종료”에 해당한다.

현재 방식은 연속 중복만 합치는 단순 분류 방식이다. 문장 내부의 정확한 단어 경계를 학습하는 CTC 또는 sequence decoder는 아직 없다.

### `ai/src/app/main.py`

FastAPI 애플리케이션의 최소 골격이다.

#### `read_root()`

`GET /` 요청에 `{"message": "Hello World"}`를 반환하는 동작 확인용 endpoint다. 현재 CV 파이프라인이나 gRPC와 연결되어 있지 않다.

### `ai/tests/test_preprocess.py`

전처리의 핵심 계약을 검증한다.

#### `test_preprocess_shape_and_padding()`

8프레임 입력이 `[15,529]`로 만들어지는지, 앞 8프레임만 유효한지, 모든 값이 유한한지 확인한다.

#### `test_missing_landmark_is_explicitly_masked()`

한 랜드마크를 누락시켰을 때 최종 529차원 특징 안의 validity 값이 0인지 확인한다. validity 시작 위치는 `좌표 222 + 속도 222 = 444`다.

### `ai/tests/test_model.py`

#### `test_model_output_shape()`

4개 sample, 15프레임, 529특징을 모델에 넣었을 때 50개 클래스에 대한 `[4,50]` logits가 나오는지 확인한다.

### `ai/notebooks/cv_training_colab.ipynb`

Google Colab에서 학습 전체 절차를 순서대로 실행하기 위한 노트북이다.

1. Google Drive mount.
2. 프로젝트를 editable mode로 설치.
3. manifest를 signer 단위로 분할.
4. NPZ shard 생성.
5. AI Hub 데이터로 사전학습.
6. 팀 촬영 데이터로 fine-tuning.
7. 최고 모델을 ONNX로 export.

### `ai/data/manifest.example.csv`

전처리에 사용할 manifest 형식의 예시다. 실제 데이터 경로, gloss label, signer, 원본 형식, sample ID를 보여준다. `split_manifest.py` 실행 전 파일이라 `split` 열은 아직 없다.

### `ai/CV_TRAINING_PLAN.md`

코드보다 상위 수준의 학습 전략 문서다. 3TB 원본 전체를 매번 읽지 않고 필요한 gloss만 골라 shard로 만드는 이유, 데이터 분리 원칙, 품질 기준, 사전학습과 fine-tuning 순서를 설명한다.

### `ai/pyproject.toml`

Python 패키지와 의존성을 정의한다.

- Python 3.10 이상 3.13 미만.
- 실행 의존성: FastAPI, NumPy, OpenCV, PyYAML, PyTorch.
- 개발 optional 의존성: MediaPipe, ONNX, pytest.
- `src` 아래의 `cv_pipeline`, `app`을 패키지로 포함한다.

### `ai/.env.example`

AI 서버용 환경변수 예시다. 실행 환경, gRPC host/port, OpenAI API 관련 빈 설정을 보여준다. 비밀값이 들어가는 실제 `.env`는 Git에 올리지 않는다.

### `ai/Dockerfile`

AI 서버 이미지를 만드는 multi-stage Dockerfile이다.

- builder 단계에서 `uv`로 의존성을 설치한다.
- protobuf Python/gRPC 코드를 생성한다.
- 실행 단계에는 가상환경과 소스만 복사한다.
- 50051 포트를 열고 `app.grpc_main`을 실행하도록 되어 있다.

다만 현재 저장소 상태에는 Dockerfile이 기대하는 `ai/uv.lock`, `contracts/proto/ai/v1/ai_service.proto`, `app/grpc_main.py`가 없고 `grpcio-tools` 의존성도 `pyproject.toml`에 보이지 않는다. 따라서 현재 Dockerfile은 그대로는 빌드되지 않으며, 과거 또는 예정된 gRPC 구조와 현재 코드가 아직 정리되지 않은 상태다.

---

## 3. 백엔드 코드

### `backend/src/main/kotlin/modeep/backend/BackendApplication.kt`

Spring Boot 애플리케이션 시작점이다.

- `BackendApplication`: `@SpringBootApplication`이 component scan, 자동 설정, configuration 역할을 활성화한다.
- `main(args)`: `runApplication<BackendApplication>`으로 내장 서버와 Spring context를 시작한다.

### `backend/src/main/kotlin/modeep/backend/video/entity/SignEntity.kt`

하나의 **수어→음성 변환 요청 전체**를 나타내는 JPA 엔티티다. DB의 `sign_translation` 테이블과 연결된다.

- `id`: DB 자동 증가 기본키.
- `requestId`: 외부 요청을 식별하는 UUID.
- `status`: 처리 상태 문자열. 주석대로 추후 enum으로 바꿀 예정이다.
- `lastStoredSequence`: 마지막으로 저장된 프레임 batch 순번.
- `resultAudioObjectKey`: 완성된 음성 파일의 object storage 경로.
- `audioEncoding`: 완성 음성의 인코딩 형식.
- `confidence`: 변환 신뢰도. 최대 5자리, 소수점 4자리.
- `createdAt`: 생성 시각.
- `expiresAt`: 데이터 만료 시각.

별도 함수는 없으며, 변환 요청의 상태와 결과 위치를 영속화하는 데이터 모델이다.

### `backend/src/main/kotlin/modeep/backend/video/entity/SignFrameEntity.kt`

수어 변환 요청 중 들어온 **프레임 묶음 하나**를 나타낸다. DB의 `sign_frame_batch` 테이블과 연결된다.

- `signTranslationId`: 이 batch가 속한 `SignEntity`. 변수명은 ID처럼 보이지만 실제 타입은 엔티티 객체다.
- `sequence`: batch 순번.
- `s3ObjectKey`: 영상 또는 프레임 데이터가 저장된 object storage 경로.
- `frameCount`: batch 안의 프레임 수.
- `encoding`: 저장 형식.
- `checksumSha256`: 전송 데이터 무결성 확인용 SHA-256.
- `receivedAt`: 수신 시각.

`ManyToOne(fetch = LAZY)`이므로 실제 `SignEntity`가 필요한 시점에 조회한다. 여러 frame batch가 한 변환 요청에 속하는 관계다.

### `backend/src/main/kotlin/modeep/backend/audio/entity/SpeechTranslationEntity.kt`

하나의 **음성→텍스트 변환 요청 전체**를 나타낸다. DB의 `speech_translation` 테이블과 연결된다.

- `id`: DB 자동 증가 기본키.
- `requestId`: 외부 요청 UUID.
- `status`: 처리 상태 문자열. 추후 공통 enum으로 교체 예정이다.
- `lastStoredSequence`: 마지막으로 저장된 audio chunk 순번.
- `resultText`: 최종 음성 인식 텍스트.
- `confidence`: 인식 신뢰도.
- `createdAt`, `expiresAt`: 생성 및 만료 시각.

### `backend/src/main/kotlin/modeep/backend/audio/entity/SpeechAudioChunkEntity.kt`

음성 변환 요청 중 들어온 **오디오 조각 하나**를 나타낸다. DB의 `speech_audio_chunk` 테이블과 연결된다.

- `speechTranslation`: 부모 `SpeechTranslationEntity`.
- `sequence`: chunk 순번.
- `audioData`: 실제 binary 오디오 데이터. PostgreSQL `bytea`를 가정한다.
- `encoding`: PCM, WAV 같은 인코딩 형식.
- `durationMs`: 조각 재생 길이.
- `sampleRateHz`: 초당 sample 수.
- `channels`: mono/stereo channel 수.
- `receivedAt`: 수신 시각.

여러 audio chunk가 하나의 음성 변환 요청에 속하며, 관계는 LAZY loading이다.

### `backend/src/test/kotlin/modeep/backend/BackendApplicationTests.kt`

#### `contextLoads()`

Spring context가 오류 없이 시작되는지만 확인하는 smoke test다. 함수 본문이 비어 있어도 `@SpringBootTest`가 애플리케이션 초기화를 시도한다.

### `backend/build.gradle.kts`

백엔드 빌드와 의존성을 정의한다.

- Kotlin JVM/Spring/JPA plugin.
- Java 21 toolchain.
- Spring Boot MVC, validation, actuator, JPA.
- Spring Modulith 기반 모듈러 모놀리스 지원.
- gRPC client/server.
- OpenAPI UI.
- protobuf source 경로를 공용 `contracts/proto`로 설정.
- JUnit 5 기반 test 실행.
- ktlint 코드 스타일 검사.

### `backend/settings.gradle.kts`

Gradle 프로젝트 이름을 `backend`로 지정한다.

### `backend/src/main/resources/application.yml`

Spring Boot 실행 설정이다.

- 애플리케이션 이름: `backend`.
- active profile: 환경변수 `SPRING_PROFILES_ACTIVE`.
- AI gRPC target: 기본 `localhost:50051`, Docker에서는 `.env`의 `ai:50051` 사용.
- gRPC SSL 활성화 여부를 환경변수로 받음.
- HTTP 서버 포트: 현재 파일에서는 고정 `8080`.
- root log level을 환경변수로 설정.

`backend/.env.example`의 `SERVER_PORT`는 현재 `application.yml`에서 참조하지 않으므로 값을 바꿔도 포트에 반영되지 않는다.

### `backend/.env.example`

Spring profile, 서버 포트, AI gRPC 주소, SSL 사용 여부, 로그 수준의 예시다.

### `backend/Dockerfile`

백엔드를 빌드하고 실행하는 multi-stage Dockerfile이다.

1. JDK builder에서 Gradle wrapper와 설정, 공용 proto, 소스를 복사한다.
2. `bootJar`로 실행 가능한 JAR을 만든다.
3. 작은 JRE 이미지에 JAR만 옮긴다.
4. 8080 포트를 열고 `java -jar app.jar`로 실행한다.

---

## 4. 공용 계약과 실행 설정

### `contracts/proto/example_service.proto`

protobuf/gRPC 문법의 최소 예시다.

- `ExampleService.Example`: `ExampleRequest` 하나를 받아 `ExampleResponse` 하나를 반환하는 unary RPC.
- `ExampleRequest`: `example_id`, `content_req` 문자열을 가진다.
- `ExampleResponse`: `content_res` 문자열을 가진다.

현재 실제 수어 추론 계약이 아니라 scaffold 예시이며, AI Python 서버 구현과 연결되어 있지 않다.

### `contracts/buf.yml`

Buf가 protobuf 파일을 검사할 때 사용하는 module 설정 파일이다. proto lint와 breaking-change 관리의 기준점 역할을 한다.

### `docker-compose.yml`

`backend`와 `ai` 두 서비스를 함께 실행한다.

- 백엔드는 호스트 8080 포트를 노출한다.
- 백엔드는 AI 서비스가 시작된 뒤 실행되도록 `depends_on`을 사용한다.
- AI는 내부 gRPC 포트로 통신한다.
- 두 서비스 모두 각자의 `.env`를 읽고 실패 시 재시작한다.

`depends_on`은 컨테이너 시작 순서만 보장하고 AI 서비스가 실제 요청을 받을 준비가 됐는지까지 보장하지는 않는다. health check는 아직 없다.

### `Makefile`

자주 쓰는 명령을 짧게 실행하기 위한 파일이다.

- `make proto`: `buf generate` 실행.
- `make backend`: Spring Boot 로컬 실행.
- `make ai`: Python module 실행.
- `make up`: Docker Compose background 실행.
- `make test`: 백엔드 test 후 AI pytest 실행.

현재 `make ai`의 `python -m app.main`은 FastAPI app 객체를 정의할 뿐 uvicorn을 시작하지 않으므로 명령이 바로 끝날 수 있다.

### `.gitignore`

IDE 설정, `.env`, 로그, 빌드 결과, Python 가상환경/cache, 학습 데이터와 모델 파일, 생성된 protobuf 코드, 인증서 등을 Git 추적에서 제외한다. `manifest.example.csv`만 예외적으로 저장소에 포함한다.

---

## 5. 실행 단계별 호출 관계

### 전처리와 shard 생성

```text
split_manifest.main
  → signer별 split CSV 생성

build_shards.main
  → build
    → _load
      ├─ load_canonical_json → assemble_74
      ├─ extract_video → _as_array → assemble_74
      └─ np.load
    → preprocess_sequence
      ├─ _impute
      ├─ _normalize
      ├─ _fit_length
      └─ _engineered_features
    → _write_shard
```

### 모델 학습

```text
train.main
  → NPZShardDataset.__iter__
  → GlossLSTM.forward
  → loss 역전파와 optimizer 갱신
  → evaluate
  → best.pt / last.pt / history.json 저장
```

### 실시간 추론

```text
ControlledGlossSession.start
  → 매 카메라 프레임마다 push
  → 15프레임이 모이면 preprocess_sequence
  → GlossLSTM.forward
  → softmax와 confidence 필터
  → 연속 중복 gloss 제거
  → stop에서 문장 gloss 목록 반환
```

---

## 6. 현재 구현 상태와 주의점

구현되어 있는 부분:

- 서로 다른 원본 형식을 74개 랜드마크로 통일.
- `[15,529]` 특징 전처리.
- signer가 겹치지 않는 데이터 분리.
- 대용량 데이터를 위한 NPZ shard 생성과 streaming 학습.
- BiLSTM + attention gloss 분류.
- 사전학습 체크포인트를 이용한 fine-tuning.
- ONNX export.
- 시작/종료 제어 기반 실시간 추론 세션 로직.
- 수어/음성 변환 데이터의 JPA 엔티티 초안.

아직 연결 또는 구현이 필요한 부분:

- 실제 AI Hub JSON을 canonical JSON으로 바꾸는 어댑터.
- 실제 50개 gloss 목록과 데이터 품질 검증 보고서.
- AI gRPC 서버(`grpc_main`)와 실제 proto 계약.
- 백엔드 Controller, Service, Repository, WebSocket/gRPC 처리 코드.
- 모델 추론 결과와 백엔드 엔티티를 이어 주는 통합 흐름.
- DB datasource와 migration 설정.
- Dockerfile, Makefile, 현재 파일 구조 사이의 불일치 정리.
- 운영용 오류 처리, health check, 모니터링.

즉, 현재 코드는 **CV 모델을 만들기 위한 독립적인 학습 파이프라인은 갖추고 있지만, 이를 웹 서비스와 연결하는 서버 기능은 아직 초기 단계**다.
