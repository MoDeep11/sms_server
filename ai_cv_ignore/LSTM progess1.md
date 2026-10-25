# BiLSTM 작업 인수인계 — progress 1

- 작성일: 2026-10-06 (Asia/Seoul)
- 저장소: `/home/modeep/aaa/sms_server`
- 데이터 루트: `/home/modeep/aaa/sms-data`
- 기준 가이드: `how to train3.md`
- 상세 실험 기록: `BiLSTM test.md`
- 현재 목표: AI Hub REAL/WORD 50개 고립 수어를 signer-disjoint 방식으로 학습·선택하고, 학습에 사용하지 않은 공식 Validation 데이터로 최종 평가

이 문서는 다음 Codex가 지금까지의 작업을 반복하지 않고 바로 이어서 진행하기 위한 인수인계 문서다. 아래에서 **완료**라고 표시하지 않은 항목은 아직 실행하지 않았다.

---

## 0. 가장 먼저 알아야 할 결론

현재 모델은 동작하는 수준까지 구현·학습됐지만 최종 모델로 확정하면 안 된다.

1. 현재 T45/seed42 모델의 validation macro-F1은 `0.9711`이다.
2. 그러나 `팔` recall이 `0.6667`이라 전체 class recall 기준을 통과하지 못했다.
3. T15/T30/T60 및 seed 123/2026 비교가 아직 없다.
4. 현재 split은 AI Hub Training과 Validation을 합쳐 12/3/3으로 다시 나눈 구조다.
5. 그 결과 현재 내부 `test`는 AI Hub Training 출신이고, 반대로 AI Hub Validation의 REAL17·REAL18은 현재 모델의 **train에 포함됐다**.
6. 따라서 기존 checkpoint는 새 공식 test(REAL17·REAL18)에 대해 독립적인 모델이 아니다. 기존 checkpoint로 REAL17·REAL18 성능을 재서 최종 test라고 보고하면 데이터 누출이다.

다음 작업의 핵심은 아래와 같다.

```text
AI Hub Training REAL01~16만 train/validation 후보로 사용
  → 14명 train + 2명 validation으로 고정
AI Hub Validation REAL17~18은 final test로 완전히 격리
  → 새 manifest/split/shard 생성
  → T15/T30/T45/T60 × seed 42/123/2026 재학습
  → validation으로 모델 선택
  → 선택이 모두 끝난 뒤 official test를 정확히 한 번 평가
```

권장 고정 split v2:

| 용도 | AI Hub 원본 구분 | signer | 표본 수 |
|---|---|---|---:|
| train | Training | REAL01~05, REAL07, REAL09~16 | 4,615 |
| validation | Training | REAL06, REAL08 | 670 |
| final test | Validation | REAL17, REAL18 | 670 |

위 train signer 표기는 `REAL01~16`에서 `REAL06`, `REAL08`만 제외한 집합이다. 기존 train 3,945개보다 670개, 약 17% 더 많이 사용한다. validation 두 명과 official test 두 명을 유지하므로 한 명만 validation으로 두는 안보다 점수 변동도 덜하다.

새 프로토콜은 구현 전 권장안이다. 구현하면서 클래스 50개, WORD ID 68개, 5각도, 경로 및 signer overlap을 다시 자동 검증해야 한다.

---

## 1. 지금까지 완료한 작업

### 1.1 데이터 복구와 무결성

- `WORD1536 / REAL10 / D,F,L,R,U`의 누락 keypoint 5개를 보관 ZIP에서 복구했다.
- 복구 후 전체 선택 clip은 5,955개다.
- 전체 frame JSON은 721,755개다.
- metadata와 keypoint의 양방향 sample set 차이는 0이다.
- normalized sample ID 중복은 0이다.
- 50개 gloss가 68개 WORD ID에 연결된다.
- signer는 REAL01~REAL18 총 18명이다.
- 각도 D/F/L/R/U는 각각 1,191개다.

현재 manifest:

```text
/home/modeep/aaa/sms-data/manifests/real50.csv
```

현재 manifest summary:

```text
/home/modeep/aaa/sms-data/manifests/real50.summary.json
```

### 1.2 공통 전처리 파이프라인

구현 완료 파일:

- `ai/src/cv_pipeline/canonical_schema.py`
- `ai/src/cv_pipeline/aihub_openpose_adapter.py`
- `ai/src/cv_pipeline/build_manifest.py`
- `ai/src/cv_pipeline/preprocess.py`
- `ai/src/cv_pipeline/split_manifest.py`
- `ai/src/cv_pipeline/build_shards.py`
- `ai/src/cv_pipeline/dataset.py`
- `ai/src/cv_pipeline/metrics.py`
- `ai/src/cv_pipeline/train.py`
- `ai/src/cv_pipeline/evaluate.py`
- `ai/src/cv_pipeline/render_overlays.py`
- `ai/src/cv_pipeline/export.py`
- `ai/src/cv_pipeline/session.py`

주요 구현 내용:

- AI Hub OpenPose frame JSON을 `canonical74-common2d-v1`로 변환한다.
- landmark 구성은 손 21+21, 얼굴 eyebrow/lip 20, BODY_25 기반 몸 12로 총 74개다.
- 2D와 3D 형식의 JSON stride 차이를 처리한다.
- confidence는 z 좌표로 사용하지 않고 landmark mask 생성에 쓴다.
- 형태소 annotation의 `start/end`에 앞뒤 4 frame context를 추가해 crop한다.
- 실제 clip의 `frame_count / duration`을 시간축으로 사용해 비정상 fps clip에서도 빈 crop이 생기지 않게 했다.
- shoulder-centered normalization과 mask를 포함한 feature dimension은 465다.
- NPZ shard를 메모리에 한 번만 읽도록 loader를 수정해 반복 압축 해제 병목을 제거했다.
- checkpoint 선택 기준은 validation accuracy가 아니라 validation macro-F1이다.

### 1.3 테스트와 QA

- 실제 AI Hub JSON fixture와 adapter/crop 테스트를 추가했다.
- webcam helper 테스트를 추가했다.
- 마지막 확인 시 단위 테스트는 `12 passed`였다.
- D/F/L/R/U와 여러 label을 포함한 skeleton contact sheet를 검수했다.
- RGB MP4가 당시 없어서 원본 영상 위 landmark overlay는 아직 검증하지 못했다.

재확인 명령:

```bash
cd /home/modeep/aaa/sms_server
.venv/bin/python -m pytest ai/tests -q
```

### 1.4 B0 10-class overfit gate

- 데이터: 첫 10개 응급 gloss, REAL/F, T30.
- shard: `/home/modeep/aaa/sms-data/derived/common2d-e0-t30-v2`
- run: `/home/modeep/aaa/sms-data/runs/bilstm-e0-t30-seed42`
- 입력/통과/제외: 249/249/0.
- 마지막 checkpoint train accuracy: 98.18%.
- train macro-F1: 0.9819.
- 10개 class collapse가 없어 overfit gate를 통과했다.

### 1.5 전체 50-class T45 shard

- shard: `/home/modeep/aaa/sms-data/derived/common2d-t45-v2`
- 입력/통과/제외: 5,955/5,955/0.
- shape: `[45, 465]`.
- NaN/Inf: 0.
- split별 class 누락: 0.
- 현재 구형 split 표본 수: train 3,945 / val 1,005 / test 1,005.
- 이 shard는 새 official-test split v2로 반드시 다시 만들어야 한다.

### 1.6 전체 50-class T45/seed42 학습

- run: `/home/modeep/aaa/sms-data/runs/bilstm-common2d-t45-seed42-cpu-v2`
- checkpoint: 위 디렉터리의 `best.pt`.
- 모델: BiLSTM-Attention, 2 layers, hidden 256, bidirectional, dropout 0.3.
- optimizer: AdamW, lr 3e-4, weight decay 1e-4.
- loss: inverse-sqrt class weight + label smoothing 0.05.
- best epoch: 56.
- validation loss: 0.2016.
- validation accuracy: 0.9652.
- validation macro precision: 0.9720.
- validation macro recall: 0.9727.
- validation macro-F1: 0.9711.
- validation ECE: 0.1035.
- CPU batch=1 latency: p50 5.66 ms, p95 6.46 ms.
- angle macro-F1 최대 편차: 약 1.73%p.
- 49/50 class recall이 0.80 이상이다.
- `팔` recall 0.6667, F1 0.7143으로 수용 기준에 실패했다.

이 성능은 파이프라인 smoke/중간 benchmark로는 유효하지만, 새 split v2의 최종 성능으로 재사용할 수 없다.

### 1.7 웹캠 데모

구현 파일:

```text
/home/modeep/aaa/sms_server/ai/src/cv_pipeline/webcam_demo.py
```

기능:

- checkpoint에서 target frame, feature dimension, label map을 읽는다.
- MediaPipe normalized xy를 frame width/height로 pixel-equivalent 변환한다.
- model input은 mirror하지 않고 화면만 mirror한다.
- T45 sliding window, 기본 5-frame hop, top-3, 최근 3회 다수결을 사용한다.
- 기본 confidence 0.80 미만은 `UNCERTAIN`으로 표시한다.
- `q`/ESC로 종료, `r`로 window를 초기화한다.

제한:

- 서버 세션에는 `/dev/video*`와 GUI display가 없어 서버 카메라 index 0을 열 수 없다.
- Windows 로컬 환경으로 코드와 checkpoint를 복사해 실행해야 한다.
- AI Hub OpenPose로 학습한 모델을 MediaPipe feature로 바로 실행하는 zero-shot 데모라 정확도를 보장하지 않는다.
- unknown/background class가 없으므로 `UNCERTAIN`은 진짜 open-set 거절기가 아니다.

---

## 2. 현재 split의 문제와 새 데이터 정책

### 2.1 현재 구조

현재 `split_manifest.py`의 `real18-signer-12-3-3-v1`은 18명 전체를 다음처럼 나눈다.

```text
train: REAL01,02,03,04,07,09,11,12,15,16,17,18
val:   REAL06,08,10
test:  REAL05,13,14
```

문제는 원본 출처가 섞였다는 점이다.

- REAL01~16: AI Hub `1.Training`.
- REAL17~18: AI Hub `2.Validation`.
- 현재 내부 test REAL05/13/14: 모두 AI Hub Training.
- 현재 train REAL17/18: 모두 AI Hub Validation.

signer overlap 자체는 없지만 데이터 제공자가 분리한 공식 Validation을 train에 사용했고, 사용자가 원하는 독립 test를 따로 보존하지 못했다.

### 2.2 새 구조

새 split version은 예를 들어 아래처럼 명명한다.

```text
aihub-official-val-test-real16-14-2-plus2-v2
```

정책:

```text
AI Hub Training REAL01~16
  ├─ train: REAL06/08을 제외한 14명, 4,615 samples
  └─ val:   REAL06, REAL08, 670 samples

AI Hub Validation REAL17~18
  └─ test:  REAL17, REAL18, 670 samples
```

필수 규칙:

- test는 학습, early stopping, frame 길이 선택, seed 선택, threshold 선택에 사용하지 않는다.
- test label count와 분포를 무작정 숨길 필요는 없지만 test prediction 결과를 보고 모델을 수정하면 안 된다.
- 모든 후보는 train/val만 사용해 선택한다.
- 최종 protocol을 동결한 뒤 test는 한 번만 실행한다.
- test 결과가 기대보다 낮아도 같은 test에 맞춰 다시 조정하지 않는다. 다음 개선 cycle에는 새로운 holdout 또는 교차검증 계획이 필요하다.

### 2.3 기존 checkpoint 처리

기존 T45 checkpoint는 REAL17/18을 train에서 봤다. 따라서 다음 중 어느 것도 하면 안 된다.

- 기존 checkpoint를 REAL17/18에 평가하고 official test 성능이라고 부르기.
- 기존 checkpoint에서 `--resume` 또는 `--init-checkpoint`로 시작한 모델을 독립 test 모델이라고 부르기.

새 v2 benchmark는 random initialization에서 처음부터 학습한다. 기존 checkpoint는 데모와 회귀 비교용으로만 보관한다.

---

## 3. 별도 test 데이터 상태와 다운로드 계획

AI Hub 공개 트리에는 `3.Test`가 없고 `1.Training`, `2.Validation`만 있다. 따라서 이 프로젝트에서 “별도 test”는 AI Hub의 공식 `2.Validation/REAL/WORD`를 의미한다.

### 3.1 BiLSTM keypoint 최종 test

필요 파일:

| 내용 | fileKey | 크기 |
|---|---:|---:|
| Validation REAL/WORD morpheme | 39478 | 14 MB |
| Validation REAL/WORD keypoint | 39479 | 21 GB |

현재 이 두 파일에서 선별한 REAL17·REAL18 데이터는 이미 로컬에 있다.

```text
/home/modeep/aaa/sms-data/raw/metadata/validation/morpheme/17
/home/modeep/aaa/sms-data/raw/metadata/validation/morpheme/18
/home/modeep/aaa/sms-data/raw/keypoints-selected/REAL17
/home/modeep/aaa/sms-data/raw/keypoints-selected/REAL18
```

그러므로 keypoint BiLSTM 최종 test를 위해 21 GB ZIP을 다시 받을 필요는 없다. 먼저 실제 파일 수와 metadata-keypoint 대응을 재검증한다. 누락 또는 손상이 있을 때만 fileKey 39478/39479를 재다운로드한다.

재다운로드가 필요할 때의 예시:

```bash
tmux new -s aihub-validation
aihubshell -mode d -datasetkey 103 -filekey 39478
aihubshell -mode d -datasetkey 103 -filekey 39479
```

AI Hub Shell의 실제 저장 경로와 옵션은 실행 전에 `aihubshell -help` 및 현재 file tree로 다시 확인한다. SSH가 끊겨 ZIP이 잘리는 일을 피하도록 tmux 안에서 한 fileKey씩 받고, 다운로드 후 반드시 ZIP central directory를 검증한다.

검증 예시:

```bash
python3 -m zipfile -t /absolute/path/to/downloaded.zip
```

검증이 실패한 ZIP은 선택 추출에 사용하지 않는다.

### 3.2 원본 MP4 기반 별도 test

MediaPipe zero-shot, RGB overlay, 실제 영상 재생 검수까지 하려면 Validation 원천 영상이 추가로 필요하다.

| 내용 | fileKey | 크기 |
|---|---:|---:|
| Validation REAL/WORD video | 39483 | 118 GB |

이 ZIP 전체를 영구 보관할 필요는 없다. 디스크 여유와 AI Hub 권장 임시 공간을 확인한 후 내려받고, target 50개 및 REAL17·REAL18에 해당하는 MP4만 선택 추출한 뒤 ZIP 삭제 여부를 사용자가 결정한다.

권장 저장 위치:

```text
/home/modeep/aaa/sms-data/raw/mp4-test-official/REAL17
/home/modeep/aaa/sms-data/raw/mp4-test-official/REAL18
```

주의:

- fileKey 39483은 118 GB라 다운로드·병합·검증·압축 해제 중 그보다 훨씬 큰 임시 공간이 필요할 수 있다.
- 현재 보유한 `select_mp4_from_zip.py`는 ZIP central directory가 정상인 파일에만 사용할 수 있다.
- 이전 Training MP4 ZIP 두 개는 중간에 끊겨 `BadZipFile`이 발생한 적이 있다. 파일 앞부분이 `PK`여도 끝의 central directory가 없으면 정상 ZIP이 아니다.
- MP4는 BiLSTM keypoint test 자체에는 필요하지 않다. 우선순위는 keypoint split v2 재구성이다.

---

## 4. 다음 Codex가 구현할 코드 변경

### 4.1 manifest에 원본 partition 보존

현재 manifest에는 `split`만 있고 AI Hub 원본의 Training/Validation 구분이 명시적으로 남지 않는다. 다음 필드를 추가하는 것을 권장한다.

```text
dataset_partition: train | validation
```

`build_manifest.py` 변경 요구사항:

1. metadata 경로의 `/train/` 또는 `/validation/`을 읽어 `dataset_partition`을 기록한다.
2. 경로 문자열 추론만 숨겨서 사용하지 말고, 추론 실패 시 오류를 내거나 CLI로 명시하게 한다.
3. REAL01~16은 train, REAL17~18은 validation인지 QA한다.
4. manifest summary에 partition별 sample/signer/label count를 기록한다.
5. 기존 `sample_id`, `word_id`, `signer_id`, `angle`, `utterance_group`, `feature_source`는 그대로 보존한다.

### 4.2 split protocol v2 구현

`split_manifest.py` 변경 요구사항:

1. 기존 `FIXED_SPLIT_V1`은 재현성을 위해 삭제하지 않는다.
2. 새 `FIXED_SPLIT_V2` 또는 `--protocol official-validation-test-v2`를 추가한다.
3. v2에서 `dataset_partition=validation`인 모든 row는 무조건 `test`로 배정한다.
4. `dataset_partition=train`에서 REAL06/REAL08만 val, 나머지는 train으로 배정한다.
5. 기대 signer 집합이 다르면 조용히 random split하지 말고 오류를 낸다.
6. 아래 leakage를 모두 검사한다.

```text
train ∩ val signer = 0
train ∩ test signer = 0
val ∩ test signer = 0
utterance_group overlap = 0
sample_id duplicate = 0
test source partition = validation only
train/val source partition = train only
각 split에 50 class 존재
각 split에 D/F/L/R/U 존재
```

7. `split_version`을 shard metadata와 checkpoint에 실제로 저장한다.
8. `build_shards.py`가 module constant 하나를 무조건 기록하지 말고 manifest 또는 split JSON의 실제 version을 받도록 개선한다.

### 4.3 테스트 추가

최소 테스트:

- 원본 partition이 manifest에 정확히 기록되는 테스트.
- Validation signer가 train/val에 들어가면 실패하는 테스트.
- Training signer가 test에 들어가면 실패하는 테스트.
- v2 signer와 sample count가 4,615/670/670인지 확인하는 테스트.
- split별 50 class와 5 angles coverage 테스트.
- checkpoint와 shard의 split version이 다르면 평가를 거부하는 테스트.

### 4.4 새 산출물은 기존 산출물과 분리

기존 결과를 덮어쓰지 않는다. 권장 이름:

```text
/home/modeep/aaa/sms-data/manifests/real50.partitioned-v2.csv
/home/modeep/aaa/sms-data/manifests/real50.official-test-v2.csv
/home/modeep/aaa/sms-data/manifests/split-official-test-v2.json
/home/modeep/aaa/sms-data/derived/common2d-official-test-v2-t15
/home/modeep/aaa/sms-data/derived/common2d-official-test-v2-t30
/home/modeep/aaa/sms-data/derived/common2d-official-test-v2-t45
/home/modeep/aaa/sms-data/derived/common2d-official-test-v2-t60
/home/modeep/aaa/sms-data/runs/official-test-v2/<frame-length>/seed-<seed>
```

---

## 5. 새 benchmark 실행 순서

아래 순서를 바꾸지 않는다.

### Gate A — 데이터와 split

1. 현재 raw metadata/keypoint 무결성을 재확인한다.
2. partition field가 포함된 manifest를 생성한다.
3. official-test-v2 split을 생성한다.
4. 정확히 train 4,615 / val 670 / test 670인지 확인한다.
5. signer/group overlap 0, class 누락 0, angle 누락 0을 확인한다.
6. test row가 전부 REAL17/18이며 `dataset_partition=validation`인지 확인한다.

하나라도 실패하면 학습하지 않는다.

### Gate B — shard

T15, T30, T45, T60을 동일 조건으로 각각 만든다.

공통 조건:

- common2d schema.
- annotation crop + context 4 frames.
- label map 동일.
- augmentation은 shard가 아니라 train loader에서만 적용.
- validation/test에는 augmentation 없음.
- 5각도 모두 포함.
- accepted 5,955, excluded 0이 목표.
- split별 50 class가 모두 있어야 한다.
- NaN/Inf 0.

### Gate C — 모델 선택

각 frame 길이에 seed 42/123/2026을 적용한다.

```text
T15 × 3 seeds
T30 × 3 seeds
T45 × 3 seeds
T60 × 3 seeds
= 총 12 runs
```

모델 선택의 1차 지표는 validation macro-F1의 seed 평균이다.

함께 확인할 항목:

- macro-F1 mean ± std.
- class별 recall, 특히 최소 recall.
- 모든 class recall 0.80 이상 여부.
- signer별 macro-F1.
- angle별 macro-F1 및 최대 편차 10%p 이하 여부.
- confusion matrix.
- ECE.
- batch=1 p50/p95 latency.

동률이면 다음 순서를 권장한다.

1. class 최소 recall이 높은 모델.
2. seed 표준편차가 낮은 모델.
3. ECE가 낮은 모델.
4. target frame이 짧고 latency가 낮은 모델.

현재 T45 seed42의 0.9711은 과거 split 결과일 뿐 새 후보와 직접 합쳐 평균 내지 않는다.

### Gate D — final test 한 번

frame length, seed 정책, checkpoint 선택 규칙이 완전히 고정된 후에만 실행한다.

예상 실행 형태:

```bash
cd /home/modeep/aaa/sms_server
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.evaluate \
  --data /home/modeep/aaa/sms-data/derived/common2d-official-test-v2-t45 \
  --checkpoint /home/modeep/aaa/sms-data/runs/official-test-v2/t45/seed-42/best.pt \
  --split test \
  --output /home/modeep/aaa/sms-data/runs/official-test-v2/final-test
```

위 경로와 T45/seed42는 예시다. validation 비교가 끝나기 전에 그대로 실행하지 않는다.

최종 보고 항목:

- test loss, accuracy, macro precision/recall/F1.
- class별 precision/recall/F1/support.
- signer REAL17/REAL18별 macro-F1.
- angle별 macro-F1.
- WORD ID별 결과.
- confusion matrix.
- ECE.
- latency.
- 사용한 manifest hash, split version, shard metadata, checkpoint hash.

---

## 6. 실행 환경과 제약

- Python: 3.10.12.
- 프로젝트 root의 `.venv`에 CPU PyTorch 2.9.1 환경을 구성했다.
- 물리적으로 TITAN Xp 2개가 보이지만 현재 컨테이너에는 `/dev/nvidia*`가 전달되지 않았다.
- `nvidia-smi`가 실패하고 CUDA를 사용할 수 없다.
- 기존 T45 한 run은 CPU로 완료했다.
- 12-run benchmark는 GPU device가 노출된 환경에서 실행하는 것이 현실적이다.
- GPU가 복구되기 전에는 코드/split/shard QA까지 진행하고, 정식 12 runs를 CPU로 무리하게 시작하지 않는다.

학습 명령 예시:

```bash
cd /home/modeep/aaa/sms_server
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.train \
  --data /home/modeep/aaa/sms-data/derived/common2d-official-test-v2-t45 \
  --output /home/modeep/aaa/sms-data/runs/official-test-v2/t45/seed-42 \
  --epochs 60 \
  --batch-size 128 \
  --seed 42 \
  --device cuda
```

CUDA가 실제로 사용 가능한지 먼저 확인한다.

```bash
.venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
```

---

## 7. 아직 완료하지 않은 항목

- official-test-v2 manifest/split 코드 구현.
- 새 split 단위 테스트.
- 새 split의 T15/T30/T45/T60 shard 생성.
- 4 frame lengths × 3 seeds 학습.
- 새 validation 기반 최종 모델 선택.
- REAL17/18 official final test.
- Validation MP4 fileKey 39483 다운로드와 target 선택 추출.
- RGB MP4 위 AI Hub landmark overlay 검증.
- 동일 MP4의 AI Hub keypoint 대 MediaPipe zero-shot 비교.
- `팔`, `왼쪽`, `가능`, `불가능` confusion 원인 분석.
- unknown/background를 포함한 51-class 모델.
- FAR, FRR, false activations/min, event recall 평가.
- MediaPipe/SMS 데이터 fine-tuning.
- ONNX 및 streaming 검증.

---

## 8. 저장소 상태와 주의사항

현재 작업은 아직 commit되지 않았고 수정·추가 파일이 다수 있다. 다음 Codex는 시작하자마자 `git status --short`와 diff를 확인해야 한다.

주의:

- 사용자의 기존 문서와 데이터 파일을 임의로 삭제하지 않는다.
- `/home/modeep/aaa/sms-data`는 저장소 밖이며 Git으로 관리되지 않는다.
- 새 manifest/shard/run은 반드시 새 이름으로 만들고 기존 `-v2` 결과를 덮어쓰지 않는다.
- `common2d-e0-t30`은 과거 30fps 고정 crop 실패 기록이다. 정상 E0 결과는 `common2d-e0-t30-v2`다.
- `bilstm-common2d-t45-seed42-cpu`는 NPZ 반복 압축 해제 병목 때문에 중단한 run이다. 실제 중간 성능 결과는 `bilstm-common2d-t45-seed42-cpu-v2`다.
- 복구 ZIP이나 대용량 원천 ZIP 삭제는 정확한 대상과 백업 필요 여부를 확인한 후 사용자 승인 아래 수행한다.

현재 변경 파일 확인:

```bash
cd /home/modeep/aaa/sms_server
git status --short
git diff --stat
```

---

## 9. 다음 Codex의 권장 첫 작업

1. `how to train3.md`, `BiLSTM test.md`, 이 문서를 읽는다.
2. `git status --short`로 현재 변경을 보존한다.
3. 단위 테스트 12개가 여전히 통과하는지 확인한다.
4. `real50.csv`의 metadata 경로를 이용해 `dataset_partition` 통계를 출력한다.
5. `build_manifest.py`와 `split_manifest.py`에 official-test-v2를 구현한다.
6. 새 테스트를 추가하고 통과시킨다.
7. 새 manifest/split summary가 4,615/670/670인지 확인한다.
8. `BiLSTM test.md`에 새 protocol 변경과 검증 결과를 단계별로 기록한다.
9. 그 다음에만 새 shard를 생성한다.
10. GPU 사용 가능 여부를 확인한 뒤 12-run benchmark를 시작한다.

이 작업의 완료 조건은 단순히 높은 validation 점수가 아니다. **AI Hub 공식 Validation을 한 번도 학습에 사용하지 않은 새 모델**이 고정된 protocol로 최종 test를 통과하고, 그 과정과 산출물이 재현 가능하게 기록돼야 한다.
