# 다중 모델·파인튜닝·문장 단위 수어 비교 개발 및 검증 기록

- 작성일: 2026-10-06 (Asia/Seoul)
- 기준 문서: `LSTM progess1.md` (저장소에 존재하는 실제 파일명)
- 관련 설계 문서: `how to benchmark and make a sequence.md`
- 목적: 고립 단어 모델 구조 비교, 동일 도메인 파인튜닝 비교, 문장 단위 연속수어 인식/번역 평가를 재현 가능한 하나의 흐름으로 만든다.

## 1. 최종 상태 요약

| 항목 | 상태 | 검증 결과 |
|---|---|---|
| official-test-v2 partition 보존 | 완료 | Training 5,285 / Validation 670 |
| signer-disjoint v2 split | 완료 | train 4,615 / val 670 / test 670 |
| split 누출 방지 | 완료 | signer/group overlap 0, test는 REAL17/18 및 Validation만 사용 |
| 고립 단어 다중 모델 | 완료 | BiLSTM, TCN, Transformer, ST-GCN 공통 학습/평가 인터페이스 |
| 고립 단어 파인튜닝 | 완료 | 동일 구조 checkpoint 초기화, encoder 동결 기간 설정, 출처 기록 |
| 비교 결과 집계 | 완료 | 동일 data/split/frame/seed가 아니면 집계를 거부하고 mean±std 생성 |
| 문장 단위 모델 | 완료 | variable-length feature + CTC, greedy decoding, gloss WER/S/D/I |
| 문장 encoder 파인튜닝 | 완료 | 고립 단어 checkpoint의 encoder를 CTC 모델로 전이 |
| 한국어 번역 평가 | 완료 | 외부 gloss-to-Korean 결과에 CER, exact match, BLEU-4 계산 |
| 자동 테스트 | 완료 | `25 passed` |
| 기존 BiLSTM 회귀 평가 | 완료 | val macro-F1 0.9711238445 재현 |
| 실제 문장 성능 수치 | 미측정 | 연속 문장 feature/정답 gloss/Korean reference 데이터가 없음 |
| official REAL17/18 최종 test | 미실행 | 후보 선택 전 test를 열지 않는 원칙을 유지 |

중요: 아래 1-epoch 10-class 결과는 코드 경로를 검증하는 smoke test다. 모델 순위를 판단하는 정식 성능 결과가 아니다. 정식 비교는 official-test-v2 shard와 동일한 seed 42/123/2026, 동일한 탐색 예산으로 다시 수행해야 한다.

## 2. 데이터 누출 방지 구현과 실제 검증

### 2.1 manifest 변경

`build_manifest.py`가 metadata 경로에서 다음 값을 명시적으로 기록한다.

```text
dataset_partition=train | validation
```

경로에 partition이 없거나 train/validation이 동시에 나타나면 오류를 낸다. 실제 전체 manifest 재생성 결과:

```text
samples: 5,955
labels: 50
WORD IDs: 68
signers: 18
angles D/F/L/R/U: 각 1,191
dataset_partition=train: 5,285
dataset_partition=validation: 670
metadata-keypoint set 차이: 0
```

### 2.2 official-test-v2 split

새 protocol 이름:

```text
official-validation-test-v2
split_version=aihub-official-validation-test-v2
```

실제 배정:

| split | 원본 partition | signer | 표본 |
|---|---|---|---:|
| train | train | REAL01~05, REAL07, REAL09~16 | 4,615 |
| val | train | REAL06, REAL08 | 670 |
| test | validation | REAL17, REAL18 | 670 |

검증된 불변 조건:

- train/val/test signer overlap 0.
- train/val/test utterance group overlap 0.
- sample ID 중복 0.
- train/val은 AI Hub Training만 허용.
- test는 AI Hub Validation만 허용.
- 모든 split에 50 class가 존재.
- 모든 split에 D/F/L/R/U가 존재.
- 기대 signer 집합이 아니면 무작위 split으로 대체하지 않고 실패.

산출물은 외부 데이터 디렉터리가 이 세션에서 읽기 전용이어서 저장소 아래에 생성했다.

```text
ai/artifacts/official-test-v2/real50.partitioned-v2.csv
ai/artifacts/official-test-v2/real50.official-test-v2.csv
ai/artifacts/official-test-v2/split-official-test-v2.json
```

SHA-256:

```text
ec8387c1490fb07d36362be73d5806ad939761321fe7bab1bed4fb4a854bb386  real50.partitioned-v2.csv
7fecc1d1a65dcc3e997b27bcadcd8491906e275129d19892e4696dfae824de64  real50.official-test-v2.csv
3abe9a908582396f26083914248d4c1a3c6fb66846d51ed2b49581c791ae1199  split-official-test-v2.json
```

새 shard는 실제 manifest의 `split_version`을 metadata와 각 NPZ에 저장한다. 평가 시 checkpoint와 dataset의 split version이 다르면 실행을 거부한다. 기존 v1 shard는 명시적인 legacy 호환만 허용한다.

## 3. 고립 단어 모델 비교 구현

공통 입력은 `[batch, frames, 465]` common2d feature이며 모든 모델은 동일한 `forward(features, frame_mask)` 계약을 사용한다.

| 모델 | 구현 요약 |
|---|---|
| BiLSTM | 기존 양방향 LSTM + attention pooling, 과거 checkpoint key 호환 유지 |
| TCN | dilated residual temporal convolution + masked attention pooling |
| Transformer | sinusoidal position + Transformer encoder + masked attention pooling |
| ST-GCN | canonical74 xy/velocity/mask graph convolution + temporal convolution |

ST-GCN graph에는 양손 21-point 연결, 손목-몸 wrist 연결, 얼굴/몸 연결을 사용한다. full 465 feature의 global projection도 결합하므로 graph branch만 사용하는 축소 입력 비교가 되지 않게 했다.

공통 학습 명령의 차이는 `--model`뿐이다.

```bash
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.train \
  --data /path/to/common2d-official-test-v2-t45 \
  --output /path/to/runs/t45/tcn/seed-42 \
  --model tcn --epochs 60 --batch-size 128 --seed 42 --device cuda
```

지원 값:

```text
--model bilstm | tcn | transformer | stgcn
```

각 checkpoint에는 model name/args, parameter count, split version, seed, optimizer/scheduler 상태를 저장한다. `evaluate.py`, `export.py`, `webcam_demo.py`도 새 모델 factory를 사용한다. model name이 없는 과거 checkpoint는 BiLSTM으로 읽는다.

### 3.1 공정 비교 집계

`cv_pipeline.benchmark`는 다음 값이 모든 run에서 같을 때만 결과를 집계한다.

```text
stage
data root
split_version
target_frames
epochs / batch size / early stopping
augmentation / encoder freeze epochs
model별 seed 집합
```

출력은 run별 JSON과 모델별 macro-F1 mean±std CSV/JSON이다. 중복된 model/seed 또는 서로 다른 seed 집합도 오류로 처리한다.

### 3.2 10-class 1-epoch smoke test

실행 조건:

```text
dataset: common2d-e0-t30-v2
classes: 10
seed: 42
hidden: 32
layers: 1
epochs: 1
augmentation: off
device: CPU
```

| model | val accuracy | val macro-F1 | parameters |
|---|---:|---:|---:|
| BiLSTM | 0.2143 | 0.1088 | 131,437 |
| TCN | 0.0952 | 0.0468 | 23,053 |
| ST-GCN | 0.0714 | 0.0136 | 25,021 |
| Transformer | 0.0238 | 0.0077 | 29,421 |

판정: 네 구조 모두 실제 shard를 읽고 forward/backward/checkpoint/집계까지 완료했다. 단 한 epoch, 축소 hidden, 단일 seed이므로 위 숫자로 우열을 판단하면 안 된다.

산출물:

```text
ai/artifacts/model-smoke/
```

## 4. 파인튜닝 구현과 비교 규칙

고립 단어 target-domain fine-tuning:

```bash
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.train \
  --data /path/to/mediapipe-target-domain-shards \
  --output /path/to/fine-tuned/tcn/seed-42 \
  --model tcn \
  --init-checkpoint /path/to/pretrained/tcn/seed-42/best.pt \
  --freeze-encoder-epochs 5 \
  --epochs 30 --seed 42
```

안전 조건:

- label map과 모델 구조가 다르면 실패.
- pretraining data root 자체를 fine-tuning 대상으로 다시 지정하면 실패.
- encoder 동결 여부가 epoch history에 기록됨.
- checkpoint에 원본 init checkpoint와 동결 epoch 수가 기록됨.
- 파인튜닝 전/후 결과는 `stage`가 달라 한 표에 자동 혼합되지 않음.

정식 비교에서는 모든 모델에 같은 target-domain signer, 표본 수, epoch, seed, 학습률 탐색 횟수를 부여한다. target-domain test signer는 파인튜닝 및 threshold 선택에 사용하지 않는다.

현재 로컬 MP4는 REAL01 정면 단어 영상 67개뿐이다. 한 signer만으로 train/val/test signer-disjoint fine-tuning 성능을 만들 수 없으므로 실제 파인튜닝 점수는 생성하지 않았다. 동일 signer를 임의로 나눠 높은 수치를 만드는 것은 배포 성능 근거가 될 수 없다.

## 5. 문장 단위 연속수어 구현

### 5.1 태스크 경계

이번 구현은 다음 두 단계를 분리한다.

```text
영상 feature → CTC → gloss sequence                 (연속수어 인식)
gloss sequence → 외부 한국어 생성기 → 한국어 문장   (번역)
```

CTC 모델만으로 한국어 번역 성능을 주장하지 않는다. 영상 encoder/CTC는 gloss WER로, 외부 한국어 생성 결과는 CER/exact match/BLEU-4로 별도 평가한다.

### 5.2 문장 manifest 계약

한 줄에 JSON object 하나를 저장하는 JSONL 형식이다.

```json
{"sample_id":"S001","signer_id":"P01","split":"train","features_path":"features/S001.npz","glosses":["나","숨차다","구급차","제발"],"korean_text":"숨이 차요. 구급차를 불러 주세요."}
```

feature NPZ:

```text
features: [T, 465] float32
frame_mask: [T] bool
```

loader 검증:

- sample ID 중복 금지.
- signer가 split 사이에서 겹치면 실패.
- vocabulary 밖 gloss가 있으면 실패.
- 유효 input frame 수가 target gloss 수보다 짧으면 실패.
- variable-length batch padding과 실제 input length를 분리.

### 5.3 CTC 학습과 isolated encoder 전이

```bash
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.train_sequence \
  --manifest /path/to/sentences.jsonl \
  --vocabulary ai/config/emergency50-labels.txt \
  --output /path/to/sentence-runs/tcn/seed-42 \
  --model tcn \
  --init-isolated-checkpoint /path/to/isolated-tcn/best.pt \
  --freeze-encoder-epochs 5 \
  --seed 42 --device cuda
```

고립 단어 classifier head와 attention pool은 전이하지 않고 frame encoder의 shape-compatible parameter만 CTC 모델에 로드한다. CTC blank ID는 0이고 gloss ID는 1부터 시작한다.

validation checkpoint 선택 기준은 낮은 gloss WER이다. 기록 지표:

```text
WER
substitution / deletion / insertion
sentence exact match
CTC loss
```

모델별 seed mean±std 집계:

```bash
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.benchmark_sequence \
  /path/to/bilstm/seed-42 /path/to/tcn/seed-42 /path/to/stgcn/seed-42 \
  --output /path/to/sentence-comparison
```

manifest, vocabulary, stage, seed 집합이 다르면 비교를 거부한다.

### 5.4 고정 test 및 한국어 평가

모델/seed 선택을 val에서 끝낸 뒤에만 test를 실행한다.

```bash
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.evaluate_sequence \
  --manifest /path/to/sentences.jsonl \
  --checkpoint /path/to/selected/best.pt \
  --split test \
  --output /path/to/final-sentence-test
```

외부 gloss-to-Korean 모델의 결과가 `{sample_id: prediction}` JSON으로 있을 때만 다음 옵션을 추가한다.

```text
--korean-predictions /path/to/korean-predictions.json
```

이때 한국어 reference가 없는 표본이나 prediction이 빠진 표본이 있으면 실패한다.

## 6. 검증 기록

### 6.1 자동 테스트

실행:

```bash
PYTHONPATH=ai/src .venv/bin/python -m compileall -q ai/src ai/tests
PYTHONPATH=ai/src .venv/bin/python -m pytest ai/tests -q
```

결과:

```text
25 passed in 1.54s
```

검증 범위:

- 4개 고립 단어 모델 output shape/finite value.
- 과거 BiLSTM checkpoint state key 호환.
- CTC repeat/blank collapse.
- WER substitution/insertion 계산.
- isolated encoder → CTC encoder 전이.
- v2 signer assignment와 partition 누출 차단.
- split별 angle coverage.
- metadata path partition 추론 실패 처리.
- checkpoint/dataset split version 불일치 평가 차단.
- 기존 adapter/preprocess/webcam helper 회귀 테스트.

### 6.2 기존 BiLSTM 회귀 평가

기존 v1 checkpoint를 기존 v1 validation에서 다시 평가했다. official v2 test에는 사용하지 않았다.

```text
samples: 1,005
accuracy: 0.9651741294
macro precision: 0.9720066511
macro recall: 0.9726666667
macro-F1: 0.9711238445
ECE: 0.1034781760
CPU batch=1 latency: p50 3.65 ms, p95 4.73 ms
```

기존 보고서의 macro-F1 0.9711과 일치하므로 모델 factory 전환이 과거 BiLSTM 추론을 깨지 않았다고 판정했다.

산출물:

```text
ai/artifacts/regression-eval-bilstm-v1/
```

## 7. 아직 성능 수치를 만들지 않은 이유

### official v2 정식 모델 순위

현재 환경은 PyTorch CPU build이며 CUDA device가 없다. 50-class × 4 frame lengths × 3 seeds × 4 models는 이 세션에서 정식 완료하기에 부적절하다. 또한 v2 shard는 아직 만들지 않았다. 이번 1-epoch 결과를 정식 순위로 승격하지 않는다.

### 실제 MediaPipe 파인튜닝 순위

REAL01 한 signer의 정면 MP4 67개만 있다. signer-independent target-domain validation/test를 구성할 수 없다.

### 문장 단위 성능

연속 문장 feature, 문장별 gloss sequence, signer-disjoint split, 한국어 reference가 없다. 고립 단어 clip을 단순 연결해 만든 합성 문장은 coarticulation, movement epenthesis, hold deletion을 포함하지 않으므로 실제 문장 성능으로 보고하지 않는다.

## 8. 다음 실행 순서

1. `real50.official-test-v2.csv`로 T15/T30/T45/T60 shard를 새 경로에 생성한다.
2. 각 frame length에서 BiLSTM/TCN/Transformer/ST-GCN × seed 42/123/2026을 학습한다.
3. validation macro-F1 mean±std, 최소 class recall, angle/signer 편차, latency로 구조와 frame length를 선택한다.
4. 여러 target-domain signer의 MediaPipe 고립 단어 데이터를 train/val/test로 수집한다.
5. 모든 구조를 같은 데이터와 예산으로 파인튜닝하고 zero-shot 대비 개선량도 기록한다.
6. 짧은 응급 연속 문장을 여러 signer에게서 수집하고 frame NPZ + gloss sequence + Korean reference JSONL을 만든다.
7. CTC from-scratch와 isolated-encoder fine-tuning을 각각 비교한다.
8. 모든 선택을 val에서 고정한 뒤 official isolated test와 sentence test를 각각 한 번 실행한다.

이번 단계의 완료 범위는 “비교 가능한 코드와 누출 방지 검증”이다. 실제 문장 데이터가 없는 상태에서 임의의 번역 점수를 만들지 않았고, official REAL17/18 test도 열지 않았다.
