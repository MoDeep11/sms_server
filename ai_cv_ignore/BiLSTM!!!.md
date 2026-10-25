# 문장 수어 → gloss sequence BiLSTM 개발 완료·후속 실행 인계서

- 작성일: **2026-10-21 (Asia/Seoul)**
- 기준 계획: [BiLSTM_new-word_sentence.md](/home/modeep/aaa/sms_server/BiLSTM_new-word_sentence.md)
- 작업 위치: `/home/modeep/aaa/sms_server`
- 브랜치: `codex/bilstm-sentence-translation`
- 개발 전 보존 커밋: **`c9aa3ce` — chore(ai): 문장 BiLSTM 개발 전 기존 작업 보존**
- 이전 단어 baseline 커밋: `06b8ff0`
- 코드 계약: `sentence-bilstm-ctc-v2`

## 1. 이번 작업의 완료 범위

**문장 전체 수어를 입력받아 단어 단위 gloss sequence를 출력하는 BiLSTM-CTC 개발을 진행했다. 모델 학습·validation·test는 실행하지 않았다.** 사용자의 요청에 따라 데이터 다운로드를 기다리는 상태로 인계한다.

구현한 경로는 주석→manifest→전체 문장 feature→BiLSTM-CTC 학습/재개→gloss 추론→검증/최종 평가→TorchScript export다. 현재 새 문장 모델 checkpoint와 실제 문장 성능 수치는 없다. 코드 구현 완료와 실행 검증 완료를 구분해야 한다.

이번에 수행한 점검은 Python AST 구문 검사, 명령행 `--help`를 통한 import·옵션 연결 확인, Git 공백 검사다. **모델 생성·forward/backward·데이터 feature 변환·학습·평가·pytest·export는 실행하지 않았다.** 새 인수 테스트는 작성만 했다. 기존에 존재하던 단어 모델 성능을 문장 모델 성능으로 보고하지 않는다.

기존 단어 분류기와 checkpoint를 보존했다. 고립 단어용 `GlossLSTM.encode()`/attention pooling 경로는 유지하고, 문장 경로는 `encode_sequence()`로 분리했다. 데이터 다운로드·압축·삭제 도구는 이번 개발에서 실행하지 않았다.

## 2. 모델과 입출력 계약

```text
문장 전체 canonical74 xy [T,74,2] + landmark_mask [T,74]
  → common2d feature float32 [T,465]
  → batch 뒤쪽 padding / time mask [B,T]
  → LayerNorm(465)
  → packed 2층 양방향 BiLSTM(hidden=256, dropout=0.3)
  → 시간별 표현 [B,T,512]
  → Linear(512,319)
  → CTC(blank=0, gloss=1..318)
  → greedy 또는 prefix beam decoding
  → predicted_glosses 배열
```

- 문장 길이를 T45로 줄이거나 단어 crop을 이어 붙이지 않는다.
- 학습 CLI는 `--model bilstm`만 허용한다. Transformer/TCN을 대신 학습하지 않는다.
- attention pooling/고립 단어 classifier는 문장 CTC 경로에서 사용하지 않고 optimizer 대상에서도 제외한다.
- time mask는 실제 시간 위치를 나타낸다. 검출 실패 프레임도 시간에는 남기고 landmark mask로 구분한다.
- `[아프다, 아프다, blank, 아프다]` 경로는 `["아프다", "아프다"]`다. blank를 제거한 후 최종 배열을 일괄 중복 제거하면 안 된다.
- 입력 T는 정답 길이 U와 인접 동일 gloss 쌍 수 R에 대해 `T >= U + R`이어야 한다.
- BiLSTM은 문장 전체를 이용하므로 문장 종료 후 결과를 반환한다. 현재 인터페이스는 명시적 시작/종료 방식이며 자동 문장 경계 검출기는 포함하지 않는다.
- 한국어 문장 생성·조사 삽입·한국어 어순 변환·CER/BLEU는 이 파이프라인의 목적이 아니다.

추론 출력 예시(형식 설명이며 실제 추론 결과가 아님):

```json
{"sample_id":"NIA_SL_SEN0056_REAL01_F","predicted_glosses":["지금","카드","충전","가능"]}
```

학습/평가 정답은 `glosses` 배열이다. 한국어 문장 정답 파일은 필요 없다. 추론 인터페이스에는 정답 gloss를 전달하지 않는다.

## 3. 가장 먼저 확인할 데이터 범위 차이

### 3.1 이 구현의 기본 어휘는 계획서의 318개

고정 snapshot:

```text
/home/modeep/aaa/sms_server/ai/config/sentence-friendly-v1-labels.txt
```

외부 원본:

```text
/home/modeep/aaa/sms-data/manifests/sentence friendly word-labels.txt
```

두 파일의 SHA-256:

```text
d800a57a2248eafd36f6523b7e16807ba5cb29b60ac5758c06c5058d216e6ed9
```

한 줄 한 gloss이며 파일 순서대로 ID 1~318을 부여한다. blank=0은 파일에 넣지 않는다. 파일 bytes hash와 별개로 정규화된 `gloss_to_id` 내용 hash도 manifest에 고정한다. 외부 파일은 변경하지 않고 저장소 안에 snapshot을 추가했다.

### 3.2 현재 다운로드 선별 프로필은 97개

기존 `SENTENCE_KEYPOINT_ALL_ANGLES.md`와 REAL01 추출 보고서에는 `new friendly labels.txt`와 `word-first-MVP.txt`의 합집합 97개가 기록돼 있다. 이 프로필은 `다리`를 제외하고 `눈/팔/찔리다` 문장은 의미 검수 전 보류한다. **318개 계획서의 전체 학습 자료를 다운로드한 것으로 간주하면 안 된다.**

다음 AI는 먼저 다운로드 완료 여부와 실제 라벨 support를 확인해야 한다. 선택지는 다음과 같다.

1. **본 계획대로 318개 모델을 진행:** 318개 어휘의 실제 문장을 충분히 확보하고 특이 표기·동음이의어 QA를 수행한다. 기존 선별 도구는 별도의 97개 프로필과 고정 제외 규칙을 가지므로 파일명만 318개 목록으로 바꿔 실행했다고 전체 318개 coverage가 보장되지 않는다. 필요한 선별 범위를 검토해야 한다.
2. 데이터 범위를 97개로 바꾸기로 별도로 결정한 경우: 새 vocabulary 파일·새 dataset version·새 run 디렉터리로 진행하고 해당 결과를 97개 실험으로 보고한다. 기존 318개 파일을 덮어쓰거나 일부 정답 token을 지워 맞추면 안 된다.

정식 학습기는 train에서 support가 0인 gloss가 있으면 중단한다. 다운로드가 부족하다는 오류를 없애려고 임의로 해당 검사를 제거하지 않는다. `--diagnostic-samples`만 소규모 overfit 확인을 위해 support 0을 허용하며 최종 평가 대상에서 차단된다.

## 4. 데이터와 분할 계약

| 구분 | signer | 용도 |
|---|---|---|
| train | REAL01~16 중 REAL06/08 제외, 14명 | 어휘 support·모델 학습 |
| val | REAL06, REAL08 | epoch·decoder·설정 선택 |
| test | REAL17, REAL18 | 설정 고정 후 최종 평가 |

- signer·`SEN ID + signer` 그룹·복수 angle은 split을 넘지 않는다.
- 동일 촬영의 5각도는 독립 발화 5개로 보고하지 않는다.
- OOV token을 정답에서 삭제하지 않는다. train/val loss에서는 문장 전체를 제외하고 제외율을 기록한다.
- full-domain 평가에서는 OOV 정답을 원문대로 보존하고 target ID 없이 추론·WER 채점을 수행한다.
- 기존 선별 프로필로 원천 문장 자체가 제외된 경우에는 원천 전체 full-domain 평가가 불가능하다. 보고서의 coverage 분모는 **생성한 manifest**이며 전체 AI Hub 모집단과 같다고 주장하지 않는다.
- strict unseen-composition 실험은 이번 기본 signer 분할과 별도다. 같은 gloss 조합이 모든 signer의 train에서 제거된 별도 manifest·vocabulary version을 먼저 설계해야 한다. 이번 코드만으로 조합 독립성을 주장하지 않는다.

예상 입력 경로(다운로드 완료를 보장하는 목록이 아님):

```text
/home/modeep/aaa/sms-data/raw/sentence/metadata/
  train/morpheme/...
  validation/morpheme/...
/home/modeep/aaa/sms-data/raw/sentence/keypoints-selected/REALxx/...
/home/modeep/aaa/sms-data/raw/sentence/keypoints-archives/REALxx.tar.zst
/home/modeep/aaa/sms-data/raw/sentence/keypoints-archives/REALxx.verified.json
/home/modeep/aaa/sms-data/manifests/sentence-realxx-all-angles-extraction.json
```

metadata의 `train`/`validation` 파티션과 signer가 맞는지 검사한다. 원천에서 Validation인 REAL17/18을 이 프로젝트의 test로 쓴다. `source_path`가 없으면 feature 제작 전에 중단한다.

## 5. 구현 파일과 주요 동작

모든 Python 모듈은 `/home/modeep/aaa/sms_server/ai/src/cv_pipeline/` 아래에 있다.

| 파일 | 구현 내용 |
|---|---|
| `build_sentence_manifest.py` | 형태소 주석 시간순 정렬, QA, split, OOV, angle 간 정답 일치, source 결합, 어휘 hash와 버전 기록 |
| `build_sentence_features.py` | 전체 T를 유지하는 465차원 NPZ, 프레임 번호 연속성, 검출 gap·시간 QA, raw/MP4/압축 입력, 재개 |
| `model.py` | 기존 고립 단어 경로를 유지한 packed BiLSTM 문장 encoder |
| `sequence.py` | feature/manifest 계약, CTC 길이·greedy/beam·S/D/I/WER·encoder 전이 |
| `sentence_runtime.py` | 길이 bucketing, 데이터 사전 점검, 공식 signer 검사, RNG·환경·checkpoint 로딩 |
| `train_sequence.py` | BiLSTM 전용 학습, val WER 선택, early stopping, finite loss/gradient 검사, checkpoint·resume |
| `evaluate_sequence.py` | closed/full-domain gloss 평가, signer·angle·길이·source·gloss별 분석, 예측 JSONL·지연 기록 |
| `freeze_sequence_protocol.py` | validation 결과와 일치하는 checkpoint/decoder를 최종 test 전에 고정 |
| `sentence_session.py` | feature/MP4 추론, `start → append_landmarks → finish`, gloss 배열 반환 |
| `export_sequence.py` | 가변 B/T·length 입력의 packed BiLSTM TorchScript export |
| `benchmark_sequence.py` | content hash·학습 예산·중복 seed·동일 seed 집합을 검사한 결과 집계 |

### 5.1 feature와 hash 정책

feature builder는 **입력 manifest를 수정하지 않는다.** 각 NPZ 옆 `.meta.json`에 feature SHA-256, 원천 내용 hash, annotation/vocabulary hash, 길이, source, schema, 시간 정책, QA 설정을 저장한다. train/val feature만 만든 뒤 test feature를 추가해도 manifest hash가 바뀌지 않는다.

훈련 checkpoint에는 manifest/어휘 provenance와 train/val feature 집합 hash를 기록한다. validation evaluator는 선택 당시 feature 집합과 같은지 확인한다. Dataset은 로딩할 때 NPZ bytes hash를 검사한다. CTC 정렬 길이는 loss를 사용하는 train/val 사전 점검에서 검사하며, 평가 추론에서는 정답이 정렬 불가능해도 해당 문장을 제거하지 않고 채점한다. hash 확인 비용 때문에 전처리 후 저장 장치 I/O를 고려해야 한다.

`--resume` feature 제작은 완성된 NPZ+receipt 쌍의 hash·설정을 확인하고 재사용한다. 반쪽 파일·변경된 파일·`.partial` 충돌은 자동 덮어쓰지 않는다. 해당 sample의 원천과 중단 이유를 확인한 뒤 해당 산출물만 별도로 정리한다. 원본 삭제 기능은 없다.

기본 QA는 최대 18,000프레임, 관측 landmark가 있는 프레임 비율 0.5 이상, 완전 검출 실패 연속 30프레임 이하, keypoint 유효 fps 8~65다. 프레임은 0부터 연속이어야 한다. 이 값은 성능으로 검증된 최적값이 아니며 변경하면 새 설정을 기록한다. 수동 overlay·의미 검수는 별도로 필요하다.

### 5.2 압축본 사용

`REALxx.tar.zst`와 검증 영수증·추출 보고서를 결합해 sample source를 찾는다. feature 제작 시 압축본 hash를 대조하고 zstd stream을 읽어 한 clip씩 처리한다. 전체 JSON을 디스크에 복원하지 않는다. 시스템의 `zstd` 실행 파일이 필요하다.

이 경로는 기존 `archive_sentence_keypoints.py`가 만든, 각 clip의 frame member가 연속으로 모인 압축본을 대상으로 한다. 동일 clip이 떨어져 다시 나타나거나 frame이 중복/누락되면 중단한다. 모든 signer를 동시에 RAM에 올리지 않는다. 압축본 원문은 변경하지 않는다.

### 5.3 학습·재개

기본값은 hidden 256, 2층, dropout 0.3, AdamW lr 3e-4/weight decay 1e-4, batch 16, 최대 60epoch, patience 10, clipping 1.0이다. 길이별 묶음 안에서 epoch별 seed로 shuffle하며 표본을 버리지 않는다.

`CTCLoss(zero_infinity=False)`를 사용한다. 불가능한 정렬·비정상 loss/gradient는 오류로 중단하여 숨기지 않는다. 학습 실패 시 sample ID를 확인한다. 기본 augmentation은 넣지 않았다. coordinate jitter/dropout/sampling 대조 실험은 baseline 검증 후 별도 실험으로 진행한다.

`last.pt`/`best.pt`에는 모델, optimizer, epoch, history, early-stopping 상태, Python/NumPy/Torch/CUDA RNG, 데이터 hash, 설정, 전이 이력이 들어간다. `last.pt` 재개는 **완료된 epoch 다음부터**이며 중단된 epoch의 batch 위치를 복구하지는 않는다. 같은 run의 `best.pt`를 보존하고 같은 설정·환경·feature 집합을 사용해야 한다. resume 동등성의 실제 실행 검사는 아직 하지 않았다.

### 5.4 선택적 단어 모델 warm-start

기본은 scratch다. 선택적으로 다음 정정 49-label baseline의 encoder만 전이할 수 있다.

```text
/home/modeep/aaa/sms_server/ai/artifacts/word49-semantic-official-v1/runs/bilstm-t45-seed42/best.pt
```

원천 checkpoint SHA-256:

```text
eed53965cf6edfb6b27eccafe297c2d6b4c5876c3c24ac4fc0edc4a417c0d048
```

source/target label map 일치 조건을 제거하고 encoder의 모든 필수 key·shape를 검사한다. 49개 classifier와 attention은 전이하지 않고 318개 CTC head를 새로 학습한다. source의 train signer가 공식 train 14명 안에 있는지 증거를 요구하고 hash·전이 key를 기록한다. REAL17/18을 학습한 구형 50-label checkpoint는 초기값으로 사용하지 않는다.

## 6. 다음 AI의 실행 순서 — 아래 명령은 이번에 실행하지 않음

### 6.1 환경과 입력을 먼저 준비

기존 루트 가상환경 `.venv`를 사용한다. Python 3.10~3.12, NumPy, Torch, 기본 의존성은 `ai/pyproject.toml`을 따른다. MP4 경로에는 MediaPipe/OpenCV, 압축 경로에는 시스템 zstd가 추가로 필요하다. GPU 사용 가능 여부는 학습 전에 직접 확인한다. 이전 환경 기록은 CPU PyTorch였으므로 `--device cuda`를 가정하지 않는다.

이하 명령의 기본값은 `--device auto`다. 출력 폴더가 이미 있다면 새 버전을 사용한다. 기존 결과를 덮어쓰지 않는다.

### 6.2 다운로드·어휘 QA 후 manifest 생성

**3절의 318/97 차이를 해결한 뒤** 실행한다. raw와 압축본을 함께 공급할 수 있으며 같은 sample이 있으면 raw를 우선한다.

```bash
cd /home/modeep/aaa/sms_server
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.build_sentence_manifest \
  --metadata-root /home/modeep/aaa/sms-data/raw/sentence/metadata \
  --vocabulary ai/config/sentence-friendly-v1-labels.txt \
  --keypoint-root /home/modeep/aaa/sms-data/raw/sentence/keypoints-selected \
  --archive-root /home/modeep/aaa/sms-data/raw/sentence/keypoints-archives \
  --extraction-reports /home/modeep/aaa/sms-data/manifests \
  --angles D F L R U \
  --output ai/artifacts/sentence-friendly-v1/data/sentences.jsonl
```

존재하지 않는 선택 입력 경로는 옵션에서 빼거나 정확한 경로로 수정한다. `sentences.report.json`의 rejected/missing/OOV/split 수를 확인한다. 기본값은 source가 없는 주석도 manifest에 남겨 feature 제작 전에 누락을 드러낸다.

의도적으로 source 보유 부분집합 실험을 하려면 `--available-only`를 명시할 수 있다. 이 경우 missing 목록과 coverage 손실이 보고서에 남는다. 축소된 모집단이라는 사실을 이후 결과에도 적는다. 이 옵션은 318개 train support 부족을 해결해 주지 않는다.

### 6.3 train/val feature 제작과 입력 사전 점검

```bash
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.build_sentence_features \
  --manifest ai/artifacts/sentence-friendly-v1/data/sentences.jsonl \
  --splits train val
```

중단 후 완성된 산출물을 유지하며 재개할 때는 같은 옵션에 `--resume`을 추가한다. full-domain val까지 평가하려면 `--include-oov`도 명시한다. 기본 feature 제작은 train/val OOV를 제외한다. test feature/keypoint는 별도 명시 전까지 읽지 않는다.

```bash
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.train_sequence \
  --manifest ai/artifacts/sentence-friendly-v1/data/sentences.jsonl \
  --vocabulary ai/config/sentence-friendly-v1-labels.txt \
  --output ai/artifacts/sentence-friendly-v1/runs/bilstm/seed-42 \
  --preflight-only
```

`--preflight-only`는 train/val feature를 전부 읽고 dtype·hash·CTC 길이·support를 검사하지만 모델을 만들거나 학습하지 않는다. **이 명령도 이번 개발에서는 실행하지 않았다.** 표본이 길면 batch를 줄이고 기준을 고정한다. 이후 실제 영상/landmark overlay 10개 이상을 통해 손 좌우·얼굴/몸 매핑·시간축·정답 의미를 확인한다.

### 6.4 소규모 overfit·인수 테스트

먼저 새 코드의 인수 테스트를 실행한다(이번에는 미실행).

```bash
PYTHONPATH=ai/src .venv/bin/python -m pytest -q \
  ai/tests/test_sequence.py ai/tests/test_sentence_bilstm.py ai/tests/test_word49_baseline.py
```

새 테스트는 BiLSTM padding 불변성, blank로 분리된 반복, CTC 길이, OOV reference 보존, feature 변조 거부, signer 누출 거부, 49→318 encoder 전이, test feature 추가 후 manifest 불변성, bucketing, TorchScript 가변 길이 일치, 압축 stream을 다룬다. zstd가 없으면 압축 테스트가 skip되므로 실제 압축 경로를 사용할 환경에서는 설치 후 다시 실행한다.

별도 진단 run에서 20개 실제 train 문장으로 overfit을 확인한다.

```bash
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.train_sequence \
  --manifest ai/artifacts/sentence-friendly-v1/data/sentences.jsonl \
  --vocabulary ai/config/sentence-friendly-v1-labels.txt \
  --output ai/artifacts/sentence-friendly-v1/runs/diagnostic-overfit-20 \
  --model bilstm --diagnostic-samples 20 --batch-size 4 \
  --epochs 200 --early-stopping 50 --device auto
```

이 모드는 동일 train 부분집합을 재평가하며 로그의 `evaluation_partition`이 `train_subset_diagnostic`이다. `val_wer` 이름의 필드는 이 모드에서 진단용 train WER이며 **validation 결과가 아니다.** 기준 계획의 train WER≤0.05, 반복 보존, blank collapse 해소를 확인한다. 진단 checkpoint는 결과 집계·최종 protocol 생성에서 차단한다.

### 6.5 scratch 정식 학습

```bash
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.train_sequence \
  --manifest ai/artifacts/sentence-friendly-v1/data/sentences.jsonl \
  --vocabulary ai/config/sentence-friendly-v1-labels.txt \
  --output ai/artifacts/sentence-friendly-v1/runs/bilstm/seed-42 \
  --model bilstm --hidden-size 256 --num-layers 2 --dropout 0.3 \
  --epochs 60 --batch-size 16 --lr 0.0003 --weight-decay 0.0001 \
  --early-stopping 10 --seed 42 --device auto
```

seed 123, 2026은 `--seed`와 출력 디렉터리를 함께 바꿔 같은 고정 데이터로 실행한다. 단일 최고 seed만 골라 전체 결과처럼 보고하지 않는다. `--deterministic`은 결정적 연산을 요구하는 선택 옵션이며 장치에서 지원되지 않는 연산은 실패할 수 있다. 환경 변경 시 결과 동일성을 가정하지 않는다.

재개는 **위와 같은 설정**에 다음을 추가한다.

```text
--resume ai/artifacts/sentence-friendly-v1/runs/bilstm/seed-42/last.pt
```

동일한 `--output`이어야 하고 `best.pt`가 남아 있어야 한다. 새 실험과 resume를 혼동하지 않는다. seed/epoch budget/batch/device 등 설정이 다르면 재개를 거부한다.

warm-start 대조군은 새 출력 폴더를 사용하고 다음을 추가한다.

```text
--init-isolated-checkpoint ai/artifacts/word49-semantic-official-v1/runs/bilstm-t45-seed42/best.pt
--freeze-encoder-epochs 5
```

재개할 때 `--init-isolated-checkpoint`는 빼고 `--resume`을 사용하되 `--freeze-encoder-epochs 5` 등 나머지 설정을 유지한다. scratch와 전이 실험의 예산을 맞추고 `config.json`의 전이 hash·key·signer를 확인한다.

### 6.6 validation과 decoder 선택

```bash
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.evaluate_sequence \
  --manifest ai/artifacts/sentence-friendly-v1/data/sentences.jsonl \
  --checkpoint ai/artifacts/sentence-friendly-v1/runs/bilstm/seed-42/best.pt \
  --split val --scope closed --decoder greedy --batch-size 16 --device auto \
  --output ai/artifacts/sentence-friendly-v1/reports/seed-42-val-greedy
```

beam은 `--decoder beam --beam-width 10`으로 새 결과 폴더에 실행하고 val에서 선택한다. 구현은 매 프레임 전체 어휘를 고려하는 Python prefix search이므로 greedy보다 느릴 수 있다. 지연을 확인한다. full-domain val은 OOV feature를 준비한 다음 `--scope both`로 별도 평가한다.

저장 결과:

- `metrics.json`: corpus gloss WER, S/D/I 수·비율, gloss sequence 전체 exact match, coverage, signer/angle/gloss 수/source별 결과, gloss별 정렬 오류·recall.
- `predictions.jsonl`: sample ID, 원문 `reference_glosses`, `predicted_glosses`, OOV, 입력 길이와 정렬 오류.
- 지연은 **batch 단위** p50/p95이며 장치 전송+forward+decode를 포함하고 feature 제작/로딩은 제외한다. warmup이 없으므로 batch-size 1의 별도 측정 없이는 문장당 1초 목표 달성을 주장하지 않는다.

희소 라벨 분석에는 학습 `data-audit.json`의 `gloss_support`를 함께 사용한다. 부정·방향·금액·시간·장소 치환과 반복 실패 사례를 수동 검수한다.

3-seed validation 집계 예:

```bash
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.benchmark_sequence \
  ai/artifacts/sentence-friendly-v1/runs/bilstm/seed-42 \
  ai/artifacts/sentence-friendly-v1/runs/bilstm/seed-123 \
  ai/artifacts/sentence-friendly-v1/runs/bilstm/seed-2026 \
  --output ai/artifacts/sentence-friendly-v1/reports/three-seed-summary
```

### 6.7 protocol 동결 후 test

다음 예시는 val에서 greedy를 선택했다고 가정한다. beam 선택 시 해당 validation 결과와 decoder/beam-width를 일치시킨다. seed별 평가/모델 선택 정책도 test 전에 결정한다.

```bash
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.freeze_sequence_protocol \
  --manifest ai/artifacts/sentence-friendly-v1/data/sentences.jsonl \
  --checkpoint ai/artifacts/sentence-friendly-v1/runs/bilstm/seed-42/best.pt \
  --validation-report ai/artifacts/sentence-friendly-v1/reports/seed-42-val-greedy/metrics.json \
  --scope both \
  --output ai/artifacts/sentence-friendly-v1/reports/seed-42-frozen-protocol.json
```

test 입력이 모두 확보됐는지 확인하고 test feature를 별도로 제작한다. test feature 추가는 manifest를 바꾸지 않는다.

```bash
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.build_sentence_features \
  --manifest ai/artifacts/sentence-friendly-v1/data/sentences.jsonl --splits test

PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.evaluate_sequence \
  --manifest ai/artifacts/sentence-friendly-v1/data/sentences.jsonl \
  --checkpoint ai/artifacts/sentence-friendly-v1/runs/bilstm/seed-42/best.pt \
  --split test --scope both --decoder greedy --beam-width 10 --device auto \
  --protocol ai/artifacts/sentence-friendly-v1/reports/seed-42-frozen-protocol.json \
  --output ai/artifacts/sentence-friendly-v1/reports/seed-42-test
```

`--protocol`이 없거나 checkpoint/manifest/decoder/beam-width/scope가 다르면 중단한다. protocol 파일은 작업 절차의 고정 기록이지 동일 모델의 모든 재실행을 영구 차단하는 서버 잠금은 아니다. test를 반복 튜닝에 사용하지 말고 최종 실행 기록을 남긴다.

### 6.8 정답 없는 추론·export

학습한 checkpoint가 생긴 후 한 문장 feature로 실행한다. 아래 feature 경로는 예시이며 실제 생성 파일로 바꾼다.

```bash
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.sentence_session \
  --checkpoint ai/artifacts/sentence-friendly-v1/runs/bilstm/seed-42/best.pt \
  --features ai/artifacts/sentence-friendly-v1/data/features/NIA_SL_SEN0056_REAL01_F.npz \
  --sample-id NIA_SL_SEN0056_REAL01_F \
  --output ai/artifacts/sentence-friendly-v1/predictions/example.json
```

`--features` 대신 `--video /실제/문장.mp4`를 사용할 수 있다. MP4 입력의 MediaPipe와 AI Hub OpenPose 간 차이는 별도로 검증해야 한다. 같은 common2d schema라고 domain 성능이 자동 보장되지는 않는다.

```bash
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.export_sequence \
  --checkpoint ai/artifacts/sentence-friendly-v1/runs/bilstm/seed-42/best.pt \
  --output ai/artifacts/sentence-friendly-v1/exports/bilstm-ctc-scripted.pt
```

export는 TorchScript이며 ONNX 산출물이 아니다. 입력은 float32 `[B,T,465]`와 int64 `[B]` lengths, 출력은 frame logits다. 메타데이터 JSON의 gloss ID map으로 실제 길이까지 decode한다. 서로 다른 B/T의 원본 대비 일치 확인 후 배포 후보로 삼는다.

## 7. 다음 AI의 완료 확인표

- [ ] 다운로드 완료 및 318/97 어휘 범위 불일치 해결, coverage·특이 표기 audit 기록.
- [ ] raw/압축/metadata 대응, split·angle·OOV·hash·누락 목록 확인.
- [ ] 새 기능 테스트·기존 단어 회귀 테스트 실행 및 실패 수정.
- [ ] 실제 영상/landmark overlay 10개 이상 수동 확인.
- [ ] 10~20문장 overfit, CTC 반복·blank collapse 확인.
- [ ] 중단/resume 동등성과 encoder-only 전이 실제 동작 확인.
- [ ] BiLSTM scratch 3 seeds 정식 학습, 필요 시 같은 예산의 warm-start 비교.
- [ ] val에서 decoder·설정 선택, 희소 gloss·길이·signer·방향별 오류 분석.
- [ ] frozen protocol 이후 test: closed/full-domain WER·S/D/I·exact match와 coverage 보고.
- [ ] batch=1 지연·RAM/VRAM·MediaPipe 별도 검증, TorchScript 일치 확인.
- [ ] `BiLSTM!!!.md` 또는 새 결과 보고서에 실제 run 경로·설정·hash·실패 사례·실행일 추가.

현 시점에는 위 실행 항목을 완료한 것으로 표시하지 않는다. 새 문장 모델의 학습된 가중치와 성능 검증은 다음 작업이다.

## 2026-10-23 실제 학습 실행 이력

새 50개 어휘로 정리된 다운로드 자료와 `bench_marking!!!.md`의 공통 계약에 맞춰 별도 `sentence-benchmark-v1` 실험을 시작했다. 위 318개 계획/미실행 기록과 구분한다. 현재 진행 상태·실측 결과는 [BiLSTM_training_benchmark.md](/home/modeep/aaa/sms_server/BiLSTM_training_benchmark.md)와 해당 실험의 `protocol/status.json`을 확인한다. 기존 49/50 단어 모델은 별도 경로·해시 기록·주요 best.pt 복사본으로 보존했다.

### 실제 실행 완료 (2026-10-23 19:50:56 KST)

새 50gloss·정면 F·scratch BiLSTM-CTC 3개 seed의 학습·검증·최종 테스트·지연/크기 벤치마크를 마쳤다. 테스트 원천 1개가 불완전해 `completed_with_input_failure`로 기록하고, 원래 1,187개 reference에서 해당 입력 실패도 빈 예측으로 채점했다. 모델·decoder·원래 manifest와 FPS 기준을 변경하지 않았다.

실측 수치, 입력 실패 처리와 사용 모델 경로는 [최종 결과 보고서](/home/modeep/aaa/sms_server/BiLSTM_training_benchmark.md)에 있다. 기존 318개 계획/미실행 기록은 개발 당시의 문서이며 이번 50개 실험과 구분한다. 기본 배포 seed는 test 전에 정한 42이며, checkpoint는 `ai/artifacts/sentence-benchmark-v1/runs/bilstm/seed-42/best.pt`에 있다.
