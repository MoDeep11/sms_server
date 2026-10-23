# ST-GCN 문장 수어 → 한국어 gloss sequence 학습·개발·벤치마크 설계서

- 작성일: **2026-10-21 (Asia/Seoul)**
- 저장소: `/home/modeep/aaa/sms_server`
- 확인한 코드 기준: `dbfdaa7` 이후 현재 작업 트리
- 지정 어휘: `/home/modeep/aaa/sms-data/manifests/new friendly labels.txt`
- 제안 vocabulary version: `friendly50-v1`
- 제안 모델 version: `sms-stgcn-ctc-v1`
- 문서 상태: **설계 완료. 이 문서 작성 과정에서 모델 개발·feature 생성·학습·성능 평가는 실행하지 않았다.**

## 1. 목표와 핵심 결정

실제 문장 전체의 landmark sequence를 입력받아 **수어 수행 순서에 따른 한국어 gloss token 배열**을 출력하는 `ST-GCN encoder + CTC head`를 개발한다. 최종 결과는 다음 형식이다.

```json
{
  "sample_id": "NIA_SL_SEN0726_REAL02_F",
  "predicted_glosses": ["나사렛", "전", "도착", "차내리다"]
}
```

위 배열은 실제 학습 주석에서 확인한 출력 형식 예시이며 모델의 추론 결과가 아니다. `차내리다`, `단말기터치`는 각각 하나의 데이터셋 gloss로 보존한다. 한국어 어순 재배열, 조사·어미 생성, 자연스러운 한국어 문장 생성은 별도 후속 태스크다.

| 결정 항목 | 이번 설계 |
|---|---|
| 학습 대상 | REAL/SEN의 실제 연속 문장 + 대응하는 시간순 gloss sequence |
| 어휘 | 지정 파일의 **50개**, 원래 줄 순서 고정 |
| 출력 차원 | 50 gloss + CTC blank = **51** |
| 입력 | 전체 문장 `float32 [T,465]`, canonical74 common2d |
| 핵심 모델 | 관절별 spatial graph convolution과 temporal convolution을 교대로 적용하는 ST-GCN 변형 |
| 학습 목표 | 단어 경계 정답 없이 전체 gloss sequence를 정렬하는 CTC |
| 기본 실행 방식 | 사용자가 시작/종료한 문장을 종료 후 한 번 인식 |
| 기본 데이터 프로필 | **정면 F**, signer 분리, 동일 source-backed closed-vocabulary 부분집합 |
| 후속 프로필 | 같은 50개 어휘의 D/F/L/R/U 학습·각도별 평가 |
| 모델 비교 | LSTM-CTC / TCN-CTC / ST-GCN-CTC, 동일 입력·표본·split·decoder |
| 선택 기준 | 문장 gloss WER 우선, token Macro F1·recall·지연·모델 크기·오류 패턴 병행 |

ST-GCN을 미리 최종 모델로 정하지 않는다. 관절 구조를 명시적으로 이용하는 전략이 SMS 데이터에서 유용한지 검증하는 후보로 개발한다.

## 2. 기존 작업의 문맥과 현재 구현 상태

### 2.1 문서의 시점 차이

프로젝트 문서를 읽을 때 초기 설계의 “현재”와 최신 코드 상태를 구분해야 한다.

| 문서 | 이번 설계에 반영한 문맥 |
|---|---|
| `prompt.md`, `explain.md`, `ai/CV_TRAINING_PLAN.md` | SMS 서비스 목적, AI/백엔드 구조, 초기 529차원·단어 window 설계의 역사 |
| `how many.md`, `how to train.md`, `biLSTM.md` | 고립 단어와 문장 태스크 구분, 선택 다운로드, 단계별 검증 |
| `how to combinate.md`, `how to trian2.md`, `how to train3.md` | OpenPose/MediaPipe 의미 매핑, 공통 2D, 74점·465차원, 데이터 QA |
| `BiLSTM test.md`, `LSTM progess1.md` | 초기 단어 모델 실험과 구형 split의 공식 Validation 학습 누출 |
| `BiLSTM test2.md` | 고립 단어 다중 모델 factory, CTC·benchmark 초기 구현 |
| `data_analysis.md`, `new label BiLSTM word.md` | 동음이의어 정정과 49-label 고립 단어 baseline 학습·평가 이력 |
| `how to benchmark and make a sequence.md`, `BiLSTM_sentence.md` | 실제 연속 문장·전이 동작 보존, gloss WER 중심 평가 |
| `BiLSTM_new-word_sentence.md` | 318개 문장 친화 어휘 선정. **이번 50개와 다른 실험** |
| `BiLSTM!!!.md` | 2026-10-21 문장 BiLSTM 코드 인계. 코드 개발과 학습·실행 검증은 구분 |
| `SENTENCE_KEYPOINT_EXTRACTION.md`, `SENTENCE_KEYPOINT_ALL_ANGLES.md`, `SENTENCE_KEYPOINT_ARCHIVES.md` | 97개 합집합 선별, 5각도 처리, 압축 보관·디스크 제약 |

초기 `[15,529]`, 12/3/3 split, window 분류 결과 연결 방식은 이번 문장 benchmark의 기준으로 사용하지 않는다. 현재 코드와 최신 인계 문서의 `[T,465]`, 공식 partition 보존, 문장 CTC 계약을 기준으로 한다.

### 2.2 코드에서 직접 확인한 재사용 범위

이 표는 코드가 존재한다는 확인이며 실제 데이터·학습·export가 모두 검증됐다는 뜻은 아니다.

| 현재 파일 | 확인한 구현 | 이번 작업에서 필요한 변경 |
|---|---|---|
| `canonical_schema.py`, `aihub_openpose_adapter.py` | OpenPose→canonical74 xy/confidence/mask | 기존 의미 순서 유지·graph 인덱스 대조 |
| `preprocess.py` | shoulder 정규화, xy/velocity/mask/local/geometry 465차원 | 동일 feature 재사용, 결측·속도 QA |
| `build_sentence_manifest.py` | 주석 정렬, 공식 signer split, OOV, raw/archive source 결합 | friendly50 부분집합과 원천 coverage를 분리하는 준비 단계 추가 |
| `build_sentence_features.py` | 전체 T 유지, raw/MP4/tar.zst 입력, NPZ+receipt | 기존 경로 재사용 후 실제 데이터로 검증 |
| `model.py::GlossSTGCN` | graph branch + full-feature branch + TCN + 단어 attention classifier | 기존 단어 모델 보존, 문장 전용 encoder 신규 구현 |
| `sequence.py::CTCSignRecognizer` | factory 기반 encoder와 CTC head, decoder·WER | 새 encoder 등록, 명시적 output length 계약 |
| `train_sequence.py` | 현재 CLI는 **`--model bilstm`만 허용** | LSTM/TCN/ST-GCN 문장 모델 경로와 설정 검증 추가 |
| `sentence_runtime.py` | 공식 signer, 길이 bucketing, RNG·checkpoint | 문장 모델 registry/graph hash/출력 길이 지원 |
| `evaluate_sequence.py`, `freeze_sequence_protocol.py` | OOV 보존 평가, test protocol 동결 | 새 모델 로더, token F1·confusion·batch=1 지연 보강 |
| `benchmark_sequence.py` | 데이터 content hash·예산·중복 seed 검사 | 모델별 architecture 설정을 보존하는 공정 비교 계약 확장 |
| `sentence_session.py`, `export_sequence.py` | 문장 BiLSTM 추론·TorchScript 경로 | 모델별 feature→logits·lengths·export 연결 |

현재 `GlossSTGCN`은 각 프레임의 graph 처리를 마친 뒤 관절을 평균하고 TCN을 적용하는 hybrid다. 본 설계는 **노드 축을 유지하면서 spatial/temporal block을 교대로 적용**한다. 기존 이름만 ST-GCN으로 지정하거나 classifier의 pooling만 제거한 결과를 본 설계 구현 완료로 간주하지 않는다.

기존 49-label checkpoint는 BiLSTM이며 새 ST-GCN과 architecture가 다르므로 직접 전이하지 않는다. 초기 50-label v1 checkpoint는 REAL17/18을 학습한 이력도 있어 독립 문장 평가의 초기값으로 사용하지 않는다. 기본 비교는 세 모델 모두 scratch다.

## 3. 지정한 50개 어휘의 고정 규격

### 3.1 파일과 ID

지정 파일을 직접 읽은 결과 50행·50개 고유 라벨이며 SHA-256은 다음과 같다.

```text
2367635be06d1848d69f6ae4390a17992638a86bfeff38c4544728e5c98dde98
```

구현 시 원본 bytes를 저장소의 `/home/modeep/aaa/sms_server/ai/config/friendly50-v1-labels.txt`로 snapshot하고 파일 hash를 대조한다. **이 snapshot은 이번 문서 작성에서 생성하지 않았다.** NFC·앞뒤 공백 제거 후 token 중복·빈 줄을 검사하고 정규화된 `gloss_to_id`의 hash도 별도로 저장한다.

| ID | gloss | ID | gloss | ID | gloss | ID | gloss | ID | gloss |
|---:|---|---:|---|---:|---|---:|---|---:|---|
| 1 | 곳 | 11 | 실종 | 21 | 보다 | 31 | 우회전 | 41 | 학교 |
| 2 | 내리다 | 12 | 무엇 | 22 | 찾다 | 32 | 명동 | 42 | 단말기터치 |
| 3 | 다음 | 13 | 전 | 23 | 사용 | 33 | 택시 | 43 | 공항 |
| 4 | 차내리다 | 14 | 안되다 | 24 | 없다 | 34 | 불량 | 44 | 은행 |
| 5 | 도착 | 15 | 버스 | 25 | 에어컨 | 35 | 불가능 | 45 | 확인 |
| 6 | 저기 | 16 | 여기 | 26 | 고장 | 36 | 좌회전 | 46 | 돈 |
| 7 | 가다 | 17 | 길 | 27 | 오케이 | 37 | 기차 | 47 | 바꾸다 |
| 8 | 맞다 | 18 | 목적 | 28 | 나사렛 | 38 | 병원 | 48 | 자판기 |
| 9 | 지하철 | 19 | 카드 | 29 | 샛길 | 39 | 건너다 | 49 | 사거리 |
| 10 | 방법 | 20 | 잃어버리다 | 30 | 신호등 | 40 | 잘 | 50 | 물건 |

`blank=0`, gloss ID는 `1..50`이다. blank는 어휘 파일에 넣지 않는다. padding은 time mask로 처리하고 CTC target에 padding/blank/BOS/EOS/unknown을 추가하지 않는다. CTC blank는 정렬 기호이며 unknown 동작·무동작 판별기와 같지 않다.

### 3.2 49 / 50 / 97 / 318을 섞지 않는다

- **49개:** 의미 정정된 기존 응급 고립 단어 목록. 이번 모델의 어휘가 아니다.
- **이번 50개:** 지정한 `new friendly labels.txt`. 교통·길찾기·장소 표현 중심이다.
- **97개:** 위 50개 + `word-first-MVP.txt` 합집합에서 `다리`를 제외한 다운로드 선별 범위다.
- **318개:** 기존 `sentence-friendly-v1-labels.txt`의 다른 문장 모델 어휘다.

97개로 추출한 keypoint 중 **문장 전체의 정답 gloss가 이번 50개 안에 있는 표본**을 다시 고른다. OOV token만 지우거나 318개 모델의 319차원 head를 그대로 쓰지 않는다. 의료 표현 일반화는 별도의 실제 의료 문장 데이터가 있어야 평가할 수 있다.

## 4. 이번에 확인한 실제 데이터와 한계

### 4.1 주석 기반 후보 규모

2026-10-21에 Training 정면 주석을 직접 읽어 재계산했다. 구간은 `start`순으로 정렬하고 `0 ≤ start < end ≤ duration+0.001`, 단일 attribute, 비어 있지 않은 정답을 검사했다. 어휘는 사용자 지정 파일로 이미 고정했으며 이 통계로 목록을 변경하지 않았다.

| 정면 F 주석 기준 | train 14명 | val REAL06/08 |
|---|---:|---:|
| 읽은 주석 | 28,000 | 4,000 |
| 기본 QA 통과 | 27,983 | 3,997 |
| 기본 QA 실패 | 17 | 3 |
| 모든 token이 지정 50개 안에 있음 | 8,386 | 1,204 |
| 그중 두 gloss 이상 | **7,755** | **1,114** |
| 완전 포함 표본의 정답 token 합계 | 27,685 | 3,970 |

train 유효 주석의 전체 token 89,146개 중 63,554개가 50개 어휘에 들어간다. 그러나 학습 가능한 문장은 token 포함률이 아니라 **문장 전체 포함 여부**로 판정한다. 위 표는 keypoint 품질 검사를 마친 학습 표본 수가 아니다.

### 4.2 기존 추출 보고서와 대조한 현재 부분집합

완료 표시가 있는 REAL01~16의 `sentence-realxx-all-angles-extraction.json`에서 `samples[sample_id]["glosses"]`를 다시 검사했다. 아래는 **보고서가 기록한 source-backed 후보**이며 압축본 전체 hash·frame JSON을 이번에 재검증한 수치는 아니다.

| 현재 추출 보고서 × friendly50 | train | val |
|---|---:|---:|
| F 전체 | **8,262** | **1,181** |
| F 두 gloss 이상 | **7,637** | **1,091** |
| F 단일 gloss | 625 | 90 |
| D/F/L/R/U 전체 angle 표본 | 41,190 | 5,906 |
| 그중 두 gloss 이상 angle 표본 | 38,068 | 5,456 |
| 여러 angle을 한 번으로 센 `SEN+signer` 그룹 | 8,378 | 1,203 |

기본 F 실험에서는 위 8,262/1,181개를 **추가 feature QA 전의 기대 후보 수**로 사용한다. 주석 후보 8,386/1,204개와의 차이 124/23개는 원천 누락·기존 선별 제외 등을 sample ID별로 감사해야 한다. 통과 수를 맞추려고 frame을 만들거나 시간축을 압축하지 않는다.

F가 없고 다른 angle만 있는 그룹도 있으므로 그룹 수와 F 표본 수가 다르다. 5각도 수를 독립 발화 수로 보고하지 않는다. 기본 F 실험과 5각도 실험은 서로 다른 dataset profile로 보고한다.

### 4.3 학습 난이도에 직접 영향을 주는 관찰

- 현재 source-backed train F에서 **50개 모두 support가 있으며 최소 13 token·13 signer**다.
- 희소 token 예: `방법=13`, `바꾸다=31`, `찾다=41`, `물건=55`, `목적=69`. 다수 token의 전체 WER만 보면 이 실패가 가려질 수 있다.
- 이 부분집합에서 **`돈`은 단일 gloss 발화에만 등장한다.** 단일 gloss를 학습에서 제거하면 `돈`의 train support가 0이 된다. 학습에는 단일+다중 gloss를 함께 넣고 두 집합의 평가를 분리한다.
- 주석 기준 train F 완전 포함 후보는 613개 SEN ID, 251개 서로 다른 gloss 배열이다. 현재 source-backed F의 서로 다른 배열은 **250개**다. 많은 파일이 있다고 새로운 조합 일반화까지 입증되는 것은 아니다.
- 주석 기준 train F 완전 포함 후보에서 인접 동일 gloss 반복 문장은 0개였다. 반복 CTC 단위 테스트와 별도의 실제 반복 문장 평가가 필요하다.

### 4.4 로컬 보관 상태와 아직 없는 것

| 항목 | 확인 상태 |
|---|---|
| Training 문장 주석 | `/home/modeep/aaa/sms-data/raw/sentence/metadata/train/morpheme/` |
| Validation 문장 주석 | `/home/modeep/aaa/sms-data/raw/sentence/metadata/validation/01_real_sen_morpheme/morpheme/` 아래 존재. `validation/morpheme/`로 단정하지 않는다 |
| REAL01 | `raw/sentence/keypoints-selected/REAL01/` raw 디렉터리 존재 |
| REAL02~16 | `raw/sentence/keypoints-archives/REALxx.tar.zst` 및 `*.verified.json` 존재. receipt에 `verified=true`, `raw_removed=true` |
| REAL17/18 문장 keypoint | 지정 raw 디렉터리·압축본·추출 완료 보고서를 확인하지 못함 |
| 새 ST-GCN 문장 feature/checkpoint/성능 | 이번 작업에서 생성·측정하지 않음 |
| 학습 환경 | `.venv`의 Torch `2.9.1+cpu`, CUDA 사용 불가, GPU 0개 직접 확인 |

REAL17/18의 주석 존재만으로 최종 test를 실행할 수 없다. 기존 가이드에 Validation 문장 keypoint fileKey `39477` 재개 절차가 있지만 실제 재개 전 파일 트리·불완전 ZIP·여유 공간을 확인한다. 이번 문서 작성에서는 다운로드·압축 해제·삭제를 실행하지 않았다.

REAL02~16은 전체 raw로 복원하지 않고 기존 feature builder의 **압축 stream→clip 하나씩 처리** 경로를 우선 검증한다. 수십 GB를 다시 풀지 않는다. receipt와 추출 보고서의 연결을 확인하고 feature 제작 시 archive SHA-256도 대조한다. 압축본이 통과했다는 과거 기록과 이번 재검증 결과를 분리해서 남긴다.

## 5. 데이터셋 준비·분할·누출 방지

### 5.1 고정 signer split

| split | 원본 partition | signer |
|---|---|---|
| train | AI Hub Training | REAL01~16에서 REAL06/08 제외, 14명 |
| val | AI Hub Training | REAL06, REAL08 |
| test | AI Hub Validation | REAL17, REAL18 |

구형 단어 split의 `aihub-official-validation-test-v2`와 문장 builder의 `aihub-sentence-official-test-v1`은 이름이 다르다. 새 데이터에는 실제 **문장 split version**을 기록하고 이름만 바꿔 같은 프로토콜이라고 처리하지 않는다.

필수 검사:

1. split 사이 signer·`SEN+signer` 촬영 그룹·sample ID 중복이 없다.
2. 같은 발화의 angle·변환본·MediaPipe 재추출본은 같은 split에 둔다.
3. train/val source partition은 Training, test source partition은 Validation이다.
4. 사전학습·fine-tuning 이력에도 test signer가 들어가지 않는다.
5. LSTM/TCN/ST-GCN에 **같은 sample ID 집합**과 같은 순서의 어휘·feature hash를 준다.

### 5.2 universe inventory와 학습 manifest를 분리

현재 builder는 기본적으로 source가 없는 주석도 manifest에 남긴다. 반면 feature builder는 선택 split의 source 누락을 만나면 중단한다. **현재 명령 두 개를 그대로 연결하면 friendly50 주석 후보 중 keypoint가 없는 표본 때문에 실패할 수 있다.**

준비 단계에서 다음 두 산출물을 명시적으로 만든다.

- `inventory.jsonl`: 요청 angle의 유효 주석 전체, 원문 gloss·OOV·source 유무·제외 사유. coverage 분모다.
- `sentences.jsonl`: 프로필에 맞는 closed-vocabulary·source-backed·QA 대상 표본. 세 모델이 함께 쓰는 고정 학습/평가 manifest다.

신규 준비 도구 `prepare_sentence_benchmark.py`가 annotation QA, OOV, source 누락, 기존 추출 제외, angle, split별 token support와 제외 sample 목록을 출력하게 한다. `--available-only`를 쓰는 경우에도 제외된 모집단을 inventory에서 보존한다. 일반적인 source-backed 선택을 모델 성능을 높이는 사후 필터로 사용하지 않는다.

manifest row에는 기존 builder의 `sample_id`, `sentence_id`, `signer_id`, `split`, `angle`, `utterance_group`, `features_path`, `glosses`, `in_vocabulary`, `oov_glosses`, `source_path`, `source_type`, `morpheme_path`, duration·schema·feature·pipeline·split version과 provenance hash를 보존한다. subset 선택기는 annotation이나 정답 순서를 다시 쓰지 않는다. 정답의 `start/end`는 QA·오류 재생용으로 보관할 수 있지만 추론 입력이나 강제 단어 경계로 사용하지 않는다.

test source가 준비되기 전에는 별도 `pilot-trainval` 데이터 버전에서 구현·overfit·예비 학습을 진행할 수 있다. **정식 3모델·3seed benchmark는 test 후보의 source까지 확보한 최종 manifest를 고정한 뒤 시작하는 것을 기본 절차로 한다.** test 입력의 feature 생성·추론은 그 이후 별도 단계로 남긴다. pilot의 hash와 정식 manifest hash를 섞지 않는다.

### 5.3 OOV와 평가 모집단

- train/val CTC loss에는 전체 token이 50개 안에 있는 문장만 사용한다.
- OOV가 있으면 문장 전체를 제외하고 제외율·사유를 기록한다. 원문에서 OOV만 삭제하지 않는다.
- 기본 모델 비교는 동일 closed-vocabulary 표본에서 한다.
- 별도 full 평가에서는 OOV가 들어 있는 문장의 **전체 reference 배열**을 그대로 WER에 반영한다. 추론기는 reference ID 변환 없이 feature만 읽어야 한다.
- 현재 보관본은 이미 97개 선별을 거쳤다. 그중 이용 가능한 OOV 문장 평가를 **AI Hub 전체 도메인 평가**라고 부르지 않는다. 전체 도메인 성능에는 선별에서 빠진 원천도 확보해야 한다.
- `annotation_valid → in_vocab → source_available → feature_QA_pass → scored` 단계별 개수와 비율을 함께 공개한다.
- 입력 품질 실패는 `input_quality_rejected`로 남기고 수용 표본 WER와 거부율을 함께 보고한다. 모델별 실패 문장만 제거하지 않는다. 서비스 평가에서는 거부를 빈 예측으로 채점하는 결과도 추가해 coverage로 성능을 부풀리지 않는다.

### 5.4 signer 일반화와 조합 일반화

기본 split은 **새 signer·기존 문장 조합**의 평가다. 같은 SEN 또는 같은 gloss 배열이 다른 signer로 train/test에 나타날 수 있다.

별도 unseen-composition 실험에서는 동일 gloss 배열·유사 template를 묶고, holdout 조합을 모든 train signer에서 제거한다. ID가 다른 같은 배열도 함께 제거한다. 구성 token은 train에서 관측돼야 하며 `돈`처럼 단일 발화만 있는 항목의 한계를 명시한다. 이 실험은 별도 manifest·탐색 예산으로 운영하고 기본 점수와 섞지 않는다.

## 6. 공통 입력·전처리 계약

### 6.1 feature와 시간축

```text
전체 문장 OpenPose/MediaPipe
  → xy [T,74,2] + landmark_mask [T,74]
  → 공통 정규화·특징 생성
  → features [T,465]
  → 뒤쪽 padding
  → features [B,Tmax,465], time_mask [B,Tmax], lengths [B]
```

| feature 구간 | 차원 | 해석 |
|---|---:|---|
| `[0:148]` | 148 | 정규화된 74개 xy |
| `[148:296]` | 148 | 기존 전처리의 프레임 간 xy 차분 |
| `[296:370]` | 74 | landmark 관측 mask |
| `[370:454]` | 84 | 양손의 hand-local xy |
| `[454:465]` | 11 | 거리·어깨 방향 기하 특징 |

schema는 `canonical74-common2d-v1`, feature는 `common2d74-v1`을 사용한다. source·전처리·시간 정책·vocabulary·split·graph version/hash는 서로 구분해 저장한다.

- 문장 전체를 유지한다. 형태소 구간으로 잘라 이어 붙이거나 T45로 축약하지 않는다.
- `time_mask[t]`는 실제 촬영 시간 위치다. 검출 실패 프레임도 길이 T에 포함한다.
- 검출 실패 여부는 `landmark_mask[t,v]`로 표현한다. 실제 길이는 관측점이 있는 프레임 수가 아니다.
- 파일 frame index는 0부터 연속이어야 한다. 누락 파일과 관측점 0개인 정상 frame JSON은 구분한다.
- MediaPipe normalized xy는 width/height를 곱해 pixel-equivalent로 만든 뒤 같은 정규화를 적용한다. confidence를 z로 해석하지 않는다.
- 기본 속도는 `Δxy/frame`이다. fps가 다른 표본의 동일 동작이 같은 속도가 된다고 가정하지 않는다. fps별 성능을 보고하고 `Δxy/Δt` 또는 고정 fps 실험은 세 모델 모두 새 feature version으로 비교한다.
- 결측 직전/복구 직후의 차분이 큰 가짜 속도를 만들 수 있다. graph 입력에서 점·인접 시간의 관측 mask로 motion channel을 gate하고 그 규칙을 모델 설정에 기록한다. 공통 feature 자체의 정책 변경은 모든 후보에 같이 적용한다.

### 6.2 feature QA

기존 builder의 max 18,000frame, observed-frame fraction ≥0.5, 완전 누락 연속 ≤30frame, 유효 fps 8~65는 초기 QA 설정이다. 학습 가능 길이·실시간성의 보장치가 아니다.

추가로 손별 관측률·양 어깨 관측률·leading normalization 실패·좌우 swap·NaN/Inf·timestamp·동작/정답 정합성을 검사한다. 길이 통계를 train에서 구한 뒤 최대 길이·메모리 정책을 고정한다. OOM을 피하려고 정답이 포함된 후반부를 자르지 않는다. 너무 긴 문장은 batch=1·별도 길이 bucket 또는 명시적 QA 보류로 처리한다.

NPZ와 `.meta.json` receipt의 bytes hash·원천 hash·annotation hash를 확인한다. feature builder의 train/val 기본 경로가 test 데이터를 읽지 않는지도 검증한다. overlay/랜드마크 재생은 train/val에서 10개 이상, 희소 gloss·부정·방향·손 가림을 포함해 수동 확인한다.

## 7. canonical74 관절 그래프 설계

### 7.1 원 논문과 이번 구현의 관계

ST-GCN은 skeleton의 공간·시간 관계를 학습하는 접근이다. 본 모델은 **74점·결측 mask·CTC·가변 T에 맞춘 SMS 변형**이며 원 논문의 action classifier 재현 모델이라고 주장하지 않는다. 원 논문과 저자 코드는 구조 참고 자료로 사용한다. [ST-GCN 논문](https://arxiv.org/abs/1801.07455), [저자 구현](https://github.com/yysijie/st-gcn).

기존 `_canonical_adjacency()`는 얼굴 `42..61`을 한 줄로 연결하고 `(63,68)` 등 해부학적 의미와 어긋나는 연결이 있다. 새 문장 graph에서는 수정하되 **기존 단어 checkpoint의 adjacency와 동작은 변경하지 않는다.** `canonical74-sms-graph-v1.json`을 별도로 만든다.

### 7.2 노드 인덱스

| 구간/ID | 의미 |
|---|---|
| 0~20 / 21~41 | 왼손 / 오른손, 각 21점 |
| 42~45 / 46~49 | 왼쪽 / 오른쪽 눈썹, adapter의 의미 순서 |
| 50~61 | OpenPose 48~59의 바깥 입술 contour |
| 62 / 63 | 왼쪽 / 오른쪽 어깨 |
| 64 / 65 | 왼쪽 / 오른쪽 팔꿈치 |
| 66 / 67 | 왼쪽 / 오른쪽 몸 wrist |
| 68 / 69 | 왼쪽 / 오른쪽 hip |
| 70 / 71 / 72 / 73 | 코 / 왼눈 / 오른눈 / 목 또는 어깨 중점 |

실제 상수 `BODY_NAMES`, `BODY_25_INDICES`, `FACE_70_INDICES`를 테스트에서 대조한다. body 68은 골반 중심이 아니라 **왼쪽 hip**이다.

### 7.3 고정 edge 목록의 생성 규칙

아래 pair는 undirected다. self-loop와 물리 edge는 별도 partition으로 저장한다.

```text
왼손:
  (0,1),(1,2),(2,3),(3,4)
  (0,5),(5,6),(6,7),(7,8)
  (0,9),(9,10),(10,11),(11,12)
  (0,13),(13,14),(14,15),(15,16)
  (0,17),(17,18),(18,19),(19,20)
오른손: 위 edge의 양 끝 ID에 각각 +21

몸·손 연결:
  (73,62),(73,63),(62,63)
  (62,64),(64,66),(66,0)
  (63,65),(65,67),(67,21)
  (62,68),(63,69),(68,69)
  (73,70),(70,71),(70,72)

얼굴:
  (42,43),(43,44),(44,45)
  (46,47),(47,48),(48,49)
  (50,51),(51,52),...,(60,61),(61,50)
  (70,45),(70,46),(71,45),(72,46),(70,50),(70,56)
```

얼굴 anchor는 축소 스키마의 연결을 위한 설계 선택이며 실제 bone이라는 의미가 아니다. eyebrow/lip 사이를 단순 인덱스 순서로 연결하지 않는다. 양손 간 직접 edge·손-입 동적 edge·학습 adjacency는 기본에 넣지 않고 별도 가설로 비교한다. 양손·손-얼굴 거리는 공통 geometry branch에도 포함된다.

### 7.4 graph 연산·mask

기본 partition은 `A_self=I`, `A_neighbor=물리 edge의 대칭 0/1 행렬` 두 개다. 원 논문의 3분할 spatial configuration과 다르며 `partition=self+neighbor-v1`로 기록한다.

각 sample/time에서 입력 관측 mask `m_j`를 사용해, partition별로 유효 source node만 모은다.

```text
degree[k,i] = Σj A[k,i,j] * m[j]
message[k,i] = Σj A[k,i,j] * m[j] * H[j] / max(degree[k,i], 1)
spatial[i] = Σk message[k,i] @ W[k]
```

관측 이웃이 없으면 message는 0이다. source mask를 곱하기 **전에** bias·LayerNorm으로 생긴 값이 이웃으로 전달되지 않도록 연산 순서를 고정한다. readout에서도 원래 landmark mask를 사용한다. `m=0`인 지점을 유효 관측으로 바꾸지 않는다. 실제 시간 위치의 전체 검출 실패는 시간 convolution의 문맥으로 처리할 수 있지만 padded 시간 위치는 매 layer에서 0으로 유지한다.

그래프 파일에는 node names·edge·partition·normalization·mask 정책과 hash를 저장한다. 모델 생성 시 buffer로 등록하고 feature schema가 다르면 중단한다. 기본값에서 edge importance·adaptive adjacency는 사용하지 않는다.

## 8. 문장 ST-GCN-CTC 구조

### 8.1 제안 기본 architecture

```text
features [B,T,465] + time_mask [B,T]
  ├─ xy/velocity/mask 재구성 → node features [B,T,74,5]
  │    → masked node projection 5→64
  │    → ST block ×4: spatial graph → temporal conv → residual
  │    → [B,T,74,64]
  │    → 손L/손R/얼굴/몸 각각 masked spatial mean
  │    → graph frame representation [B,T,256]
  │
  └─ 전체 465 feature → per-frame LayerNorm → Linear(465,128)
       → global frame representation [B,T,128]

concat [B,T,384]
  → Linear(384,256) → GELU → Dropout(0.3)
  → Linear(256,51)
  → logits [B,T,51], output_lengths=lengths
  → CTC loss / CTC decoding
  → predicted_glosses
```

global branch로 hand-local 84차원·geometry 11차원도 사용한다. ST-GCN에만 face·velocity를 추가하거나 LSTM/TCN에 더 적은 입력 정보를 주지 않는다. graph branch 제거·global branch 제거는 독립 ablation이다.

| 항목 | 기본 설정 |
|---|---|
| ST block 수 / node width | 4 / 64 고정 |
| graph partition | self / neighbor, 고정 topology |
| 각 block temporal conv | Conv2d `(kernel_time=9, kernel_node=1)` 한 개 |
| dilation | block별 1, 2, 4, 8 |
| temporal stride | 전부 1 |
| temporal padding | 양쪽 각각 `4*dilation`, T 보존 |
| normalization | 각 `(sample,time,node)`의 channel 축 LayerNorm |
| activation / dropout | GELU / 0.3 |
| residual | 같은 width의 identity, 필요 시 1×1 projection을 명시 |
| readout | 노드 그룹별 평균, **시간 pooling 없음** |
| CTC head | frame별 256→51 |

각 block은 입력/graph update/temporal convolution/normalization·residual 이후 time mask를 적용한다. BatchNorm처럼 padding을 포함한 batch/time 통계를 쓰지 않는다. temporal convolution이 여러 개가 되면 **각 convolution 사이에서도 padding을 다시 0으로 만든다.**

temporal receptive field는 `1 + 8*(1+2+4+8) = 121frame`이다. 30fps에서는 약 4초의 국소 문맥이며 전체 문장 전체를 항상 한꺼번에 보는 receptive field는 아니다. 긴 문장 실패가 남으면 layer/dilation 확장 가설을 검증한다. 양방향 padding이므로 기본 모델은 미래 문맥을 이용하는 문장 종료 후 인식기다.

### 8.2 공통 문장 encoder 인터페이스

고립 단어 factory와 분리된 문장 model registry를 두고 다음 계약을 사용한다.

```python
encode_sequence(features, time_mask) -> encoded, output_lengths
# encoded: [B,Tout,H], output_lengths: int64 [B]

recognize(features, lengths) -> logits, output_lengths
# logits: [B,Tout,51]
```

기본 stride=1에서는 `Tout=T`, `output_lengths=lengths`다. 이후 stride를 도입하면 각 convolution의 kernel/padding/dilation/stride를 반영한 길이 공식을 구현하고 CTC·decoder·export가 모두 반환된 길이를 사용해야 한다. `T//stride` 같은 근사값을 쓰지 않는다.

### 8.3 반드시 막아야 할 구현 오류

- classifier의 attention pooling 또는 global **temporal** average를 사용하면 순서를 잃으므로 문장 경로에 넣지 않는다.
- 길이가 다른 문장을 batch로 묶어도 eval에서 실제 구간 logits가 단독 추론과 일치해야 한다.
- padding 영역의 norm/linear bias나 convolution activation이 뒤쪽 실제 프레임에 역으로 전파되지 않도록 한다.
- graph의 missing node를 0좌표의 실제 관절로 취급하거나 분모를 항상 74로 고정하지 않는다.
- `[B,C,T,V]` 변환 후 joint/time 축을 바꾸는 오류를 작은 알려진 graph로 검증한다.
- node readout의 빈 그룹은 0벡터로 반환하며 NaN을 만들지 않는다.
- 사용하지 않는 기존 classifier parameter를 optimizer나 활성 parameter 수에 포함하지 않는다.

## 9. CTC 학습·decoding·출력 계약

문장 sequence에서 단어 경계를 미리 주지 않고 학습하기 위해 CTC를 사용한다. CTC의 기본 정렬·collapse 정의는 원 논문을 따른다. [Graves 등의 CTC 논문](https://www.cs.toronto.edu/~graves/icml_2006.pdf).

### 9.1 loss와 길이 검사

`logits.log_softmax(-1)`를 `[Tout,B,51]`로 바꿔 `CTCLoss(blank=0, zero_infinity=False)`에 전달한다. target에는 `1..50`만 들어간다. sample loss를 target 길이로 정규화한 뒤 batch 평균을 사용해 기존 문장 baseline과 맞춘다. 불가능한 정렬을 0 loss로 숨기지 않는다. [PyTorch CTCLoss 입력·옵션 규격](https://docs.pytorch.org/docs/stable/generated/torch.nn.modules.loss.CTCLoss.html).

필수 조건은 `Tout ≥ U + R`이다. U는 정답 token 수, R은 인접 동일 token 쌍의 수다. 예를 들어 `["가다","가다"]`에는 최소 3개 출력 시간 위치가 필요하다. 사전 점검에서 actual output length로 검사하고, NaN/Inf loss·gradient가 있으면 sample ID와 함께 중단한다.

이 검사는 loss를 계산하는 train/val 경로에 적용한다. 정답이 정렬 불가능하다는 이유로 최종 평가 문장을 제거하지 않는다. 추론은 feature만으로 하고 원문 정답과 채점한다.

### 9.2 greedy·beam

기본 greedy는 실제 `output_lengths`까지만 argmax 경로를 읽고 **인접한 동일 ID를 먼저 축약한 뒤 blank를 제거**한다.

```text
[가다, 가다, blank, 가다] → [가다, 가다]
[blank, 곳, 곳, blank, 도착] → [곳, 도착]
```

최종 gloss 배열에 일반적인 연속 중복 제거를 추가하지 않는다. prefix beam은 기존 구현을 재사용하되 repeated token 전이를 테스트하고 `beam_width=10`을 초기 후보로 한다. baseline에는 언어 모델·정답 문장 사전·SEN lookup을 사용하지 않는다. beam 설정은 val에서만 선택하고 3모델 비교의 기본 표는 같은 greedy decoder로 만든다.

### 9.3 추론·세션

`start → append_landmarks → finish`가 문장 전체 feature를 만들고 gloss 배열을 반환한다. 추론 입력에 reference gloss·SEN 정답·형태소 시간 경계를 전달하지 않는다. session ID는 로그용이며 모델 입력 특징으로 사용하지 않는다.

```json
{
  "session_id": "session-example",
  "status": "ok",
  "predicted_glosses": ["우회전", "확인", "맞다"],
  "model_version": "sms-stgcn-ctc-v1",
  "vocabulary_version": "friendly50-v1"
}
```

빈 CTC 결과는 `predicted_glosses: []`로 보존한다. landmark 품질 실패는 `status: input_quality_rejected`와 사유를 반환하며 임의 gloss를 채우지 않는다. blank 확률이나 greedy token 확률을 검증된 문장 confidence라고 표시하지 않는다. 무동작·OOV 거절은 실제 비수어/비대상 평가와 val 기반 정책이 있어야 주장할 수 있다.

## 10. 학습 설정과 단계별 실행

### 10.1 scratch 기본값

| 설정 | 초기값 |
|---|---|
| optimizer | AdamW |
| learning rate / weight decay | 3e-4 / 1e-4 |
| epochs / early stopping | 최대 60 / val multi-gloss corpus WER 최소, patience 10 |
| 동률 checkpoint | val 전체 closed WER가 낮은 것, 이후 더 이른 epoch |
| effective batch | 16문장, 길이 bucketing |
| 메모리 부족 시 | microbatch 감소 + 동일 effective batch로 누적, 설정 기록 |
| gradient clipping | norm 1.0 |
| precision | FP32 baseline, AMP는 별도 검증 후 |
| scheduler | 초기 공통 baseline은 없음 |
| seed | 42 / 123 / 2026 |
| augmentation | 최초 공통 baseline 없음 |
| initialization | 세 architecture 모두 random initialization |
| decoder | validation checkpoint 선택은 greedy |

`val multi-gloss WER` 기준 선택은 현재 trainer의 전체 val WER 선택과 다르므로 metric 필드와 checkpoint 선택을 명시적으로 구현해야 한다. 전체·다중·단일 gloss WER를 모두 history에 남긴다. microbatch 누적은 sample loss 합/실제 sample 수로 정규화하며 마지막 미완성 누적 batch도 올바르게 처리한다.

모든 후보에 동일 lr를 준 기본 비교 뒤, 필요하면 같은 개수의 val 탐색 trial을 부여한다. 예: 각 모델 seed42에서 lr `{1e-4,3e-4,1e-3}` 3trial → 선택 설정을 3seed로 재학습한다. 탐색 횟수·GPU 시간·실패 run도 공개한다. 모델별 유리한 탐색 결과와 고정 설정 결과를 별도 표로 보고한다.

### 10.2 실행 단계

| 단계 | 수행 | 통과 기준 |
|---|---|---|
| G0 데이터 | vocabulary·source·split·annotation/feature hash QA | 의미·OOV 처리·누출·NaN·CTC 길이 오류 0 |
| G1 모델 | 작은 가변 길이 batch forward/backward | shape·길이·finite gradient·padding 불변성 |
| G2 overfit | 실제 train 10~20문장, 반복·긴 문장 포함 가능한 범위 | train WER ≤0.05, blank-only collapse 없음 |
| G3 파일럿 | seed42, train/val만 | 희소 gloss·길이·memory·latency 실패 원인 파악 |
| G4 정식 비교 | 고정 데이터의 세 모델 × 세 seed | 동일 조건 val 결과·예산·평균/표준편차 |
| G5 동결 | 후보·decoder·운영 기준·test 범위 확정 | checkpoint·data·graph·decoder hash 포함 protocol |
| G6 최종 평가 | REAL17/18, 사전 지정한 모델/seed 전부를 한 평가 campaign에서 실행 | 동일 표본·WER/S/D/I·F1·recall·지연·오류 분석 |
| G7 서비스 | 독립 MediaPipe/SMS signer, export·세션 | source gap·실제 응답·품질 실패·반복 출력 검증 |

실제 반복 문장이 없으면 G2의 반복 구현 검증은 합성 logits/진단 fixture로 보완하고, 실제 반복 수어 성능은 미검증으로 남긴다. 고립 단어를 이어 만든 feature를 실제 자연 문장 성능으로 보고하지 않는다.

현재 CPU 환경은 단위 검사·작은 overfit에 사용한다. 정식 학습은 실제 GPU 환경에서 작은 forward/backward와 peak VRAM을 측정한 뒤 예산을 산정한다. 압축 JSON을 매 epoch 읽지 않고 feature를 한 번 만든 뒤 해당 산출물만 학습 장치로 옮긴다.

## 11. LSTM / TCN / ST-GCN 비교 설계

### 11.1 모델명과 역할을 정확히 유지

| 후보 | 문장 encoder | 검증할 가설 |
|---|---|---|
| LSTM-CTC | 단방향 LSTM 2층 hidden256 + frame head | recurrent sequence modeling으로 충분한가? |
| TCN-CTC | flat465→256, residual temporal conv 4block, k9/dilation1,2,4,8 + frame head | temporal convolution이 더 적합한가? |
| ST-GCN-CTC | 8절의 graph+temporal encoder + frame head | 명시적인 skeleton 관계가 유용한가? |

사용자는 LSTM을 선정했지만 기존 기본값은 **BiLSTM**이다. 새 문장 registry에 실제 단방향 `lstm`을 추가하고 bidirectional 여부를 저장한다. 기존 `bilstm`을 이름만 LSTM으로 바꾸지 않는다. BiLSTM-CTC는 기존 작업과 연결하는 보조 recurrent 결과로 별도 보고할 수 있다.

TCN도 문장용으로 padding-safe LayerNorm·매 convolution time masking을 사용하고 attention pooling을 제외한다. 기본 TCN과 ST-GCN의 시간 receptive field는 121frame으로 맞추되, LSTM은 과거 전체 문맥을 갖고 ST-GCN/TCN은 기본적으로 양쪽 문맥을 갖는 차이를 보고한다. 이것은 문장 종료 후 인식 비교이며 causal streaming의 동일 조건 비교는 별도다.

### 11.2 공통 조건과 비교의 해석

고정하는 것은 vocabulary/ID, sample IDs, split, NPZ bytes, 최대 길이 정책, augmentation, effective batch, seeds, loss 정규화, epoch·patience, decoder, 평가기, 장치·정밀도다. 모델별 width·layer·bidirectionality·graph는 architecture 설정으로 공개하고 동일 수치로 억지로 맞추지 않는다. parameter-matched 실험은 필요 시 별도 추가한다.

LSTM vs TCN은 recurrence와 convolution 전략의 차이를, TCN vs ST-GCN은 graph prior를 포함한 architecture 차이를, LSTM vs ST-GCN은 sequence baseline과 skeleton 특화 전략의 차이를 보여준다. TCN의 flattened landmark에도 좌표 정보는 있으므로 “TCN에는 공간 정보가 전혀 없다”고 해석하지 않는다. **관절 관계를 명시적으로 다루는 방식의 차이**를 비교한다.

두 architecture의 WER 차이만으로 graph layer 하나의 순수 인과효과를 주장하지 않는다. graph 효과를 좁혀 확인하려면 다음 ablation을 함께 사용한다.

### 11.3 우선순위가 있는 ablation

| 우선순위 | 실험 | 고정/변경과 질문 |
|---|---|---|
| A1 필수 | physical graph vs self-only | 같은 ST-GCN 구조·weight shape, neighbor partition을 I로 대체. 이웃 topology가 필요한가? |
| A2 | 올바른 graph vs 고정 random graph | 노드·edge 수, 가능하면 degree를 보존한 graph. 특정 skeleton topology가 유용한가? |
| A3 | full model vs global branch만 | graph branch 추가의 기여. 활성 parameter·계산량 변화 함께 보고 |
| A4 | full model vs graph branch만 | local/geometry를 포함하는 flat branch의 기여 |
| A5 | F train vs 5angle train | 동일 F val/test에서 비교하고 angle 수에 따른 데이터 증가도 명시 |
| A6 | 기본 receptive field vs 확장 | 긴 문장 오류가 temporal context 부족 때문인가? |

우선 A1을 3seed로 확인한다. 5angle 실험은 `1/n_angles_per_utterance` 가중치 등 발화 그룹의 기여를 맞추는 정책을 세 모델에 같이 적용한다. 누락 angle이 있는 그룹을 매 epoch 무조건 5개로 가정하지 않는다. compute·학습량 증가를 숨기지 않는다.

## 12. 문장 태스크에 맞는 평가 지표

사용자가 제시한 Macro F1·recall·latency·parameter·error pattern을 유지하되, 문장 출력의 길이·삽입·삭제를 반영하기 위해 **gloss WER를 1차 지표**로 둔다.

### 12.1 필수 지표 정의

| 지표 | 정의·보고 원칙 |
|---|---|
| corpus gloss WER | 전체 문장의 `(ΣS+ΣD+ΣI)/ΣN`. 문장별 WER의 단순 평균과 구분. 삽입 때문에 1을 넘을 수 있음 |
| S / D / I | 치환·삭제·삽입의 개수와 reference token 수 대비 비율 |
| sentence exact match | gloss 배열이 순서·길이·반복까지 완전히 같은 문장 비율. 문장 Accuracy로 표기 가능 |
| aligned token Macro F1 | 고정된 edit alignment의 TP/FP/FN으로 계산한 gloss별 F1 평균 |
| per-gloss recall | 해당 reference gloss의 정렬된 correct / support |
| confusion | reference→prediction의 치환 + deletion/ insertion용 `ε` 축 |
| coverage | 전체 후보/closed/source 보유/QA 통과/채점·거부의 단계별 비율 |
| latency / resource | batch=1 p50/p95, peak RAM/VRAM, 활성·전체 parameter, export bytes |

CTC frame accuracy는 정답 프레임 정렬이 없는 태스크의 주 지표로 사용하지 않는다. `1-WER`를 일반적인 Accuracy라고 부르지 않는다. BLEU/CER는 한국어 생성 품질 평가에 해당하므로 이번 완료 조건에 넣지 않는다.

### 12.2 token F1과 confusion 계산

동일한 deterministic Levenshtein alignment와 동률 해소 정책을 모든 모델에 사용한다.

- 정답 g를 g로 맞추면 `TP_g += 1`.
- 정답 g를 h로 치환하면 `FN_g += 1`, `FP_h += 1`.
- g 삭제는 `FN_g += 1`; h 삽입은 `FP_h += 1`.
- `F1_g = 2TP_g / (2TP_g + FP_g + FN_g)`, recall은 `TP_g/(TP_g+FN_g)`.
- reference/prediction이 모두 없어 분모 0인 label은 N/A로 두고 supported-label macro와 해당 label 수를 보고한다. 고정 50개 기준 0처리 macro를 병기하면 별도 이름과 규칙을 명시한다.
- confusion에 blank를 실제 gloss로 넣지 않는다. `ε→h`는 삽입, `g→ε`는 삭제다. full 평가의 OOV reference도 별도 행 또는 명시적 OOV 집계에 남긴다.

현재 evaluator에는 per-gloss recall이 있지만 위 token precision/F1·confusion과 명확한 macro 집계는 보강해야 한다. 단어 분류용 confusion matrix를 그대로 재사용하지 않는다.

### 12.3 세부 평가와 오류 분석

전체 closed와 **multi-gloss-only** 결과를 함께 보고한다. 단일 gloss 성능이 문장 성능을 대신하지 않게 한다. 다음별 WER/S/D/I·support를 기록한다.

- signer, angle, feature source, 실제 프레임 수·초·gloss 길이 bucket.
- 희소 gloss, 단일 발화에서만 학습한 gloss, seen/unseen gloss 조합.
- 부정 `없다/안되다/불가능`, 방향 `좌회전/우회전`, 위치 `여기/저기`, 동작 `내리다/차내리다`, 유사 교통·장소 표현.
- 손 가림·장시간 검출 실패·빠른 동작·문장 앞/끝 token 누락·과도한 삽입·blank-only.
- 동일 조합을 실제로 다르게 수행한 오류와 주석 자체의 오표기/의미 불일치.

“LSTM은 긴 동작에서 실패한다”, “ST-GCN은 손 모양에서 실패한다”는 가설일 뿐이다. 모델명만으로 오류 원인을 정하지 않고 예측·정답·landmark 재생을 대조한다.

3seed 결과는 mean±sample std를 보고한다. 동일 test 문장에 대한 paired 차이를 산출하고 5angle 결과의 bootstrap은 최소 `SEN+signer` 그룹을 함께 뽑는다. signer가 2명뿐인 test의 통계적 한계를 밝혀 광범위한 사용자 일반화를 단정하지 않는다.

## 13. 지연 측정과 최종 모델 선택

### 13.1 세 종류의 시간을 분리

1. **model-only:** RAM에 올라온 feature→forward. CPU/GPU, batch=1, FP32, 길이별 p50/p95.
2. **recognition:** 필요한 device transfer + forward + CTC decode. 모델은 미리 로드하고 feature는 메모리에 준비한다.
3. **session end-to-end:** 종료 이벤트→남은 landmark 추출·feature 생성·인식·응답 직렬화까지. 촬영 중 경과 시간은 별도 기록한다.

모든 후보는 같은 장치·thread 수·길이 목록·decoder·warmup·반복 횟수로 측정한다. 초기 측정 규약은 warmup 20회 후 같은 길이의 문장 집합을 최소 100회 실행이며 최초 cold-start는 별도 표시한다. GPU는 측정 전후 synchronize하고 입력 길이 p50/p95/max와 peak memory를 보고한다. 장치가 다르면 latency 순위를 한 표에서 직접 비교하지 않는다.

기존 evaluator의 값은 batch 단위·warmup 없는 측정이므로 그대로 문장당 지연 목표 달성 근거로 사용하지 않는다. 모델 load·디스크 read·MediaPipe를 포함했는지 결과 JSON에 명시한다.

### 13.2 test 전에 고정할 선택 규칙

초기 연구 gate는 다음과 같이 제안한다. 실측 보장치가 아니며 정식 test를 열기 전에 서비스 담당자와 최종 수치를 고정한다.

- 실제 train 10~20문장 overfit WER ≤0.05.
- unseen-signer multi-gloss val WER ≤0.30을 파일럿 점검선으로 사용.
- 목표 기기·합의한 최대 문장 길이에서 문장 종료 후 end-to-end p95 ≤1초를 초기 서비스 목표로 측정.
- 핵심 gloss recall 미달과 부정·방향의 반복 치환은 전체 점수와 별도 검토. `recall≥0.80`을 초기 검토선으로 쓰더라도 support가 작으면 불확실성을 함께 보고.

먼저 val의 데이터·품질 gate와 지연 예산을 통과한 모델 중 WER/recall/크기 tradeoff를 비교한다. 예를 들어 WER 차이 0.01 절대값 이내를 실용적 동률 범위로 사용할지, 어떤 gloss recall 하락까지 허용할지를 **test 전에** 정한다. 차이·seed 변동·paired 결과를 함께 보고, 동률이면 p95가 낮고 운영 비용이 적은 후보를 선택한다. parameter count만으로 실제 비용을 대체하지 않는다.

최종 test는 동결한 후보·3seed 전체의 평가 campaign으로 수행할 수 있다. “한 번 평가”는 세 모델 중 하나만 재라는 뜻이 아니라 **사전 선언한 결과를 산출한 뒤 test에 맞춰 재튜닝하지 않는 것**이다. 실제 배포 seed 선택도 val 기준 또는 사전 고정 seed로 정한다. 결과를 본 뒤 최고 test seed만 골라 대표값으로 내지 않는다.

49-label 단어 실험에서 REAL17/18의 test 결과를 이미 확인한 이력이 있다. 새 문장 scratch 평가의 직접 학습 누출과는 다르지만, 이 사람들의 완전히 새로운 독립 사용자 검증이라고 과장하지 않는다. 실제 서비스 최종 판단에는 새로운 SMS signer holdout을 추가한다.

## 14. 파일별 개발 계획

아래 **신규/수정은 앞으로 수행할 작업**이다. 이번 요청의 산출물은 이 설계서다. 단어 모델·318개 문장 어휘·기존 결과를 덮어쓰지 않는다.

| 파일 | 작업·완료 조건 |
|---|---|
| `ai/config/friendly50-v1-labels.txt` 신규 | 지정 파일 bytes snapshot, 50개 순서·hash 고정 |
| `ai/config/canonical74-sms-graph-v1.json` 신규 | 7절 node/edge/partition/mask 정책·hash |
| `ai/config/stgcn-sentence-friendly50-v1.yaml` 신규 | architecture·학습·데이터 프로필·선택 metric 기록 |
| `ai/src/cv_pipeline/prepare_sentence_benchmark.py` 신규 | inventory와 공통 subset 생성·support/coverage/누락 감사 |
| `ai/src/cv_pipeline/stgcn_sequence.py` 신규 | padding-safe ST block·4그룹 readout·global branch |
| `ai/src/cv_pipeline/sentence_models.py` 신규 | `lstm/tcn/stgcn/bilstm` 문장 registry, encoded/output length 계약 |
| `model.py` | 기존 고립 단어 동작 유지. 문장 LSTM의 bidirectional 설정 검증 |
| `sequence.py` | 신규 registry 연결, logits/output_lengths 전달, CTC·decoder 계약 |
| `train_sequence.py` | 새 모델 옵션·graph 설정·multi-gloss val WER 선택·sample 정규화 누적 |
| `sentence_runtime.py` | 모델별 checkpoint 로딩·graph hash·architecture/version 검사 |
| `evaluate_sequence.py` | output length·F1/confusion·다중/단일 분리·coverage |
| `benchmark_sentence_latency.py` 신규 | warmup/synchronize/batch1/길이별 model·decode 지연 |
| `benchmark_sequence.py` | 데이터/예산 공통 키와 architecture별 키 분리, 동일 seed 집합·group aggregation |
| `freeze_sequence_protocol.py` | graph·feature 집합·선택 정책·모델/seed 목록·latency 규약 동결 |
| `sentence_session.py` | ST-GCN recognizer 연결·입력 품질 상태·반복 token 보존 |
| `export_sequence.py` | 신규 모델 가변 B/T export·metadata·decoder 동등성 |
| `ai/tests/test_sentence_stgcn.py` 신규 | 15절 모델·graph·loss 인수 테스트 |
| 기존 sequence/sentence/word49 테스트 | 문장 변경으로 단어·BiLSTM 계약이 깨지지 않는지 회귀 검사 |

같은 `hidden_size/num_layers`라도 기존 hybrid와 새 ST-GCN에서 의미가 다르다. checkpoint에는 명시적 `architecture_version`, node width, ST block 수, global/fusion width, temporal kernel/dilations/stride, graph hash, bidirectionality를 저장하고 추측해서 로드하지 않는다.

run에는 `config.json`, `environment.json`, `data-audit.json`, `history.json`, `best.pt`, `last.pt`, 어휘·manifest·feature 집합 hash, train signer·전이 이력, parameter count를 남긴다. `last.pt`에는 optimizer·RNG·완료 epoch·early stopping 상태가 있어야 하며 같은 설정으로 완료된 epoch 다음부터 재개한다.

## 15. 필요한 검증과 테스트

문서 작성만을 위해 모델 테스트를 새로 만들거나 학습하지 않는다. 아래는 **구현 시 필요한 인수 검증**이다.

| 범위 | 검증 사례·통과 기준 |
|---|---|
| vocabulary | 원본 hash·50개 ID·blank0·중복/정규화 충돌 거부 |
| graph 의미 | 실제 canonical body/face 상수와 node name 일치, 범위/중복 edge/비의도 단절 검사 |
| graph 동작 | 작은 알려진 graph의 한 node 신호가 선언된 이웃에만 전달, 축 순서 일치 |
| 결측 | invalid node의 임의값을 바꿔도 관측 이웃 message 불변, 빈 그룹·전체 결측에서 finite |
| padding | eval에서 짧은 문장 단독 vs 긴 문장과 batch의 실제 logits `atol/rtol` 규약 내 일치 |
| padding 값 | padding feature를 큰 난수로 바꿔도 실제 logits·output_lengths·decode 불변 |
| CTC | `[g,g]`에 3시간 위치 필요, blank로 분리된 반복 보존, 불가능 길이·nonfinite loss 거부 |
| train | forward/backward·gradient·실제 10~20문장 overfit, 진단 run 최종 집계 차단 |
| split/source | signer·group 누출·source partition 불일치·파일 변조·학습 support0 거부 |
| 평가 | OOV reference 보존, 삽입/삭제가 F1/confusion에 반영, 문장 exact와 WER 수기 예 일치 |
| 선택/동결 | val multi-gloss 선택·동률 규칙, test protocol 없는 실행·hash 변경 차단 |
| resume | 결정적 작은 CPU run에서 연속 학습과 epoch 단위 재개 결과 비교 |
| export | B/T가 다른 3개 이상 입력의 eager/export logits 허용 오차·greedy 배열 일치 |
| 회귀 | 기존 isolated classifier와 BiLSTM 문장 경로의 유지 |

graph·padding 테스트는 모델이 겉으로 학습되면서 잘못된 관절이나 batch padding을 이용하는 오류를 막기 위한 필수 검사다. 작은 테스트를 통과했다는 사실로 실제 문장 성능·MediaPipe 적응 성능을 주장하지 않는다.

FP32 eval의 초기 비교 허용치는 `atol=1e-5`, `rtol=1e-4`로 고정한다. logits가 허용 오차 안이어도 greedy 배열은 실제 길이에서 정확히 같아야 한다. 장치·정밀도별 다른 허용치가 필요하면 원인과 새 규약을 test 전에 기록한다.

## 16. 실행 절차와 명령 예시

### 16.1 현재 존재하는 builder로 inventory 생성

다음은 현재 코드에 있는 옵션이다. 이번 작업에서 실행하지 않았다. 출력 경로가 이미 있으면 새 버전을 쓴다. archive receipt·추출 보고서가 일치해야 한다.

```bash
cd /home/modeep/aaa/sms_server
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.build_sentence_manifest \
  --metadata-root /home/modeep/aaa/sms-data/raw/sentence/metadata \
  --vocabulary '/home/modeep/aaa/sms-data/manifests/new friendly labels.txt' \
  --keypoint-root /home/modeep/aaa/sms-data/raw/sentence/keypoints-selected \
  --archive-root /home/modeep/aaa/sms-data/raw/sentence/keypoints-archives \
  --extraction-reports /home/modeep/aaa/sms-data/manifests \
  --angles F \
  --output ai/artifacts/sentence-friendly50-v1/inventory/inventory.jsonl
```

이 builder의 출력은 inventory 후보이며 그대로 feature 학습 대상으로 사용하지 않는다. 14절의 신규 준비 도구로 source 누락·OOV·프로필을 감사하고, 5절의 `data/sentences.jsonl`을 생성한다. 정식 버전은 REAL17/18의 source를 확보한 뒤 고정한다.

### 16.2 준비한 공통 subset의 feature 생성

다음은 현재 feature builder에 있는 옵션이다. 공통 subset을 먼저 생성해야 한다.

```bash
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.build_sentence_features \
  --manifest ai/artifacts/sentence-friendly50-v1/data/sentences.jsonl \
  --splits train val
```

재개할 때는 같은 설정에 `--resume`을 추가한다. 원래 manifest는 변경하지 않고 NPZ와 receipt를 대조해 재사용한다.

### 16.3 개발 후 사용할 학습 CLI 계약안 — 현재 실행 불가

**다음 `--model stgcn`·architecture 옵션은 구현 예정이며 현재 trainer에는 없다.** 14~15절의 개발·검증 후 사용할 예시다.

```bash
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.train_sequence \
  --manifest ai/artifacts/sentence-friendly50-v1/data/sentences.jsonl \
  --vocabulary ai/config/friendly50-v1-labels.txt \
  --output ai/artifacts/sentence-friendly50-v1/runs/stgcn/seed-42 \
  --model stgcn \
  --architecture-version sms-stgcn-ctc-v1 \
  --graph-config ai/config/canonical74-sms-graph-v1.json \
  --node-width 64 --num-st-blocks 4 \
  --temporal-kernel 9 --temporal-dilations 1 2 4 8 \
  --global-width 128 --fusion-width 256 --dropout 0.3 \
  --selection-metric val_multi_gloss_wer \
  --epochs 60 --batch-size 16 --lr 0.0003 --weight-decay 0.0001 \
  --early-stopping 10 --seed 42 --device auto
```

같은 설정에 `--preflight-only`를 추가한 검사와 별도 출력 경로의 `--diagnostic-samples 20` overfit을 먼저 진행한다. seed123/2026은 seed와 출력 경로를 함께 바꾼다. LSTM/TCN도 같은 데이터·예산을 사용하고 각 문장 모델의 설정을 명시한다.

### 16.4 validation → protocol → test

다음 예시는 **신규 모델 loader와 평가 지표 구현을 완료한 뒤** 사용한다. 기존 evaluator와 같은 이름의 CLI라고 해서 현재 코드가 새 ST-GCN을 바로 로드할 수 있는 것은 아니다.

```bash
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.evaluate_sequence \
  --manifest ai/artifacts/sentence-friendly50-v1/data/sentences.jsonl \
  --checkpoint ai/artifacts/sentence-friendly50-v1/runs/stgcn/seed-42/best.pt \
  --split val --scope closed --decoder greedy --batch-size 1 --device auto \
  --output ai/artifacts/sentence-friendly50-v1/reports/stgcn-seed42-val
```

세 모델·세 seed의 validation과 지연 결과로 설정을 선택하고, `freeze_sequence_protocol`을 확장해 checkpoint·graph·데이터·decoder·seed 정책을 고정한다. `benchmark_sequence`는 동일 seed 집합과 공통 계약의 일치를 검사해야 한다.

정식 manifest는 test source 확보 후 고정하고, 최종 protocol 동결 뒤 **고정 manifest의 test feature만** `build_sentence_features --splits test`로 만든다. 이후 evaluator를 `--split test --protocol <고정한protocol.json>`으로 실행한다. 비교 대상·scope·decoder는 동결 기록과 일치해야 한다. test 결과를 보고 graph·어휘·threshold를 수정하지 않는다.

### 16.5 정답 없는 추론·export·서비스 전이

학습된 checkpoint와 신규 loader가 준비된 뒤 `sentence_session`에 `--checkpoint`, 실제 생성한 문장 NPZ의 `--features`, `--sample-id`, `--output`을 전달한다. reference는 전달하지 않고 `predicted_glosses`만 생성하는 경로를 검증한다. 기존 MP4 입력은 같은 canonical adapter·전처리를 거쳐야 한다.

첫 export 형식은 기존 문장 경로와 같은 **TorchScript**를 기본으로 한다. 입력은 `float32 features [B,T,465]`와 `int64 lengths [B]`, 출력은 `logits [B,Tout,51]`와 `output_lengths [B]`다. 어휘·graph·전처리 hash와 decoder 설정을 metadata JSON에 함께 저장한다. ONNX가 필요하면 별도 export·runtime 동등성 검증을 추가하며 TorchScript 생성만으로 ONNX 지원 완료라고 기록하지 않는다.

서비스 전이는 다음 순서로 평가한다.

1. 동일 문장 MP4의 AI Hub OpenPose와 MediaPipe feature를 paired 비교해 손 좌우·검출률·좌표 안정성과 모델 WER 차이를 측정한다.
2. 새 SMS signer의 train/val/test를 사람별로 고정한다. 같은 사용자 영상의 양 extractor 버전도 같은 split에 둔다.
3. 세 모델에 같은 MediaPipe/SMS train 데이터·탐색 예산을 부여해 fine-tuning하고, 원래 AI Hub 비교와 별도 표로 보고한다.
4. 독립 사용자 문장·비수어·OOV·품질 실패·종료 후 응답을 평가한다. 이 단계의 test로 fine-tuning이나 threshold 선택을 하지 않는다.

현재 기본 ST-GCN은 문장 종료 후 인식기다. 입력 중 잠정 결과를 표시하는 기능이나 자동 문장 경계 검출은 별도 과제이며, frame 단위 실시간 확정 출력을 주장하려면 causal convolution·상태 cache·lookahead·decoder 안정화 지연을 별도 설계한다.

## 17. 산출물과 완료 정의

새 산출물은 `/home/modeep/aaa/sms_server/ai/artifacts/sentence-friendly50-v1/` 아래에 두고 외부 원본 데이터를 덮어쓰지 않는다.

```text
sentence-friendly50-v1/
├─ inventory/                     # 원천 주석·OOV·source 누락·제외 이력
├─ data/
│  ├─ sentences.jsonl             # 세 모델의 공통 고정 표본
│  ├─ profile.json                # vocabulary/split/angle/선택 정책/hash
│  ├─ support.csv                 # gloss별 token·signer·multi-gloss support
│  └─ features/                   # NPZ + .meta.json
├─ runs/{lstm,tcn,stgcn}/seed-{42,123,2026}/
├─ ablations/
├─ predictions/                   # reference/예측 배열 분리
├─ reports/                       # val 집계·동결 protocol·test·지연
└─ exports/                       # 모델과 입출력 계약
```

최종 비교 표는 실측 전까지 미측정으로 남기고 가상의 성능 수치를 넣지 않는다.

| Model | Multi WER↓ | S/D/I | Exact match↑ | Token Macro F1↑ | Critical recall↑ | p95 recognition↓ | Active params↓ |
|---|---:|---|---:|---:|---:|---:|---:|
| LSTM-CTC | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 |
| TCN-CTC | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 |
| ST-GCN-CTC | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 |

완료 체크리스트:

- [ ] 지정 50개·ID 순서·hash·51차원 head를 고정했다.
- [ ] inventory와 학습 대상의 차이, 현재 후보 8,262/1,181개에서의 QA 제외를 설명할 수 있다.
- [ ] `돈`의 단일 gloss support를 보존하고 희소 gloss의 문장 내 사용 한계를 보고했다.
- [ ] REAL17/18 source를 포함한 고정 manifest와 signer/partition/중복 검사가 있다.
- [ ] ST block이 노드 축을 유지하고 graph 의미·결측·padding 불변성·CTC 반복 검사를 통과했다.
- [ ] 실제 자연 문장 overfit과 세 모델×세 seed의 학습·val 선택·history가 존재한다.
- [ ] 동일 표본의 WER/S/D/I·multi/single·token F1/recall·confusion을 산출했다.
- [ ] graph ablation·실측 batch1 지연·parameter·메모리를 비교했다.
- [ ] test 전에 protocol을 동결하고 최종 평가·실패 사례·coverage를 기록했다.
- [ ] 추론이 정답 입력 없이 순서·반복을 보존한 `predicted_glosses`를 반환한다.
- [ ] export의 가변 길이 일치와 MediaPipe/SMS 독립 signer 평가를 구분해 기록했다.
- [ ] ST-GCN 채택/미채택 이유를 동일 조건의 실측으로 설명할 수 있다.

## 18. 이번 조사 범위와 참조

이번에 수행한 작업은 기존 Markdown·관련 코드·지정 label 확인, train/val F 주석의 후보 재집계, 기존 추출 보고서 대조, 압축 receipt/파일 소재와 Torch 환경 확인, 설계서 작성이다. val 통계는 Training의 REAL06/08에 대한 데이터 QA 결과이며 REAL17/18의 예측·test 성능은 확인하지 않았다. 기존 압축본의 전체 hash 재계산, 전체 frame 품질 검사, 신규 ST-GCN 구현, pytest, 학습, benchmark, export는 실행하지 않았다.

로컬 주요 근거:

- [최신 문장 BiLSTM 인계서](/home/modeep/aaa/sms_server/BiLSTM!!!.md)
- [318개 어휘의 별도 계획](/home/modeep/aaa/sms_server/BiLSTM_new-word_sentence.md)
- [의미 정정 49단어 학습 보고서](</home/modeep/aaa/sms_server/new label BiLSTM word.md>)
- [구형 split 누출 분석](</home/modeep/aaa/sms_server/LSTM progess1.md>)
- [5방향 추출 가이드](/home/modeep/aaa/sms_server/SENTENCE_KEYPOINT_ALL_ANGLES.md)
- [압축 보관 가이드](/home/modeep/aaa/sms_server/SENTENCE_KEYPOINT_ARCHIVES.md)
- [현재 모델](/home/modeep/aaa/sms_server/ai/src/cv_pipeline/model.py)
- [현재 문장 trainer](/home/modeep/aaa/sms_server/ai/src/cv_pipeline/train_sequence.py)
- [현재 feature builder](/home/modeep/aaa/sms_server/ai/src/cv_pipeline/build_sentence_features.py)

기술적 1차 자료:

- [Yan, Xiong, Lin, ST-GCN, AAAI 2018](https://arxiv.org/abs/1801.07455): skeleton 공간·시간 모델의 출발점.
- [저자 ST-GCN 구현](https://github.com/yysijie/st-gcn): 원형과의 구조 차이를 확인하는 참조.
- [Graves et al., CTC, ICML 2006](https://www.cs.toronto.edu/~graves/icml_2006.pdf): 분절되지 않은 입력 sequence와 label 열의 학습.
- [PyTorch CTCLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.modules.loss.CTCLoss.html): loss 입력·blank·길이·zero_infinity 규격. 실행 환경은 본 조사 시점의 2.9.1+cpu로 별도 고정한다.
