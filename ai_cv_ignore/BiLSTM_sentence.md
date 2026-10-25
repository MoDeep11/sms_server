# 기존 50-label 기반 BiLSTM 문장 수어 → gloss sequence 개발 계획

- 작성·실물 확인일: 2026-10-20 (Asia/Seoul)
- 저장소: `/home/modeep/aaa/sms_server`
- 데이터 루트: `/home/modeep/aaa/sms-data`
- 출력 범위: **문장 단위의 연속 수어를 입력받아, 단어 단위 gloss sequence를 순서대로 출력한다.**
- 현재 판정: **의미 정정 49-label 고립 단어 baseline 학습 완료. 실제 연속 문장 BiLSTM-CTC 학습 완료와는 구분한다.**
- 이번 수정 범위: 모델의 최종 출력을 gloss sequence로 확정하고 데이터·평가·완료 기준을 정정한다. 한국어 문장 생성은 개발 범위에서 제외한다.

데이터 통계와 과거 코드 점검 결과는 최초 조사 시점의 기록이다. 이후 완료한 49-label baseline과 원천 정리 내역은 [단어 모델 학습·시험 보고서](</home/modeep/aaa/sms_server/new label BiLSTM word.md>)를 따른다.

## 1. 현재까지의 작업 문맥과 확인 결론

### 1.1 문서의 시점과 우선순위

기존 문서는 작성 시점이 달라 일부 “현재 상태”가 서로 다르다. 실제 파일과 코드를 먼저 확인하고 다음 순서로 해석했다.

| 문서 | 작업 문맥 | 현재 해석 |
|---|---|---|
| `prompt.md`, `explain.md`, `ai/CV_TRAINING_PLAN.md` | SMS 서비스 목적, 초기 74점·529차원 파이프라인, 서버 골격 | 초기 설계 기록. 현재 학습 입력은 465차원 |
| `how to train.md`, `how to combinate.md`, `how many.md`, `biLSTM.md` | 선택 다운로드, 50단어 MVP, OpenPose/MediaPipe 차이, 단계별 확장 | 문장 ID 분류 대신 연속 gloss 인식으로 확장한다는 원칙 유지 |
| `how to trian2.md`, `how to train3.md` | 실제 JSON, common2d, crop, benchmark·문장 학습 설계 | 이후 구현·실험 기록으로 완료 여부를 갱신해야 함 |
| `how to benchmark and make a sequence.md` | 고립 단어·word spotting·연속 문장·번역 분리 | 본 계획의 태스크 구분에 반영 |
| `BiLSTM test.md` | 2026-10-05 고립 단어 학습 결과 | T45/seed42 모델은 실제 존재 |
| `LSTM progess1.md` | 2026-10-06 기존 split의 공식 test 오염 발견 | 구형 checkpoint를 독립 test 모델로 재사용하면 안 됨 |
| `BiLSTM test2.md` | 2026-10-06 다중 구조, official split v2, CTC 코드 구현 | “문장 모델 완료”는 코드 구현 완료이며 실제 문장 학습 완료가 아님 |
| `data_analysis.md` | 2026-10-07 의미가 다른 4개 WORD ID 발견 | 재학습 전에 반드시 반영할 데이터 정정 |
| `backend/AGENTS.md`, `backend/CONTRIBUTING.md` | 백엔드 구조·검증·기여 규칙 | 서비스 연결 단계에서 적용 |

### 1.2 최초 산출물 점검 당시의 학습 상태

| 대상 | 확인 근거 | 판정 |
|---|---|---|
| 50-label 고립 단어 BiLSTM | 외부 run의 `best.pt`, epoch 56, 50-class head, val macro-F1 `0.9711238445` | 학습됨. 문장 인식 성능이 아님 |
| 10-label 모델 비교 | `ai/artifacts/model-smoke/`의 4개 구조, 각 epoch 1 | 실행 경로 검증용 학습 |
| 문장 BiLSTM-CTC | `sequence.py`, `train_sequence.py`, `evaluate_sequence.py`, `benchmark_sequence.py` 존재 | 코드 구현됨 |
| 실제 문장 checkpoint | 확인한 checkpoint에 `task=continuous_sign_recognition_ctc`, `ctc_head.*`, `gloss_to_id`를 갖춘 결과 없음 | 학습 완료 근거 없음 |
| 문장 학습 데이터 | 학습용 sentence JSONL 및 `[T,465]` 문장 feature NPZ 미발견 | 학습 입력 미준비 |

실물 확인 범위는 저장소 `ai/`, 외부 데이터의 `runs/`, `derived/`, `manifests/`, `raw/sentence/`이다. 다른 서버·원격 저장소의 학습 여부는 이 판정 범위 밖이다.

확인한 고립 단어 checkpoint:

```text
/home/modeep/aaa/sms-data/runs/bilstm-common2d-t45-seed42-cpu-v2/best.pt
```

이 checkpoint는 BiLSTM 2층, hidden 256, bidirectional, 입력 465차원이다. CTC head가 없고 단어 50개 중 하나를 고르는 모델이다. 디렉터리 이름의 `-v2`도 공식 split v2를 뜻하지 않는다. 연결된 shard의 실제 `split_version`은 `real18-signer-12-3-3-v1`이다.

### 1.3 문장 주석은 있으나 현재 50개 어휘로 연속 문장을 만들 수 없음

`BiLSTM test2.md`의 데이터 부재 설명을 현재 파일시스템과 대조한 결과, **REAL/SEN 형태소 주석은 이미 로컬에 있다.**

```text
/home/modeep/aaa/sms-data/raw/sentence/metadata/train/morpheme/
/home/modeep/aaa/sms-data/raw/sentence/metadata/validation/01_real_sen_morpheme/
```

2026-10-20 검사 결과:

| 항목 | 확인값 |
|---|---:|
| 전체 문장 형태소 JSON | 180,000개: Training 160,000 / Validation 20,000 |
| SEN ID | 2,000개 |
| signer | REAL01~REAL18, 18명 |
| 정면 F 주석 전수 검사 | 36,000개: Training 32,000 / Validation 4,000 |
| 정면 주석에 나타난 서로 다른 gloss | 443개, 앞뒤 공백 제거 기준 |
| 현재 50개 어휘만으로 전체 gloss를 설명하는 F 표본 | 269개, 17개 SEN ID |
| 위 표본 중 gloss가 2개 이상인 표본 | **0개** |
| `다리` 제외 49개 어휘로 제한한 결과 | 동일: 269개, 17개 SEN ID, 모두 한 gloss |
| 한국어 문장 reference | 이번 gloss sequence 학습·평가에는 필요하지 않음 |

분석은 `data`를 `start` 순서로 정렬한 후 `attributes[].name` 전체를 읽고 앞뒤 공백을 제거한 뒤, 빈 정답을 제외해 모든 token의 어휘 포함 여부를 검사했다. 정면 F 기준의 결과이며 다른 4각도의 전체 token 정합성은 후속 audit 대상이다. 위 17개 SEN ID가 모든 signer에 완전하게 존재한다는 뜻도 아니다.

예를 들어 `SEN0001`은 `[왼쪽]`, `SEN0003`은 `[오른쪽]`이다. 파일명에 SEN이 있어도 여러 단어가 자연스럽게 연결된 문장 학습 표본으로 간주할 수 없다. 50개 안의 단어만 골라 OOV를 삭제하면 원본 문장의 의미와 정답이 달라진다.

추가로 `NIA_SL_SEN1573_REAL14_U_F`, `NIA_SL_SEN1085_REAL11_U_F` 같은 이름이 있어 angle은 마지막 token으로 해석해야 한다. WORD1536에서 해결한 semantic ID 정규화 원칙을 SEN에도 적용한다.

**따라서 우선 경로는 기존 응급 어휘로 자연스러운 문장을 별도 수집하는 것이다.** AI Hub SEN은 어휘 확장이 필요한 별도 실험으로 남긴다. 학습에는 주석의 정답 gloss sequence와 대응하는 실제 문장 feature가 필요하다. 한국어 문장 정답의 부재는 이번 태스크의 학습 장애물이 아니다.

## 2. 개발 목표와 출력 범위

### 2.1 목표 파이프라인

```text
사용자가 시작/종료한 자연스러운 짧은 수어 문장
  → AI Hub OpenPose 또는 MediaPipe의 canonical74 common2d
  → 문장 길이를 보존한 [T,465] feature
  → LayerNorm + 2-layer BiLSTM(hidden=256, bidirectional)
  → 프레임별 Linear(512 → V+1)
  → CTC loss / CTC decoding
  → 순서 있는 단어 단위 gloss sequence (최종 출력)
```

V는 의미 검수가 끝난 gloss 개수다. 초기에는 49개, 올바른 `다리(신체)` 데이터를 확보한 뒤 원래 목표인 50개로 복귀한다. CTC 출력은 각각 50차원 또는 51차원이며, 추가 1개는 blank다.

고립 단어의 attention pooling과 분류 head는 문장 예측 경로에서 사용하지 않는다. 문장 전체를 한 벡터로 합치면 프레임별 정렬을 학습할 수 없으므로 encoder의 시간별 출력을 CTC head에 직접 전달한다.

### 2.2 입력 문장과 출력 gloss의 단위를 구분

- **입력:** 단어 경계를 미리 나누지 않은 문장 전체의 연속 수어 영상/feature.
- **출력:** 수어 동작의 순서를 따르는 단어 단위 gloss 배열. 예: `["숨차다", "돕다", "제발"]`.
- **학습 정답:** 동일 문장 구간의 정답 gloss sequence. 한국어 어순에 맞춘 문장으로 재작성하지 않는다.
- **평가:** 정답 배열과 예측 배열의 token 순서·누락·삽입·치환·반복을 비교한다.

이 문서에서 문장 단위 수어 번역은 연속수어 인식(영상→gloss sequence)을 뜻한다. 최종 결과는 gloss 배열이며, 한국어 문장 생성기나 gloss-to-Korean 학습은 범위에 포함하지 않는다.

처음에는 시작/종료 버튼으로 문장 경계를 주는 방식으로 구현한다. BiLSTM은 문장 전체 문맥을 사용하므로 종료 후 결과를 확정하는 모델이다. 고립 단어 sliding-window의 중복 제거를 문장 학습으로 간주하지 않는다. 프레임 즉시 확정이 필요한 causal streaming은 별도 후속 실험이다.

## 3. 기존 50-label의 의미 정정과 encoder 재학습

### 3.1 우선 제외할 원천 WORD ID

[data_analysis.md](/home/modeep/aaa/sms_server/data_analysis.md)의 수동 의미 검수 결과를 반영한다.

| WORD ID | 기존 label | 실제 확인 의미 | 처리 |
|---|---|---|---|
| WORD0005 | 눈 | 내리는 눈 | 모든 split에서 제외 |
| WORD1599 | 다리 | 건너는 다리 | 모든 split에서 제외 |
| WORD2553 | 찔리다 | 양심에 찔리다 계열 | 모든 split에서 제외 |
| WORD2639 | 팔 | 숫자 8 | 모든 split에서 제외 |

원본 파일은 보존하고 manifest에서만 제외한다. `눈/찔리다/팔`은 각각 WORD1372/WORD2481/WORD1147이 남는다. `다리`는 올바른 다른 WORD ID가 없으므로 대체 자료 전에는 49-class로 명시한다.

아래는 원천 정리 전 official-test-v2 CSV에 위 필터를 적용해 재확인한 분포다. 이후 정정 manifest·shard 제작과 49-label checkpoint 학습·시험을 완료했으며, 현재 재사용할 baseline은 [단어 모델 보고서](</home/modeep/aaa/sms_server/new label BiLSTM word.md>)를 참조한다.

| 항목 | 기존 | 의미 정정 후 |
|---|---:|---:|
| clips | 5,955 | 5,595 |
| labels | 50 | 49 |
| WORD IDs | 68 | 64 |
| train | 4,615 | 4,335 |
| val | 670 | 630 |
| test | 670 | 630 |

`감염병`과 `급하다`의 결합 표현은 compound/variant 정보를 보존한다. 문장 annotation에서는 `감염병`을 하나의 gloss로 유지할지 분해할지 먼저 확정한다. 초기에는 검수된 기존 개념 단위를 유지하며, 구성 요소를 별도 token으로 분해하면 새 어휘 버전으로 취급한다.

SEN과 새 촬영 문장도 동음이의어 의미를 다시 검수한다. WORD ID 제외 규칙을 label 문자열 전체 삭제로 바꾸지 않는다. 예를 들어 올바른 신체 `눈`은 유지해야 한다.

### 3.2 기존 checkpoint를 그대로 전이하면 안 되는 이유

구형 v1 checkpoint는 REAL17/18을 train에서 보았다. 이 가중치에서 시작한 문장 모델도 REAL17/18에 대해 unseen-signer라고 주장할 수 없다. encoder 동결이나 head 교체로 이 문제가 사라지지 않는다.

의미 정정 49-label baseline은 이미 학습·시험됐으며 [결과 보고서](</home/modeep/aaa/sms_server/new label BiLSTM word.md>)의 checkpoint를 우선 활용한다. 아래는 그 사전학습 protocol과 재현 순서다.

기본 전이 경로:

1. 의미 정정된 49-class manifest와 label list를 생성한다.
2. official-test-v2의 train/val/test signer를 보존한다.
3. **random initialization부터** 고립 단어 BiLSTM을 다시 학습한다.
4. train에 참여한 signer와 validation 선택에 사용한 signer를 checkpoint provenance에 저장한다.
5. 문장 test signer와 사전학습·미세조정·모델 선택 이력의 교집합이 없는 encoder만 전이한다.

기존 `best.pt`는 과거 재현·데모용으로 보존한다. 문장 학습을 위해 전체 4개 모델 benchmark를 먼저 끝낼 필요는 없다. 정정 BiLSTM encoder 확보와 문장 데이터 준비를 우선 진행한다.

### 3.3 49 → 50 복구와 어휘 확장

- 신체 `다리`의 자연스러운 단어·문장 표본을 여러 signer와 split에 확보한다.
- 다른 촬영 source에서 확보하면 `다리`만 source 차이로 구분되는 문제가 없는지 검수한다.
- 50개 모두 각 평가 split에 실제 support가 있는지 확인한다.
- 49개 목록은 기존 순서에서 `다리`만 제거해 별도 파일로 저장한다. 50개 복구 시 원래 순서를 복원하고 ID map을 새 버전으로 고정한다.
- 현재 `train_sequence.py`는 isolated checkpoint label map과 문장 vocabulary의 순서까지 정확히 같아야 전이를 허용한다. 50-class checkpoint를 49개 vocabulary에 바로 넣으면 실패한다.
- 49→50 또는 문법·기능 gloss 추가 시에는 명시적인 encoder-only 전이 옵션과 source/target vocabulary 기록을 구현한다. 부분적으로 다른 encoder shape를 조용히 건너뛰지 않는다.

CTC blank는 정렬상의 빈 출력이다. OOV나 unknown 의미를 대신하는 label이 아니다. 범위 밖 token을 blank로 바꾸거나 삭제해서 50개 어휘에 맞추지 않는다.

## 4. 실제 연속 문장 데이터 확보 계획

### 4.1 우선 경로: 응급 표현을 자연스럽게 새로 촬영

| 단계 | 수집 설계 목표 | 용도 |
|---|---|---|
| 작은 실데이터 gate | 10~20개 발화 유형, 6명 이상, 2개 세션 | 4/1/1명 수준의 사람 분리로 학습 경로·주석 품질 검증 |
| 파일럿 | 100~300개 발화 유형, 15~20명, 2개 이상 세션·반복 | signer 일반화 및 새로운 gloss 조합 평가 |
| 제품 평가 확장 | 카메라·거리·조명·가림 조건 다양화 | MediaPipe domain gap 및 사용 조건별 평가 |

위 수치는 수집 계획이며 확보한 데이터 수가 아니다. 발화 유형은 sentence class가 아니라 다양한 gloss 조합을 만드는 설계 단위다. 동일 발화 5각도는 독립적인 5회 촬영으로 세지 않는다.

각 발화는 농인 한국수어 사용자·수어 전문가가 목표 의미와 자연스러움을 검수한다. 한국어 어순대로 단어 수어를 나열하도록 강요하지 않는다. 50개 어휘만으로 표현할 수 없는 의미가 확인되면 인식 범위를 좁히거나 기능 gloss를 추가하는 다음 버전으로 분리한다.

필수 수집·주석 항목:

- 문장 전체 영상 또는 문장 전체의 landmark sequence, 실제 시간축·fps.
- 검수된 순서 있는 gloss sequence. 한국어 문장 reference는 필수 수집 항목이 아니다.
- 익명 signer ID, session ID, utterance/capture group, angle, 촬영 source.
- 원본·파생 관계, semantic status, 검수자·검수 시점.
- 가능하면 형태소 경계와 비수지 표현. CTC 학습에 정확한 단어 경계는 필수가 아니나 오류 분석에 활용한다.
- 동일 gloss 반복, 한손/양손 연결, 부정·좌우 방향·긴 동작을 포함한 검증 표본.

예시 목표 의미는 “숨이 차요. 도와주세요.”, “왼팔이 아파요.” 등으로 잡되 실제 gloss 정답은 촬영·검수 결과로 확정한다. 필요한 의미가 vocabulary에 없는데 임의의 token으로 대체하지 않는다.

### 4.2 대안 경로: AI Hub SEN을 활용하는 어휘 확장 실험

현재 정면 검사에서는 기존 50개 어휘로 구성된 다중 gloss 표본이 0개다. SEN을 활용하려면 다음을 먼저 수행한다.

1. 전체 angle의 표기·시간 순서·중복·어휘 포함률을 audit한다.
2. 정면에서 관측한 443개 gloss와 추가 audit 결과 중 목표 도메인에 필요한 부분집합을 선정한다. 무조건 전부 추가하지 않는다.
3. 의미를 보존한 전체 문장만 선택하고 OOV가 있는 표본은 격리한다.
4. 선택한 SEN의 실제 keypoint 또는 MP4를 확보한다. 주석의 URL을 다운로드 완료로 간주하지 않는다.
5. 형태소 주석을 시간순으로 정렬해 문장별 정답 gloss sequence를 만들고 실제 동작과 대조한다. 한국어 문장 정답은 만들지 않아도 되며, SEN ID·파일명으로 gloss를 추정하지 않는다.
6. 응급 49/50-gloss 실험과 data/vocabulary version·평가 결과를 분리한다.

고립 단어 clip을 이어 붙이는 합성 문장은 decoder·loss·배치의 smoke test에만 쓴다. 실제 coarticulation과 전이 동작을 학습한 문장 성능으로 보고하지 않는다.

## 5. 데이터 계약·전처리·split 설계

### 5.1 문장 JSONL

현재 loader의 필수 필드인 `sample_id`, `signer_id`, `split`, `features_path`, `glosses`를 유지한다. 학습·평가의 정답은 `glosses` 배열이다. `korean_text`와 한국어 문장 reference는 필수가 아니며 모델 입력·출력·완료 조건에 사용하지 않는다. 다음은 형식 예시이며 실제 학습 표본이 아니다.

```json
{"sample_id":"EMG_P01_S01_0001_F","signer_id":"P01","split":"train","features_path":"features/EMG_P01_S01_0001_F.npz","glosses":["숨차다","돕다","제발"],"utterance_group":"P01_S01_0001","template_group":"breathing_help_01","session_id":"S01","feature_source":"mediapipe","schema_version":"canonical74-common2d-v1","feature_version":"common2d74-v1","split_version":"emergency-sentence-signer-v1"}
```

NPZ의 기본 계약:

```text
features:       float32 [T,465]
frame_mask:     bool [T]       # 문장 안 실제 시간 위치, batch 뒤쪽 padding만 False
landmark_mask:  [T,74]         # 검출 실패 표시. feature 안에도 포함
```

source fps, timestamp, 전처리·어휘·split 버전 및 hash는 sidecar metadata 또는 NPZ에 보존하고 loader에서 교차 검사한다. 현재 loader는 features/frame_mask만 읽으므로 이 검증은 추가 구현 사항이다.

### 5.2 문장 길이를 보존하는 전처리

- 단어의 start/end마다 영상을 잘라 이어 붙이지 않고 문장 안의 연결 동작을 유지한다.
- 원본 문장 길이를 15/30/45/60프레임 하나로 압축하지 않는다.
- 기존 `preprocess_sequence(..., target_frames=T)`를 재사용하는 wrapper에서 문장 시간축을 보존한다. 현재 `build_shards.py` CLI는 고립 단어용이므로 별도 sentence builder가 필요하다.
- 좌표 순서와 정규화는 현재 common2d 465차원을 유지한다: xy 148 + velocity 148 + landmark mask 74 + hand-local xy 84 + geometry 11.
- 전체 검출 누락 frame도 문장 시간 위치는 유지하고 landmark mask로 구분한다. 긴 누락은 QA에서 격리한다. 중간의 mask 0을 input length 차감으로 처리하면 마지막 정답 동작이 잘릴 수 있다.
- padding mask와 landmark 관측 mask를 분리한다. 배치 padding mask는 `True...True, False...False` 형태만 허용한다.
- 초기 시간 정책은 실제 frame/timestamp 보존이다. fps와 frame-count/duration 불일치를 기록하고 심한 불일치는 격리한다. fps 통일·시간 resampling을 도입하면 velocity 의미와 전처리 버전을 함께 고정한다.
- MediaPipe normalized xy는 width/height를 곱해 pixel-equivalent로 바꾼 뒤 shoulder normalization을 적용한다.

주의: `webcam_demo.py`의 pixel 변환과 달리 현재 `extract_mediapipe.py`는 normalized xy를 그대로 넘긴다. 문장 영상 추출에 그대로 사용하지 말고 공통 adapter로 통합한 후 검증한다.

### 5.3 split과 사전학습 누출 방지

AI Hub REAL signer를 쓰는 실험은 다음 원칙을 재사용한다.

| split | signer |
|---|---|
| train | REAL01~16 중 REAL06/08 제외 |
| val | REAL06, REAL08 |
| test | REAL17, REAL18 |

새 촬영은 별도 익명 signer 목록으로 사람 단위 분리한다. 파일럿 20명 구성 시 12/3/5명은 출발안이며, 실제 확보 인원·어휘 coverage를 보고 학습 전에 고정한다.

두 일반화 평가를 구분한다.

1. **unseen signer:** train과 같은 발화 유형이 있어도 사람은 겹치지 않는다.
2. **unseen composition:** test 사람도 겹치지 않고 해당 gloss 조합·유사 template도 train/val에 없다. 각 구성 gloss 자체는 train에서 학습된 범위여야 한다.

같은 촬영의 여러 angle·재인코딩·augmentation은 `utterance_group`으로 묶는다. 서로 다른 사람이 수행한 같은 template까지 항상 같은 split에 묶는 규칙은 unseen-signer 평가에 적용하지 않는다. template 분리는 unseen-composition 평가의 별도 제약이다.

반드시 검사할 항목:

- signer/group/sample 중복·누출 0.
- pretrain 및 모델 선택 이력에 sentence test signer가 없음.
- split/version/hash 일치, 모든 feature 경로 존재.
- 유지할 어휘의 train support, 평가할 어휘의 val/test support 명시.
- 모든 target에 OOV 0, NaN/Inf 0, 465차원 및 dtype 일치.
- 충분한 실제 2개 이상 gloss 문장 수와 길이·angle·signer 분포.
- val/test augmentation 없음, 합성 문장과 실제 문장 결과 분리.

## 6. 기존 CTC 코드에서 정식 학습 전에 보완할 항목

현재 자동 테스트 통과는 실제 문장 학습 완료를 의미하지 않는다. 특히 기존 sequence 테스트의 forward·encoder 전이는 TCN으로 검사하고 있어 BiLSTM의 가변 길이 학습을 추가 검증해야 한다.

| 우선순위 | 현재 코드의 한계 | 필요한 수정과 완료 조건 |
|---|---|---|
| P0 | `GlossLSTM.encode()`가 frame_mask를 사용하지 않음 | 실제 길이로 packed sequence를 구성하고 다시 펼친다. 같은 짧은 문장을 단독/긴 문장과 함께 추론할 때 유효 구간 logits가 eval 기준 허용 오차 내 일치해야 함 |
| P0 | CTC input length가 `frame_mask.sum()`이지만 중간 누락을 압축하지 않음 | 문장 시간 길이와 검출 실패를 분리하고 뒤쪽 padding만 길이에서 제외 |
| P0 | 현재 `T >= U`만 검사 | 인접 동일 gloss 쌍 수를 R이라 할 때 `T >= U + R` 검사. 예: `[아프다,아프다]`는 최소 3 step 필요 |
| P0 | `zero_infinity=True`가 불가능한 정렬의 loss를 0으로 숨길 수 있음 | 길이·반복·finite loss를 사전 검사하고 invalid alignment 수를 기록. 불가능한 표본은 train에 진입하지 않음 |
| P0 | sentence loader의 버전·수치·split 검사 부족 | unknown split, 비정상 shape/dtype/NaN, 빈 target 정책, hash 및 CTC task 불일치를 명시적으로 거부 |
| P0 | encoder 전이가 shape-compatible 일부 key만 로드할 수 있음 | 구조·입력 schema 확인 후 필수 encoder key 전체 전이, 제외 head·누락 key를 기록 |
| P0 | evaluator가 manifest와 checkpoint의 provenance를 대조하지 않음 | 학습 전에 저장한 split/vocabulary/feature hash와 일치할 때만 평가 허용 |
| P1 | checkpoint에 optimizer/RNG/resume 정보 부족 | optimizer, epoch, RNG, seed, 환경·source checkpoint hash를 저장하고 resume 재현성 검증 |
| P1 | sequence 집계가 path 위주 비교이며 중복 seed 검사가 부족 | content hash·학습 예산·decoder 설정·중복 seed를 검사. scratch/transfer는 별도 집계 |
| P1 | 현재 export/session이 고립 단어 모델을 전제 | sentence 전용 가변 T export·추론 경로 추가. 기존 `export.py`를 CTC checkpoint에 그대로 사용하지 않음 |

짧은 문장을 긴 batch의 뒤쪽 padding과 함께 BiLSTM에 그대로 넣으면 역방향 LSTM이 padding의 영향을 받는다. 이는 문장 모델의 핵심 정확성 항목이므로 정식 run 전에 해결한다.

background 문장의 빈 gloss 정답은 별도 정책·테스트를 추가한 뒤 지원한다. CTC blank를 의미상 unknown으로 학습하지 않는다.

## 7. BiLSTM-CTC 학습 실험

### 7.1 학습 단계

| 실험 | 내용 | 완료 판단 |
|---|---|---|
| S0 | 합성 또는 작은 fixture의 forward/backward·CTC decoding | finite loss/gradient, checkpoint 재로딩 일치. 실제 문장 점수로 보고하지 않음 |
| S1 | 10~20개 실제 연속 문장 표본 overfit | train gloss WER ≤ 0.05, 반복 gloss 보존, blank-only collapse 없음 |
| S2 | 실제 문장 scratch BiLSTM-CTC | signer-disjoint validation WER 기록 |
| S3 | 정정 isolated encoder로 초기화한 BiLSTM-CTC | S2와 동일 데이터·seed·예산에서 전이 효과 비교 |
| S4 | MediaPipe 실제 서비스 문장으로 미세조정 | OpenPose/MediaPipe 및 실제 촬영 source별 결과 분리 |
| S5 | 모든 선택 동결 후 최종 평가 | 실제 unseen signer·composition holdout 결과 저장 |

S2/S3는 각각 seed 42/123/2026으로 수행한다. 단일 최고 seed만 제시하지 않고 mean±std를 보고한다. 모델 선택은 validation에서 끝내고 test 개봉 전에 평가할 seed 또는 ensemble 정책까지 고정한다.

초기 권장값의 learning rate와 동결 기간은 scratch/transfer에서 다르므로 그 비교는 학습 정책 전체의 차이다. encoder 초기값 자체의 효과를 분리할 때는 두 실험의 learning rate와 동결 기간(0 epoch)을 같게 한 대조 실험을 추가한다. 각 정책의 탐색 횟수도 동일하게 제한한다.

### 7.2 기본 설정

| 항목 | 초기값 |
|---|---|
| encoder | BiLSTM 2층, hidden 256, bidirectional |
| input/output | `[B,T,465]` → `[B,T,V+1]` |
| dropout | 0.3 |
| loss | CTCLoss, blank=0 |
| optimizer | AdamW, weight decay 1e-4 |
| learning rate | scratch 3e-4, 전이 1e-4부터 비교 |
| batch size | 16부터 시작, 실제 최대 T와 GPU 메모리로 조정 |
| epochs / early stopping | 최대 60 / val gloss WER 최소값, patience 10 |
| gradient clipping | 1.0 |
| freeze | 전이 실험의 첫 5 epoch encoder 동결 후 해제 |
| decoder | greedy baseline, beam search는 validation에서 별도 선택 |

초기 train augmentation은 작은 coordinate jitter와 짧은 landmark dropout부터 검증한다. target 동작을 잘라 없애는 crop은 쓰지 않으며 시간 변형 후에도 CTC 길이 조건을 재검사한다. 좌우 flip은 기본 사용하지 않는다.

현재 sequence trainer에는 differential learning rate, augmentation, 길이 bucketing이 구현돼 있지 않다. 위에서 명시한 기존 CLI 옵션만 즉시 사용 가능하며 추가 기능은 구현 후 실험 설정에 기록한다.

### 7.3 실행 환경

현재 `.venv`에서 PyTorch `2.9.1+cpu`, CUDA available=False, device count=0을 확인했다. 작은 QA·overfit은 CPU에서 가능하다. 정식 3-seed 문장 학습은 GPU를 사용할 수 있는 환경에서 진행하고, 사전에 해당 장치에서 forward/backward가 되는지 확인한다.

원천 JSON 전체 대신 검증한 문장 feature와 고정 manifest를 GPU 환경으로 옮긴다. 학습 시간·메모리·문장 길이를 작은 run에서 측정한 후 전체 소요량을 추정한다. 현재 환경에서 정식 학습이 끝났다고 기록하지 않는다.

## 8. Gloss decoding과 최종 출력 계약

### 8.1 프레임 출력을 단어 sequence로 변환

BiLSTM-CTC는 각 실제 시간 위치에서 `V+1` logits를 출력한다. 추론에서는 padding을 제외한 길이까지만 greedy CTC decoding을 적용한다. 같은 경로의 인접 동일 ID를 축약한 뒤 blank를 제거하고, 남은 ID를 고정 vocabulary의 gloss로 변환한다. 학습 loss는 추론 경로에 필요하지 않다.

반복된 실제 단어는 보존한다. 경로 `[아프다, blank, 아프다]`의 최종 결과는 `["아프다", "아프다"]`다. 결과 배열에 일반적인 연속 중복 제거를 추가해 이를 하나로 줄이지 않는다. prefix beam search는 validation에서 WER 개선을 확인한 경우 별도로 선택한다.

### 8.2 반환 형식과 추론 경계

문장 하나의 반환 예시:

```json
{"sample_id":"EMG_P01_S01_0001_F","predicted_glosses":["숨차다","돕다","제발"]}
```

- `predicted_glosses`가 최종 결과다. blank/padding ID와 vocabulary 밖 token을 출력 배열에 넣지 않는다.
- 수어 수행 순서와 원래 gloss 경계를 유지한다. 한국어 문장 어순으로 정렬하거나 조사·어미·문장부호를 만들어 붙이지 않는다.
- 화면에서 공백으로 이어 보여줄 수 있으나, 저장·전송의 기준 형식은 token 경계가 명확한 배열이다.
- 평가용 `reference_glosses`와 예측용 `predicted_glosses`를 별도로 저장한다. 실제 추론은 정답 gloss나 한국어 문장을 입력받지 않는다.
- 문장 시작/종료 세션은 feature를 모아 한 번의 전체 sequence를 반환한다. 서로 겹치는 단어 분류 window의 결과를 단순 연결하는 방식과 구분한다.
- 무동작/품질 불량의 빈 출력 또는 불확실 상태는 별도 정책·검증 결과와 함께 보고하고 임의의 gloss를 채워 넣지 않는다.

## 9. 평가 지표와 수용 기준

| 평가 범위 | 필수 항목 |
|---|---|
| gloss 인식 | corpus WER=(S+D+I)/N, S/D/I 개수·비율, sentence exact match |
| 세부 분석 | signer, angle, 길이, gloss·compound·반복, seen/unseen composition별 결과 |
| gloss 의미 검수 | 핵심 증상·요청·부정·좌우를 나타내는 정답 gloss의 누락·치환·삽입 사례 |
| 동작 품질 | blank-only/무동작 오출력, OOV 거부·불확실 처리, 장시간 landmark 누락 |
| 지연·자원 | 문장 종료 후 feature→BiLSTM-CTC→gloss decoding의 p50/p95, 최대 T, peak RAM/VRAM |

`sentence_exact_match`는 예측 gloss 배열 전체가 정답 gloss 배열과 순서·길이·반복까지 일치하는 비율이다. 한국어 문장의 일치율이 아니다. 기존 코드에 한국어 평가 옵션이 있더라도 이번 평가에는 사용하지 않는다.

초기 연구 gate 제안은 다음과 같다. 실측 성능이나 배포 보장치가 아니다.

- 데이터 gate: 의미 정정·누출·OOV·NaN·CTC 불가능 정렬 오류 0.
- 작은 실제 문장 overfit gate: train WER ≤ 0.05.
- 파일럿 목표: unseen-signer validation gloss WER ≤ 0.30을 초기 점검선으로 사용하고 S2/S3 차이를 함께 보고한다.
- 출력 gate: JSON의 `predicted_glosses` 배열이 단어 단위 token 순서와 반복을 보존하고, 평가 정답과 token 단위로 비교된다.
- 지연 초기 목표: 합의한 최대 문장 길이와 장치에서 문장 종료 후 p95 1초 이내. 종료 전 촬영 시간은 이 지연과 구분한다.

test 결과를 본 뒤 위 기준에 맞도록 모델을 반복 조정하지 않는다. 실패 시 원인과 다음 데이터 버전을 기록하고 새 holdout을 설계한다.

## 10. 파일별 개발 작업과 산출물

다음 경로 중 신규 파일명은 구현 계획이며 현재 파일의 존재를 뜻하지 않는다.

| 경로 | 작업 |
|---|---|
| `ai/config/emergency49-semantic-v1-labels.txt` | 확보한 baseline의 정정 49개 목록과 순서 유지 |
| `ai/config/emergency50-semantic-v2-labels.txt` 신규 | 올바른 다리 자료 확보 후 50개 복구 |
| `ai/src/cv_pipeline/build_manifest.py` | 50개 고정 검사 일반화, semantic exclusion·audit 반영 |
| `ai/src/cv_pipeline/split_manifest.py` | 기존 공식 split 재사용, source partition 검증 유지 |
| `ai/src/cv_pipeline/build_sentence_manifest.py` 신규 | SEN/촬영 주석 join, 정답 gloss sequence·group·version 기록 |
| `ai/src/cv_pipeline/build_sentence_features.py` 신규 | 가변 T 전체 문장 feature, fps/결측/overlay QA |
| `ai/src/cv_pipeline/extract_mediapipe.py` | 공통 pixel-equivalent adapter로 통합 |
| `ai/src/cv_pipeline/model.py` | BiLSTM padding 길이 처리, 기존 isolated checkpoint 호환 검증 |
| `ai/src/cv_pipeline/sequence.py` | loader·CTC 길이·schema/hash·encoder 전이 검증 |
| `ai/src/cv_pipeline/train_sequence.py` | provenance, resume, finite loss, 학습 통계·선택 기준 강화 |
| `ai/src/cv_pipeline/evaluate_sequence.py` | 고정 protocol 검증, gloss WER/S/D/I·subgroup·지연 결과 기록 |
| `ai/src/cv_pipeline/benchmark_sequence.py` | content hash·중복 seed·예산 일치 검사 |
| `ai/src/cv_pipeline/export_sequence.py` 신규 | 가변 T CTC 모델 export 및 재현성 검사 |
| `ai/src/cv_pipeline/sentence_session.py` 신규 | 시작/종료→전체 CTC→gloss sequence, 결과 불확실 상태 전달 |
| `ai/tests/test_sequence.py` 및 추가 테스트 | BiLSTM 배치 길이, 반복 gloss, 누출·전이·평가 protocol |

새 데이터·결과는 현재 쓰기 가능한 `ai/artifacts/` 아래 별도 버전으로 만든다. 외부 `sms-data`의 기존 결과를 덮어쓰지 않는다.

```text
ai/artifacts/sentence-v1/
├─ audit/                   # semantic, annotation, OOV, signer/provenance QA
├─ isolated49/              # 정정 manifest/split/shard 및 새 encoder
├─ data/
│  ├─ sentences.jsonl
│  ├─ metadata.json
│  ├─ split.json
│  └─ features/*.npz
├─ runs/
│  ├─ scratch/bilstm/seed-{42,123,2026}/
│  └─ transfer/bilstm/seed-{42,123,2026}/
├─ predictions/             # sample_id별 predicted_glosses JSONL
└─ reports/                 # validation 집계, 동결 protocol, 최종 test
```

각 학습 run은 config/environment/history/best.pt/last.pt, vocabulary 및 manifest·split·feature hash, source checkpoint hash·signer 이력, decoder 설정을 남긴다. 재현용 요약 문서는 Git에 보관하고 대용량 feature·checkpoint는 기존 ignore 정책을 따른다.

## 11. 기존 CLI를 사용하는 실행 예시

아래는 **정정 encoder와 실제 문장 데이터가 준비되고 6절의 P0 보완이 끝난 뒤** 실행할 예시다. 이번 문서 작성 과정에서 이 학습 명령을 실행한 것은 아니다. 경로의 label list·feature·checkpoint는 앞으로 생성할 산출물이다.

### 11.1 scratch 학습

```bash
cd /home/modeep/aaa/sms_server
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.train_sequence \
  --manifest ai/artifacts/sentence-v1/data/sentences.jsonl \
  --vocabulary ai/config/emergency49-semantic-v1-labels.txt \
  --output ai/artifacts/sentence-v1/runs/scratch/bilstm/seed-42 \
  --model bilstm --hidden-size 256 --num-layers 2 --dropout 0.3 \
  --epochs 60 --batch-size 16 --lr 0.0003 \
  --early-stopping 10 --seed 42 --device cuda
```

### 11.2 정정 isolated encoder 전이 학습

```bash
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.train_sequence \
  --manifest ai/artifacts/sentence-v1/data/sentences.jsonl \
  --vocabulary ai/config/emergency49-semantic-v1-labels.txt \
  --output ai/artifacts/sentence-v1/runs/transfer/bilstm/seed-42 \
  --model bilstm --hidden-size 256 --num-layers 2 --dropout 0.3 \
  --init-isolated-checkpoint ai/artifacts/word49-semantic-official-v1/runs/bilstm-t45-seed42/best.pt \
  --freeze-encoder-epochs 5 \
  --epochs 60 --batch-size 16 --lr 0.0001 \
  --early-stopping 10 --seed 42 --device cuda
```

같은 구성으로 seed 123/2026도 실행한다. 위 명령은 기존 CLI에 있는 옵션만 사용한다. 49/50 간 어휘 변경 전이, beam search, resume는 해당 기능을 구현한 후 별도 설정으로 실행한다.

### 11.3 validation과 최종 test

```bash
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.evaluate_sequence \
  --manifest ai/artifacts/sentence-v1/data/sentences.jsonl \
  --checkpoint ai/artifacts/sentence-v1/runs/transfer/bilstm/seed-42/best.pt \
  --split val \
  --output ai/artifacts/sentence-v1/reports/transfer-seed-42-val
```

test는 validation 선택을 끝내고 protocol을 동결한 뒤 선택된 checkpoint·seed 정책에 대해서만 실행한다. 위 명령의 split과 output을 최종 평가 경로로 바꾼다. 모델은 문장 feature만으로 `predicted_glosses`를 출력하며 정답 gloss는 평가기가 WER/S/D/I와 sequence exact match를 계산할 때만 사용한다.

현재 `benchmark_sequence`는 scratch와 transfer를 섞으면 거부하므로 각각의 3-seed run을 따로 집계하고 두 집계 결과를 비교한다. 50개로 복구한 실험도 별도 집계한다.

## 12. 수행 순서와 완료 정의

| 순서 | 작업 | 다음 단계로 넘어갈 조건 |
|---|---|---|
| P0 | 의미 정정 및 어휘·split·source 이력 확정 | 4개 오라벨 제외, 49/50 범위 명시, pretrain 누출 없음 |
| P1 | 확보한 정정 isolated encoder 활용 + 실제 응급 문장 수집 | encoder provenance와 실제 다중 gloss 문장 확보 |
| P2 | 문장 manifest/feature builder 및 BiLSTM·CTC 정확성 보완 | 전체 데이터 QA, padding·반복·길이 테스트 통과 |
| P3 | 실제 문장 overfit → scratch/transfer 3-seed 학습 | loss·WER·checkpoint·provenance가 재현됨 |
| P4 | CTC decoding·출력 계약·MediaPipe 적응 검증 | 순서·반복 보존 gloss 배열, WER/S/D/I·source별 결과 |
| P5 | 고정 holdout 평가·오류 분석·종료 후 추론 통합 | gloss sequence·지연 결과 및 한계 보고 |

데이터 수집과 P0/P2 구현은 병행할 수 있다. 정식 학습 일정은 실제 문장 데이터와 GPU 확보 후 작은 run의 측정값으로 잡는다.

완료 체크리스트:

- [ ] 의미 정정된 49개 또는 복구된 50개 vocabulary와 사유가 고정됐다.
- [ ] 문장 test signer가 pretrain/fine-tune/모델 선택 이력과 겹치지 않는다.
- [ ] 실제 연속 문장의 feature와 정답 gloss sequence가 대응한다.
- [ ] 가변 길이 BiLSTM padding, CTC 인접 반복·불가능 정렬 검사가 통과했다.
- [ ] 실제 문장 학습의 history와 `task=continuous_sign_recognition_ctc` checkpoint가 존재한다.
- [ ] 3-seed validation WER·S/D/I·exact match와 실패 사례를 보고했다.
- [ ] 최종 추론 결과가 문장 하나당 `predicted_glosses` 배열로 반환된다.
- [ ] token 순서·인접 반복·blank 제거 및 정답/예측 gloss 비교를 검증했다.
- [ ] 최종 protocol 동결 후 holdout 결과·지연·의미 검수를 기록했다.

## 13. 이번 상태 확인에서 수행한 검증

- 기존 Markdown 16개에서 초기 설계·실험·인수인계·의미 정정의 관계를 확인했다.
- 로컬 `ai/` 및 외부 `runs/`의 best checkpoint 6개를 직접 로드해 task·head·label 수를 확인했다. 모두 고립 단어 모델이었다.
- official-test-v2 CSV의 실제 분포와 4개 WORD ID 제외 후 4,335/630/630·49 labels를 재계산했다.
- REAL/SEN 주석 180,000개를 목록화하고 F 36,000개를 읽어 전체 token의 vocabulary coverage를 검사했다.
- 현재 PyTorch CPU/CUDA 상태를 확인했다.
- 기존 AI 테스트를 실행했다: `25 passed in 1.86s`.

재현한 테스트 명령:

```bash
PYTHONPATH=ai/src .venv/bin/python -m pytest ai/tests -q -p no:cacheprovider
```

위 테스트 결과는 기존 코드의 검증 기록이며, 이 계획에 나열한 미구현 기능이나 실제 문장의 gloss sequence 인식 품질을 검증한 결과는 아니다.

주요 근거:

- [고립 단어 학습 보고서](</home/modeep/aaa/sms_server/BiLSTM test.md>)
- [문장 CTC 코드·비교 구현 기록](</home/modeep/aaa/sms_server/BiLSTM test2.md>)
- [공식 test 누출 분석 인수인계](</home/modeep/aaa/sms_server/LSTM progess1.md>)
- [원천 데이터 의미 검수](/home/modeep/aaa/sms_server/data_analysis.md)
- [현재 CTC 학습 실행기](/home/modeep/aaa/sms_server/ai/src/cv_pipeline/train_sequence.py)
- [현재 문장 데이터·전이·decoder 구현](/home/modeep/aaa/sms_server/ai/src/cv_pipeline/sequence.py)
