# SMS 문장 수어 → 한국어 gloss sequence TCN 설계서

- 작성·현황 확인일: **2026-10-21, Asia/Seoul**
- 저장소: `/home/modeep/aaa/sms_server`
- 기준 라벨: [new friendly labels.txt](</home/modeep/aaa/sms-data/manifests/new friendly labels.txt>) — **50 gloss**
- 목표 모델: **문장 전체의 가변 길이 landmark feature를 입력받는 Residual Dilated TCN-CTC**
- 이번 산출물: 설계서. 아래의 신규 기능·명령은 개발 계획이며, 이번 작업에서 모델 코드를 수정하거나 학습·성능 평가를 실행하지 않았다.

## 1. 결정 요약

이번 모델은 문장 전체를 입력받아 수어 순서대로 한국어 표기의 gloss 배열을 출력한다. 문장 2,000개 중 하나를 고르는 분류기가 아니며, 고립 단어 분류 결과를 단순 연결하는 방식도 아니다.

```text
문장 전체 수어 영상 / OpenPose keypoint
  → canonical74 xy + landmark mask
  → common2d float32 [T,465], 문장 길이 유지
  → 프레임별 입력 정규화·projection
  → padding을 처리하는 residual dilated temporal convolution
  → 프레임별 51차원 logits: blank 1개 + gloss 50개
  → CTC loss / CTC decoding
  → predicted_glosses: ["여기", "명동", "지하철"]
```

우선 모델은 문장 종료 후 결과를 확정하는 **non-causal TCN-CTC**다. 이후 causal TCN을 별도 실험으로 비교한다. TCN이라는 이름만으로 streaming·미래 정보 미사용·속도 우위를 주장하지 않는다.

사용자의 모델 선정 취지를 다음 가설로 구체화한다.

| 비교 | 검증 질문 | 해석의 한계 |
|---|---|---|
| LSTM 계열 vs TCN | recurrence와 temporal convolution 중 문장 gloss 인식에 유리한 접근은 무엇인가? | 방향성·미래 문맥·모델 크기도 함께 명시한다 |
| TCN vs ST-GCN | 동일한 landmark 정보에 명시적인 관절 graph 연산을 추가한 구조가 도움이 되는가? | 구조 전체가 달라 graph만의 단일 인과 효과로 해석하지 않는다 |
| LSTM 계열 vs ST-GCN | 일반 sequence encoder와 skeleton 구조를 반영한 encoder 사이에 어떤 차이가 있는가? | 동일한 데이터·CTC·decoder·평가 규칙을 사용한다 |

**TCN은 실험 후보이며 최종 모델을 미리 확정하지 않는다.** 문장 인식의 주 지표는 gloss WER이고 Macro F1·per-gloss recall·지연·크기·오류 패턴을 함께 평가한다.

## 2. 프로젝트 문맥과 현재 상태

### 2.1 문서의 시점을 구분한다

| 확인한 문서 | 이번 설계에 반영한 내용 |
|---|---|
| [prompt.md](/home/modeep/aaa/sms_server/prompt.md), [explain.md](/home/modeep/aaa/sms_server/explain.md), [CV_TRAINING_PLAN.md](/home/modeep/aaa/sms_server/ai/CV_TRAINING_PLAN.md) | SMS의 서비스 목표와 초기 파이프라인. 과거 `[15,529]` 설명은 현재 입력 계약으로 사용하지 않는다 |
| [how to train.md](</home/modeep/aaa/sms_server/how to train.md>), [how to combinate.md](</home/modeep/aaa/sms_server/how to combinate.md>), [how many.md](</home/modeep/aaa/sms_server/how many.md>), [biLSTM.md](/home/modeep/aaa/sms_server/biLSTM.md) | 필요한 원천만 선별하고, OpenPose/MediaPipe 차이·unknown·일반화 성능을 구분한다 |
| [how to trian2.md](</home/modeep/aaa/sms_server/how to trian2.md>), [how to train3.md](</home/modeep/aaa/sms_server/how to train3.md>) | canonical74·common2d·signer 분할·재현 가능한 benchmark |
| [BiLSTM test.md](</home/modeep/aaa/sms_server/BiLSTM test.md>), [LSTM progess1.md](</home/modeep/aaa/sms_server/LSTM progess1.md>), [BiLSTM test2.md](</home/modeep/aaa/sms_server/BiLSTM test2.md>) | 고립 단어 학습 이력, 구형 split의 REAL17/18 학습 누출, 모델 smoke 결과와 실제 문장 성능의 구분 |
| [data_analysis.md](/home/modeep/aaa/sms_server/data_analysis.md), [new label BiLSTM word.md](</home/modeep/aaa/sms_server/new label BiLSTM word.md>) | 동음이의어 정정, 49-label 단어 baseline 완료. 단어 F1을 문장 성능으로 사용하지 않는다 |
| [how to benchmark and make a sequence.md](</home/modeep/aaa/sms_server/how to benchmark and make a sequence.md>), [BiLSTM_sentence.md](/home/modeep/aaa/sms_server/BiLSTM_sentence.md) | isolated·연속 gloss·한국어 생성의 구분, 자연 문장과 CTC 필요성 |
| [BiLSTM_new-word_sentence.md](/home/modeep/aaa/sms_server/BiLSTM_new-word_sentence.md), [BiLSTM!!!.md](/home/modeep/aaa/sms_server/BiLSTM!!!.md) | 318개 문장 어휘 설계와 실제 구현 인계. 이번 요청은 사용자가 지정한 **별도의 50개 목록**으로 진행한다 |
| [SENTENCE_KEYPOINT_EXTRACTION.md](/home/modeep/aaa/sms_server/SENTENCE_KEYPOINT_EXTRACTION.md), [SENTENCE_KEYPOINT_ALL_ANGLES.md](/home/modeep/aaa/sms_server/SENTENCE_KEYPOINT_ALL_ANGLES.md), [SENTENCE_KEYPOINT_ARCHIVES.md](/home/modeep/aaa/sms_server/SENTENCE_KEYPOINT_ARCHIVES.md) | 기존 다운로드는 97개 합집합 기준. raw와 검증된 압축본을 함께 사용할 수 있다 |

과거 문서의 “미구현”이나 “데이터 없음”을 현재 상태로 그대로 옮기지 않고 실제 코드·파일을 우선했다.

### 2.2 코드에서 확인한 구현과 필요한 변경

Python 경로의 기준 디렉터리는 `/home/modeep/aaa/sms_server/ai/src/cv_pipeline/`이다.

| 구성 | 현재 상태 | TCN 문장 경로의 작업 |
|---|---|---|
| `model.py / GlossTCN` | 고립 단어용 TCN 구현. temporal Conv1d 2회/block, BatchNorm, masked attention pooling | 기존 단어 경로를 보존하고 별도 문장 encoder를 만든다 |
| `sequence.py / CTCSignRecognizer` | TCN backbone을 기술적으로 생성할 수 있으나 문장 TCN의 길이·mask 보장이 없음 | 문장 encoder factory와 `encode_sequence` 계약 추가 |
| `train_sequence.py` | `--model bilstm`만 허용. 생성·checkpoint 이름도 BiLSTM으로 고정 | TCN 설정·생성·재개·checkpoint 기록 지원 |
| `sentence_runtime.py` | 문장 checkpoint loader가 양방향 BiLSTM만 허용 | 구조·모델 버전별 loader dispatch |
| `evaluate_sequence.py` | WER/S/D/I·OOV 평가 구현, 결과의 모델 이름이 BiLSTM으로 고정 | 모델 이름·정렬 기반 F1·혼동표·batch=1 지연 보강 |
| `freeze_sequence_protocol.py` | validation report의 모델을 BiLSTM으로 검사 | TCN checkpoint 및 모델 계약 검증 |
| `benchmark_sequence.py` | 모든 run의 `model_args`까지 같아야 집계 가능 | 모델 간 공통 계약과 모델 내부 설정을 분리 |
| `export_sequence.py` | packed BiLSTM TorchScript 전용 | TCN 전용 export wrapper와 동등성 검증 |
| 문장 manifest/feature builder | 전체 T·465차원·raw/압축본 입력·hash receipt 구현 | 50개 snapshot·가용성·공통 평가 모집단 QA |

**`--model tcn` 옵션 하나를 추가하는 것만으로 개발이 끝나지 않는다.** 학습부터 추론·평가·protocol·export까지 같은 구조와 ID map을 복원해야 한다.

### 2.3 로컬 원천 확보 상태

2026-10-21 확인 범위:

- REAL01: `raw/sentence/keypoints-selected/REAL01/` raw 디렉터리가 있다.
- REAL02~16: signer별 `tar.zst` 15개와 `verified.json` 15개가 있다. 영수증의 검증 완료 상태·압축본 크기·추출 보고서 SHA-256 대응을 확인했다.
- REAL01~16의 all-angle 추출 보고서 16개에 `extraction_complete=true`가 있다.
- REAL17/18: 현재 확인한 위치에는 raw 디렉터리·검증 압축본·완료된 all-angle 추출 보고서가 없다. **최종 test 원천 준비 완료로 판단하지 않는다.**
- 이번 조사에서 압축본 약 47GiB 전체를 다시 해시하거나 해제하지 않았다. 위 원천 수치는 파일·영수증·추출 보고서 확인이며 fresh byte-level 검증 결과가 아니다.
- 확인한 산출물 경로에 실제 문장 JSONL·문장 학습 checkpoint는 발견하지 못했다. 현재 존재하는 TCN smoke run은 문장 benchmark 결과가 아니다.

## 3. 50개 라벨 계약과 실제 학습 가능성

### 3.1 어휘를 바꾸지 않는다

이번 목록은 이전의 응급 50개, 의미 정정 49개, 다운로드 합집합 97개, 기존 문장 계획의 318개와 구분한다.

```text
vocabulary_version: sentence-new-friendly50-v1
원본: /home/modeep/aaa/sms-data/manifests/new friendly labels.txt
원본 bytes SHA-256:
2367635be06d1848d69f6ae4390a17992638a86bfeff38c4544728e5c98dde98

CTC blank: 0
gloss IDs: 파일 순서대로 1..50
CTC head: 51 classes
향후 저장소 snapshot: ai/config/sentence-new-friendly50-v1-labels.txt
```

snapshot은 이후 구현 단계에 원본 bytes를 복사하고 hash를 검사한다. 이번에는 외부 라벨 파일을 수정하거나 snapshot 파일을 생성하지 않았다. 한국어 Unicode NFC·앞뒤 공백 제거만 허용하고 정규화 후 중복·빈 값·예약 토큰 충돌을 거부한다. 파일 bytes hash와 정규화된 `gloss_to_id` hash를 모두 저장한다.

`차내리다`, `단말기터치`, `나사렛`, `명동` 등은 각각 하나의 label이다. 임의의 한국어 어절로 분해하거나 동의어로 치환하지 않는다. blank·padding·unknown·BOS/EOS를 라벨 파일에 추가하지 않는다.

### 3.2 이번에 재계산한 train 주석 통계

대상은 **REAL01~16에서 REAL06/08을 제외한 14명**이다. 이번 분포·라벨 support 계산에는 validation/test signer의 gloss 내용을 사용하지 않았다. 정면 F와 5각도 전체를 각각 검사했다.

| 항목 | train 정면 F | train D/F/L/R/U 전체 |
|---|---:|---:|
| 읽은 형태소 주석 | 28,000 | 140,000 |
| 기본 구조·시간 QA 통과 | 27,983 | 139,915 |
| 유효 주석의 정답 token | 89,146 | 445,730 |
| 이번 50개가 포함하는 token | 63,554 | 317,770 |
| 유효한 다중 gloss 문장 | 25,888 | 129,440 |
| 모든 gloss가 50개 안에 있는 문장 | 8,386 | 41,930 |
| 그중 다중 gloss 문장 | **7,755** | **38,775** |
| 추출 완료 보고서에도 있는 완전 포함 문장 | 8,262 | 41,190 |
| 그중 다중 gloss 문장 | **7,637** | **38,068** |

정면 F 기준 token coverage **71.2920%**, 완전한 문장 coverage **29.9682%**, 다중 gloss 문장 coverage **29.9560%**다. 완전 포함 F 문장 중 추출 보고서와 대응되는 비율은 **98.5213%**다.

5각도 표본을 독립 발화 5배로 세지 않는다. 정면 수는 정면 표본 수이고, 모든 angle을 합친 독립 `SEN+signer` 그룹 수와 같다고 가정하지 않는다. 프레임 불연속·추출 제외 때문에 실제 보유 수가 단순 5배보다 작다.

위 결과는 **문장 학습에 쓸 후보가 있다는 근거**다. 41,190개가 feature 변환·검출 QA·overlay·CTC 길이 검사를 모두 통과했다는 뜻은 아니다. 기존 문서의 “응급 50개로 다중 gloss 0개”는 다른 vocabulary의 결과이므로 이번 목록에 적용하지 않는다.

### 3.3 라벨 ID와 희소성 확인

아래 support는 **train F의 완전 포함 문장 중 추출 보고서에 대응되는 표본**에서 센 token 수다. SEN 수는 해당 라벨이 관측된 서로 다른 SEN ID 수이며 의미적으로 독립적인 template 수를 보장하지 않는다. 마지막 열은 관측된 train signer 수다.

| CTC ID | gloss | F token support | SEN ID 수 | signer 수 |
|---:|---|---:|---:|---:|
| 1 | 곳 | 2,545 | 184 | 14 |
| 2 | 내리다 | 2,074 | 178 | 14 |
| 3 | 다음 | 1,898 | 140 | 14 |
| 4 | 차내리다 | 2,031 | 154 | 14 |
| 5 | 도착 | 1,341 | 100 | 14 |
| 6 | 저기 | 1,456 | 110 | 14 |
| 7 | 가다 | 548 | 41 | 14 |
| 8 | 맞다 | 1,721 | 126 | 14 |
| 9 | 지하철 | 391 | 28 | 14 |
| 10 | 방법 | 13 | 1 | 13 |
| 11 | 실종 | 112 | 8 | 14 |
| 12 | 무엇 | 84 | 6 | 14 |
| 13 | 전 | 1,064 | 80 | 14 |
| 14 | 안되다 | 806 | 58 | 14 |
| 15 | 버스 | 1,083 | 78 | 14 |
| 16 | 여기 | 568 | 42 | 14 |
| 17 | 길 | 126 | 9 | 14 |
| 18 | 목적 | 69 | 5 | 14 |
| 19 | 카드 | 509 | 42 | 14 |
| 20 | 잃어버리다 | 111 | 8 | 14 |
| 21 | 보다 | 419 | 31 | 14 |
| 22 | 찾다 | 41 | 3 | 14 |
| 23 | 사용 | 504 | 36 | 14 |
| 24 | 없다 | 112 | 8 | 14 |
| 25 | 에어컨 | 361 | 26 | 14 |
| 26 | 고장 | 392 | 28 | 14 |
| 27 | 오케이 | 205 | 15 | 14 |
| 28 | 나사렛 | 534 | 40 | 14 |
| 29 | 샛길 | 473 | 35 | 14 |
| 30 | 신호등 | 402 | 33 | 14 |
| 31 | 우회전 | 379 | 30 | 14 |
| 32 | 명동 | 367 | 35 | 14 |
| 33 | 택시 | 266 | 19 | 14 |
| 34 | 불량 | 252 | 18 | 14 |
| 35 | 불가능 | 186 | 17 | 14 |
| 36 | 좌회전 | 356 | 28 | 14 |
| 37 | 기차 | 275 | 20 | 14 |
| 38 | 병원 | 276 | 20 | 14 |
| 39 | 건너다 | 301 | 23 | 14 |
| 40 | 잘 | 252 | 18 | 14 |
| 41 | 학교 | 164 | 16 | 14 |
| 42 | 단말기터치 | 249 | 18 | 14 |
| 43 | 공항 | 388 | 28 | 14 |
| 44 | 은행 | 355 | 26 | 14 |
| 45 | 확인 | 341 | 25 | 14 |
| 46 | 돈 | 194 | 14 | 14 |
| 47 | 바꾸다 | 31 | 5 | 14 |
| 48 | 자판기 | 238 | 17 | 14 |
| 49 | 사거리 | 345 | 26 | 14 |
| 50 | 물건 | 55 | 4 | 14 |

`방법`은 13명에게서 관측돼도 SEN ID는 1개뿐이다. signer 다양성이 새로운 문맥·조합 다양성을 보장하지 않는다. 희소 gloss의 성능에는 support와 실패 사례를 함께 제시한다. 학습 가능한 multi-gloss 문장 안의 token support도 정식 preflight에서 별도로 검사한다.

### 3.4 주석 QA와 의미 검수

1. `data`를 `start` 기준으로 정렬한다. 구간마다 하나의 비어 있지 않은 gloss를 허용한다.
2. `0 <= start < end <= duration + 0.001`, finite duration·timestamp를 검사한다.
3. 파일명 마지막 angle token을 사용한다. 중복 angle token이 있는 원천 이름도 canonical sample ID로 정규화한다.
4. 동일 `SEN+signer`의 여러 angle 정답 배열이 같은지 검사한다.
5. annotation·sample ID·영상/keypoint의 대응을 확인하고, 동작과 gloss 의미를 overlay/영상으로 검수한다.
6. 기존 WORD 동음이의어 제외 규칙을 SEN에 기계적으로 적용하지 않는다. 이번 50개에는 `눈/팔/찔리다/다리`가 없지만 나머지 표기의 의미 검수가 끝났다고 가정하지 않는다.

실제 train 주석과 추출 보고서에서 확인한 정답 예:

| sample | 정답 glosses |
|---|---|
| `NIA_SL_SEN0075_REAL01_F` | `["여기", "명동", "지하철"]` |
| `NIA_SL_SEN0089_REAL01_F` | `["도착", "곳", "명동", "지하철"]` |
| `NIA_SL_SEN0149_REAL01_F` | `["물건", "없다"]` |

이는 모델의 실제 예측이나 영상 의미 검수 완료 사례가 아니다.

## 4. 문장 입력과 gloss 출력 계약

### 4.1 태스크 정의

- 입력: 단어 경계가 주어지지 않은 한 문장 전체 수어 영상 또는 대응 landmark sequence.
- 학습 정답: 동일 문장의 수어 순서에 따른 `glosses: list[str]`.
- 최종 출력: `predicted_glosses: list[str]`. 배열의 순서·반복이 의미를 가진다.
- 이번의 “문장 수어 번역”은 영상→gloss sequence 연속수어 인식을 뜻한다. 한국어 어순 변경·조사·어미 생성은 별도 모델의 과제다.
- 한국어 문장 reference와 gloss→한국어 학습 쌍은 이번 학습의 필수 입력이 아니다.

정답 없는 추론의 반환 형식 예시:

```json
{
  "sample_id": "user-session-0001",
  "predicted_glosses": ["여기", "명동", "지하철"],
  "status": "ok",
  "model_name": "tcn",
  "model_contract_version": "sentence-tcn-ctc-v1",
  "vocabulary_version": "sentence-new-friendly50-v1"
}
```

`status=ok`는 기술적으로 추론에 성공했다는 뜻이며 의미 정확성 보장이 아니다. 빈 결과는 `predicted_glosses=[]`, `status=empty`로 반환하고, 입력 검출 QA 실패는 `invalid_input`으로 구분한다. CTC blank를 unknown 또는 범위 밖 표현의 검출기로 해석하지 않는다. 검증된 OOD 검출기 없이 `unknown` 판정 성능을 주장하지 않는다.

### 4.2 CTC 반복 규칙

```text
프레임 경로: 여기, 여기, blank, 명동, 명동, blank, 지하철
최종 배열:   ["여기", "명동", "지하철"]

프레임 경로: 가다, 가다, blank, 가다
최종 배열:   ["가다", "가다"]
```

먼저 연속된 동일 경로 ID를 축약하고 blank를 제거한다. 최종 gloss 배열 전체에 무조건 중복 제거를 적용하지 않는다. batch padding 구간은 loss와 decode 양쪽에서 제외한다. 추론 함수는 feature와 실제 길이만 받으며 정답 배열을 받지 않는다.

## 5. 데이터·전처리·분할 설계

### 5.1 동일한 landmark 정보와 시간축

```text
canonical xy:   float32 [T,74,2]
landmark_mask:  [T,74], 관절 검출 상태
features:      float32 [T,465]
time_mask:     bool [T], 문장 실제 시간 위치
timestamp_sec: [T]

465 = xy 148 + backward frame difference 148
      + landmark mask 74 + hand-local xy 84 + geometry 11
```

- 손 21+21, 눈썹·입술 20, 상체 12의 기존 canonical74 의미 순서를 유지한다.
- OpenPose confidence를 z 좌표로 넣지 않는다. MediaPipe normalized xy는 영상 폭·높이로 pixel-equivalent 변환 후 같은 정규화를 적용한다.
- 단어별 annotation crop을 이어 붙이지 않는다. 문장 안 coarticulation·전이·대기 동작을 보존한다.
- `sentence_features()`처럼 `target_frames=len(xy)`로 전체 길이를 유지한다. T45/고정 window 단어 shard를 문장 입력으로 재사용하지 않는다.
- 전체 관절 검출 실패 frame도 시간축에서 삭제하지 않는다. 시간 mask는 실제 문장 구간에 True, batch 뒤쪽 padding에만 False다.
- 기존 velocity는 초당 속도가 아닌 인접 frame 차이다. fps 정책을 바꾸면 전처리 버전과 모든 모델의 입력을 함께 바꾼다.
- 현재 keypoint builder는 `T / annotation duration`으로 유효 fps를 추정한다. 이는 실제 capture timestamp 검증을 대체하지 않는다. 영상 대조로 시간축 이상을 확인한다.

초기 QA는 기존 builder의 최대 18,000 frame·관측 frame 비율 0.5 이상·전체 검출 실패 연속 30 frame 이하·유효 fps 8~65를 출발점으로 사용한다. 값 변경은 train/val에서 결정하고 제외 표본·이유를 기록한다. 수동 overlay는 길이·반복·양손·검출 누락을 골고루 포함한 10개 이상에서 실시한다.

### 5.2 split

| split | signer | 용도 |
|---|---|---|
| train | REAL01~05, REAL07, REAL09~16, 14명 | 가중치·학습 support |
| val | REAL06, REAL08 | checkpoint·decoder·hyperparameter 선택 |
| test | REAL17, REAL18 | protocol 동결 후 최종 평가 |

원본 AI Hub Training/Validation과 프로젝트의 val/test 이름을 구분한다. 원본 Validation의 REAL17/18이 이번 test다. 같은 signer·`SEN+signer`·angle·원본에서 파생된 표본은 split을 넘지 않는다. 이미 REAL17/18을 학습한 구형 50-label checkpoint는 사용하지 않는다.

기본 평가의 의미는 **unseen signer**다. 새로운 gloss 조합 일반화까지 주장하려면 별도의 composition holdout을 먼저 고정한다. 동일 정답 배열·거의 같은 template는 SEN ID가 달라도 묶고, holdout 조합은 모든 train signer에서 제거한다. 모든 구성 token이 남은 train에 존재하는지 검사한다. `방법`처럼 한 SEN에 의존하는 라벨은 composition 분리 후 support 0이 될 수 있으므로 실제 가능성을 먼저 감사한다. 구성 불가능한 조건을 조용히 완화하지 않는다.

### 5.3 OOV·원천 누락·coverage의 분모

학습은 정답 전체가 이번 50개 안에 있는 문장만 사용한다. OOV token 하나만 삭제하거나 blank로 바꾸지 않는다. 단일 gloss 문장도 보조 학습으로 유지하되 multi-gloss 결과를 따로 보고한다.

평가 모집단은 아래처럼 기록한다.

| 집합 | 정의 | 보고 내용 |
|---|---|---|
| annotation universe | 유효한 원본 주석 전체 | 50개 token·완전 문장 coverage |
| source-available subset | 실제 raw/검증 압축본과 대응되는 주석 | 원천 미보유·추출 제외·QA 실패 수 |
| closed set | 위 집합 중 정답 전체가 50개 안에 있는 문장 | 주 benchmark의 WER·F1·recall |
| available-domain full set | 보유 원천의 OOV 문장까지 포함 | 원문 OOV reference를 보존한 WER·OOV율 |

기존 다운로드가 97개 합집합으로 이미 필터링돼 있어, 보유 원천만으로 **AI Hub 전체 도메인 full-domain WER**를 측정할 수 없다. 전체 주석의 coverage는 계산할 수 있어도 영상/keypoint가 없는 문장의 인식 오류는 측정할 수 없다. 누락 원천을 오답 0으로 처리하지 않으며, 전체 도메인 성능을 주장하려면 별도의 대표 평가 원천을 확보한다.

정식 manifest는 가용 원천·QA 제외·split 정책을 확정한 뒤 한 번 생성한다. `--available-only`로 원천 보유 subset을 의도적으로 고를 수 있으나 모집단 축소와 누락 목록을 함께 저장한다. REAL17/18 원천이 없는 상태에서 이 옵션으로 만든 manifest는 test가 빠지므로 **pilot 전용**이다. 이후 test 행을 추가하면 현재 코드의 manifest hash 계약상 새 dataset version·새 provenance가 필요하다. 기존 checkpoint의 hash를 임의로 고쳐 정식 결과로 재사용하지 않는다.

현재 full manifest에 source가 없는 in-vocabulary 행을 그대로 두면 feature builder/preflight가 실패한다. 정식 데이터 동결 전에 추출 제외 740개 train angle 표본 등의 누락 이유를 audit하고, 추가 확보 또는 사전 정의한 QA 제외 중 하나로 처리한다. 단순히 학습 오류를 숨기는 예외 처리는 넣지 않는다.

### 5.4 압축본·manifest 이력

- 전체 raw를 다시 풀지 않고 기존 `build_sentence_features.py`의 signer별 압축 stream 경로를 우선 활용한다. NPZ를 한 번 만들고 모델별 학습에서 공유한다.
- archive hash·검증 영수증·원본 추출 보고서 hash를 확인한다. `.partial`은 완료 산출물로 취급하지 않는다.
- REAL17/18은 합쳐진 추출 보고서 이름을 쓰는 다운로드 흐름이 있다. 현재 manifest builder의 signer별 보고서명 가정과 맞는지 확인하고, 결합 보고서의 sample ID를 signer별로 인덱싱하도록 보완한다. 가짜 개별 보고서를 만들어 통과시키지 않는다.
- manifest·vocabulary·NPZ bytes·feature receipt·원천 annotation hash, 전처리 설정, seed·환경·decoder를 저장한다.
- 현재 데이터 receipt의 `pipeline_version=sentence-bilstm-ctc-v2`는 기존 데이터 계약 식별자로 유지할 수 있다. TCN 구조 버전은 별도 `model_contract_version`으로 저장한다. 이 문자열을 전역 치환해 기존 feature·BiLSTM checkpoint를 무효화하지 않는다. 데이터 계약 자체를 바꾸면 명시적으로 새 버전을 만든다.

## 6. TCN-CTC 아키텍처

### 6.1 기본 구조

```text
features [B,T,465], time_mask [B,T]
  → frame-wise LayerNorm(465)
  → Linear(465,256), padding 위치를 0으로 설정
  → 6 residual temporal blocks
      각 block: kernel 3 Conv1d 두 번, dilation d
      d = 1,2,4,8,16,32
      channel 256, stride 1, 시간 길이 유지
      frame-wise LayerNorm + GELU + dropout 0.3
      각 convolution 사이와 residual 출력에 time mask 적용
  → [B,T,256]
  → Linear(256,51)
  → [B,T,51] logits
```

attention pooling·global temporal pooling·단어 classifier는 이 경로에 없다. LayerNorm·Linear·Conv1d는 bias/affine을 사용한다. 이 명세의 학습 parameter 수는 계산상 **2,501,845개**이며, 구현 후 실제 trainable/deployed parameter count로 다시 확인한다. checkpoint 호환을 위해 남겨둔 미사용 단어 head를 배포 크기와 혼동하지 않는다.

Dilated convolution·residual 경로는 TCN의 기본 설계에서 출발하되, 본 모델은 CTC 문장 인식을 위해 non-causal padding·frame-wise LayerNorm·mask를 사용하는 프로젝트 변형이다. 원 논문의 모든 구조를 그대로 재현했다고 표기하지 않는다. TCN이 여러 sequence 과제에서 좋은 결과를 보였다는 문헌은 후보 선정 근거이며 SMS 성능의 증거는 아니다. [TCN 원 논문](https://arxiv.org/abs/1803.01271)

### 6.2 가변 길이 padding을 처리하는 block

기존 `GlossTCN.encode()`는 최초 입력에만 mask를 적용한다. projection bias·정규화·convolution으로 padding 위치가 다시 비영(非零)이 될 수 있고, 후속 convolution에서 문장 끝의 유효 출력으로 흘러올 수 있다. 기존 BatchNorm도 학습 시 batch와 시간축의 padding을 통계에 포함한다. 이 경로를 그대로 CTC encoder로 사용하지 않는다.

새 block의 연산 순서는 다음처럼 고정한다. `M`은 `[B,T,1]` mask이고 `LN`은 `[B,T,C]`의 마지막 C축만 정규화한다.

```text
h = Linear(LN_input(features)) * M
각 block에서:
  r = h
  z = LN1(h) * M
  z = Conv1d_1(z의 B,C,T 변환) → B,T,C
  z = Dropout(GELU(z)) * M
  z = LN2(z) * M
  z = Conv1d_2(z의 B,C,T 변환) → B,T,C
  z = Dropout(GELU(z)) * M
  h = (r + z) * M
logits = CTC_head(h)
```

mask는 정규화 affine 뒤에도 적용한다. padding 입력은 내부에서 0으로 만들고 각 stage에서 차단한다. 정규화는 BatchNorm·시간축을 포함한 InstanceNorm/GroupNorm으로 바꾸지 않는다. padding 길이에 따른 통계 변화를 피하기 위한 설계 선택이다. [BatchNorm1d의 통계 축](https://docs.pytorch.org/docs/2.9/generated/torch.nn.BatchNorm1d.html), [LayerNorm의 정규화 축](https://docs.pytorch.org/docs/2.9/generated/torch.nn.LayerNorm.html)

필수 인수 조건은 eval 모드에서 짧은 문장의 단독 추론과 긴 문장과 섞인 batch 추론의 **유효 frame logits가 일치**하는 것이다. padding 값·길이·batch 순서를 바꿔도 비교한다. 초기 허용 오차는 CPU float32 `atol=1e-5, rtol=1e-4`로 두고 장치별 오차를 기록한다.

### 6.3 receptive field와 문장 길이

stride=1, block당 동일 dilation의 convolution 2개일 때 이론적 receptive field는 다음과 같다. 아래 수치는 위 명세에서 직접 계산한 값이다.

```text
RF = 1 + 2 * (kernel_size - 1) * sum(dilations)

kernel=3, dilations=1,2,4,8,16,32
RF = 1 + 4 * 63 = 253 frames
```

| block 수 | dilation | RF | 30fps 환산 |
|---:|---|---:|---:|
| 4 | 1,2,4,8 | 61 | 약 2.03초 |
| 5 | 1,2,4,8,16 | 125 | 약 4.17초 |
| **6** | **1,2,4,8,16,32** | **253** | **약 8.43초** |
| 7 | 1,2,4,8,16,32,64 | 509 | 약 16.97초 |

실제 표본의 fps는 별도 확인한다. source 보고서에 대응되는 train F 완전 포함 문장의 annotation duration은 이번 검사에서 2.667~11.267초였다. 이는 feature의 실제 T 분포가 아니다. feature 제작 후 T의 p50/p90/p95/max와 RF보다 긴 표본 비율을 기록한다.

non-causal 6-block은 한 출력에서 좌우 최대 126 frame 문맥을 사용한다. RF=253이라고 어떤 길이의 문장 전체든 모든 출력에서 본다는 뜻은 아니다. 긴 문장 오류가 증가하면 깊이·dilation ablation으로 검증한다. CTC decode가 encoder의 부족한 문맥을 자동 해결한다고 가정하지 않는다.

### 6.4 offline과 causal 실험

| 설정 | convolution padding | 시간 정보 사용 | 사용 방식 |
|---|---|---|---|
| 기본 `noncausal` | 각 convolution 좌우 `d*(k-1)/2` | 앞뒤 frame | 문장 종료 후 전체 decode |
| 후속 `causal` | 왼쪽 `d*(k-1)`, 오른쪽 0 | 현재와 과거 frame | 처음에는 문장 종료 후 decode, 이후 state cache 검증 |

kernel은 양의 홀수로 제한한다. causal을 별도 설정으로 저장하고 기존 non-causal checkpoint의 padding 설정만 바꿔 사용하는 것은 허용하지 않는다.

streaming 확장은 layer별 dilation history cache·문장별 reset·CTC 경로의 이전 ID/blank 상태를 유지해야 한다. chunk를 따로 decode해 문자열만 이어 붙이면 chunk 경계 반복 오류가 생긴다. full-sequence causal logits와 chunk cache logits 동등성을 먼저 검증한다.

**전처리도 따로 검증한다.** 현재 짧은 gap 보간은 뒤 frame을 참고할 수 있어 convolution만 causal로 바꿔도 전체 파이프라인이 즉시 causal해지지 않는다. 인과적 결측 처리 또는 명시적 lookahead 지연을 새 시간 정책으로 정의해야 한다. 이 단계는 1차 offline benchmark의 완료 조건에 포함하지 않는다.

## 7. 학습 설계

### 7.1 CTC 손실과 정렬

정답 길이를 U, 인접한 동일 정답 token 쌍 수를 R, encoder 출력 길이를 T_out이라고 할 때 **`T_out >= U + R`**를 preflight에서 검사한다. 기본 TCN은 stride=1이라 T_out=T다. 이후 subsampling을 넣으면 실제 길이 함수를 loss·decode·export에 함께 적용한다.

`log_softmax(logits)`를 `[T,B,51]`로 변환하고 `CTCLoss(blank=0, zero_infinity=False, reduction="none")`를 사용한다. sample별 loss를 정답 길이로 나눈 뒤 batch 평균을 취해 기존 문장 trainer와 맞춘다. 정렬 불가능·NaN/Inf loss·비정상 gradient는 sample ID와 함께 실패시킨다. [PyTorch CTCLoss 입력·길이 계약](https://docs.pytorch.org/docs/2.9/generated/torch.nn.CTCLoss.html)

실제 동작 경계와 gloss 순서가 대응하는지 검수한다. CTC는 단조 정렬을 전제로 하므로 한국어 어순으로 재배열한 target을 학습 정답으로 사용하지 않는다.

### 7.2 최초 기준 설정

| 항목 | 기본값 |
|---|---|
| 초기화 | scratch, 단어 사전학습 없음 |
| TCN | width 256, 6 blocks, kernel 3, dilation 1~32, non-causal |
| dropout | 0.3 |
| optimizer | AdamW, lr 3e-4, weight decay 1e-4 |
| scheduler / AMP | 최초 기준선은 없음 / float32 |
| batch | 길이 bucketing, 초기 8, 장치에 맞춰 사전 확정 |
| budget | 최대 60 epoch, early stopping patience 10 |
| checkpoint 선택 | closed validation corpus gloss WER 최소, 동률이면 먼저 도달한 epoch |
| gradient clipping | norm 1.0, nonfinite 거부 |
| seeds | 42, 123, 2026; split은 재추첨하지 않음 |
| decoder | 공통 greedy 기준선. beam width 10은 validation 대조 실험 |
| augmentation | 첫 기준선은 없음 |

모든 모델의 비교에서 유효 batch·sampling·정밀도·최적화 budget을 맞춘다. 메모리 때문에 gradient accumulation이 필요하면 별도로 구현하고 optimizer step 수·effective batch를 기록한다. TCN만 batch를 줄이거나 탐색 횟수를 늘린 결과를 동일 예산 비교로 표시하지 않는다.

라벨 불균형은 `곳` 2,545 token 대 `방법` 13 token처럼 크다. 먼저 균등 문장 sampling 기준선을 측정한다. 희소 gloss가 있는 **문장 전체**의 sampling을 후속 ablation으로 비교하고 token 순서·target은 바꾸지 않는다. isolated용 class-weighted CrossEntropy·label smoothing을 CTC에 그대로 적용하지 않는다. 좌우 flip·정답 동작을 자르는 crop은 기본 금지다.

49-label BiLSTM encoder는 TCN과 구조가 달라 직접 전이하지 않는다. 후속 isolated TCN pretrain을 비교하려면 이번 어휘의 의미·source signer를 검수하고, scratch와 같은 예산의 별도 실험으로 표시한다.

### 7.3 실행 중 저장할 정보

`best.pt`, `last.pt`, `config.json`, `environment.json`, `history.json`, `data-audit.json`, `gloss-to-id.json`을 저장한다. checkpoint에는 task·model_name·model contract·전체 model_args·어휘/데이터 hash·optimizer·RNG·완료 epoch·best WER·stale epochs·decoder·전이 이력을 포함한다.

`--resume`은 같은 run의 `last.pt`에서 완료된 epoch 다음부터 재개한다. 중간 batch 복구 여부를 명시하고 output·data·seed·구조·budget 변경은 거부한다. 기존 `best.pt`를 보존한다. 작은 고정 데이터에서 중단 없는 학습과 epoch 단위 재개의 결과를 비교한다.

## 8. 개발 작업과 호환성

### 8.1 파일별 변경 계획

아래 경로는 신규 파일 제안을 포함하며 이번 요청에서 구현한 목록이 아니다.

| 파일 | 구현 내용 | 완료 기준 |
|---|---|---|
| `ai/config/sentence-new-friendly50-v1-labels.txt` | 원본 50개 bytes snapshot | 원본 hash·ID 순서 일치 |
| `ai/src/cv_pipeline/sentence_tcn.py` 신규 | `SentenceTCNEncoder`, masked residual block, noncausal/causal padding | 가변 B/T·padding 불변성·유한 gradient |
| `ai/src/cv_pipeline/sequence.py` | 문장 전용 encoder factory, TCN `encode_sequence` dispatch | 기존 BiLSTM·CTC 반복/OOV 경로 보존 |
| `ai/src/cv_pipeline/train_sequence.py` | `--model tcn`, block/kernel/dilation/causality 설정, 구조별 config·checkpoint | hard-coded BiLSTM 생성·이름 제거 |
| `ai/src/cv_pipeline/sentence_runtime.py` | 모델 계약별 strict loader·encoder 전이 검증 | legacy BiLSTM와 새 TCN 모두 올바른 구조 복원 |
| `ai/src/cv_pipeline/build_sentence_manifest.py` | 50개 데이터 audit·가용성, 결합 17/18 보고서 대응 | 누락·제외 이유·분모 추적 |
| `ai/src/cv_pipeline/build_sentence_features.py` | 공통 feature 제작 재사용 | 모델별로 다른 feature를 만들지 않음 |
| `ai/src/cv_pipeline/evaluate_sequence.py` | 구조별 결과 이름·alignment F1·confusion·실제 길이별 분석 | checkpoint 모델 이름이 모든 결과에 일치 |
| `ai/src/cv_pipeline/freeze_sequence_protocol.py` | TCN validation 증거 및 모델 계약 동결 | 잘못된 checkpoint/decoder·진단 run 거부 |
| `ai/src/cv_pipeline/benchmark_sequence.py` | 공통 계약과 구조 설정 분리, seed·예산·평가 집합 비교 | 모델 간 비교 가능, 불공정 비교 거부 |
| `ai/src/cv_pipeline/benchmark_sentence_latency.py` 신규 | warmup·동기화·batch=1·길이 구간별 측정 | forward/decode/전체 지연을 구분 |
| `ai/src/cv_pipeline/sentence_session.py` | TCN feature/MP4 추론·start/append/finish | 정답 없이 gloss 배열 출력 |
| `ai/src/cv_pipeline/export_sequence.py` | 구조별 wrapper dispatch·TCN TorchScript | 동적 B/T·lengths에서 logits·decode 일치 |
| `ai/tests/test_sentence_tcn.py` 신규 | TCN 인수·CTC·export·resume·checkpoint 검증 | 10절 기준 통과 |

문장 모델 registry에서 `(model_name, model_contract_version)`으로 새 encoder를 선택한다. 고립 단어 `build_model("tcn")`가 가리키는 기존 `GlossTCN`과 과거 state-dict 의미를 바꾸지 않는다. 임의의 `strict=False` 로딩으로 다른 구조의 가중치를 조용히 건너뛰지 않는다.

### 8.2 공정한 LSTM / TCN / ST-GCN 비교

현재 문장 recurrent 경로는 **BiLSTM**이다. 이를 그냥 LSTM으로 적지 않는다. 사용자 기준의 단방향 LSTM-CTC를 별도 구현하거나, 초기 표는 `BiLSTM-CTC / TCN-CTC / ST-GCN-CTC`로 정확히 표기한다.

- offline 표: BiLSTM·non-causal TCN·non-causal ST-GCN처럼 앞뒤 문맥 사용을 허용한 조건을 비교한다. RF 차이는 기록한다.
- causal 표: 단방향 LSTM·causal TCN·causal temporal ST-GCN처럼 미래 정보 미사용 조건과 전처리 lookahead를 맞춘다.
- 단방향 LSTM과 non-causal TCN을 비교할 수도 있으나 미래 문맥 차이가 포함된다는 한계를 밝힌다. 순수 recurrence/convolution 효과로 단정하지 않는다.
- 같은 50개 ID map·manifest·NPZ·split·길이 정책·augmentation·seed·학습 budget·loss·metric·장치·decoder를 사용한다.
- ST-GCN은 동일 canonical74에서 topology가 보존되는 node tensor를 구성한다. common2d의 hand-local·geometry 정보까지 동일하게 제공하려면 공통 보조 branch 등 입력 정보 정책을 명시한다. TCN도 이미 관절 좌표·기하 정보를 입력받으므로 “공간 정보가 전혀 없다”고 설명하지 않는다.
- 기존 ST-GCN graph 연결도 의미 검수가 필요하다. graph edge·temporal causality·입력 정보가 검증되기 전에는 완성된 공식 ST-GCN benchmark로 취급하지 않는다.

benchmark 집계에서 `model_args`는 모델 사이에 달라도 되지만 **같은 모델·설정·실험군 안에서는 같아야 한다.** 공통 데이터·학습 예산·decoder 계약은 모델 사이에도 같아야 한다. architecture config hash를 별도로 저장하고 동일 구조의 다른 hyperparameter run은 다른 실험군으로 분리한다.

동일 seed가 중복되거나 실험군별 seed 집합이 다르면 거부한다. scratch와 warm-start는 별도 집계한다. 전이 원천·동결 일정·tuning trial 수와 계산 시간을 함께 기록한다. 대규모 탐색을 한 모델과 기본값 한 번만 실행한 모델의 순위를 동일 예산 비교로 보고하지 않는다.

## 9. 평가 지표와 최종 선택

### 9.1 문장 태스크의 주 지표

```text
corpus gloss WER = (S + D + I) / N
S: 치환, D: 삭제, I: 삽입, N: 전체 reference gloss 수
sentence exact match = 배열의 길이·순서·반복이 모두 일치한 문장 비율
```

문장별 WER의 단순 평균과 corpus WER를 혼동하지 않는다. WER는 삽입 때문에 1보다 클 수 있어 0~1로 자르지 않는다. `1-WER`를 classification accuracy라고 부르지 않는다. single-gloss와 multi-gloss 결과를 따로 제시하고, checkpoint 선택은 미리 고정한 closed validation corpus WER를 따른다.

### 9.2 Macro F1·per-gloss recall·confusion matrix

문장 출력에는 고정된 프레임 정답 class가 없으므로, 두 gloss 배열의 Levenshtein 정렬로 token TP/FP/FN을 계산한다. 동일 비용 경로의 tie-break는 기존 scorer의 순서인 substitution → deletion → insertion으로 고정해 모델마다 같게 쓴다.

| 정렬 결과 | 집계 |
|---|---|
| 올바른 gloss g | `TP_g += 1` |
| 정답 g → 예측 h 치환 | `FN_g += 1`, `FP_h += 1` |
| 정답 g 삭제 | `FN_g += 1` |
| 예측 h 삽입 | `FP_h += 1` |

`precision_g=TP/(TP+FP)`, `recall_g=TP/(TP+FN)`, `F1_g=2TP/(2TP+FP+FN)`으로 계산한다. 이는 **정렬 기반 gloss token F1**이며 기존 고립 단어 classification F1과 별개다. 순서 오류를 포함한 전체 판단에는 WER·exact match를 함께 쓴다.

주 macro-F1은 해당 split에 reference support가 있는 in-vocabulary 라벨의 F1 평균으로 고정하고 참여 라벨 수를 표시한다. reference support=0인 라벨의 recall은 N/A로 두되, 해당 라벨의 삽입·오예측 수는 별도 기록한다. 필요하면 zero_division=0의 fixed-50 평균을 추가로 표시하되 주 평균과 구분한다. full/OOV 집합의 F1과 closed F1을 섞지 않는다.

confusion은 정답/예측 50개 외에 **삭제 열 `∅`와 삽입 행 `∅`**을 두고 support·raw count·정규화 값을 저장한다. full 평가의 OOV 정답은 별도 행 또는 별도 오류 파일에 원문으로 보존한다.

### 9.3 오류 분석

signer·angle·source·입력 T·gloss 수·반복 유무·고빈도/희소 라벨·seen/unseen composition별로 분석한다. `내리다/차내리다`, `좌회전/우회전`, `고장/불량/안되다/불가능`, `여기/저기/곳`을 우선 확인하되, 실제 혼동이 확인됐다고 미리 서술하지 않는다.

TCN에서는 RF보다 긴 문장, dilation·문장 끝 경계, blank 과다/삽입, 반복 소실, 손 가림, fps 차이에 따른 오류를 확인한다. “LSTM은 긴 동작, TCN은 시간 패턴, ST-GCN은 손 모양에서 틀린다” 같은 예시는 검증할 가설로만 사용한다.

### 9.4 지연·parameter·메모리

현재 evaluator의 지연은 warmup 없는 **batch 전체의 전송+forward+decode**다. batch size 16의 값을 문장당 지연으로 해석하지 않는다. 별도 latency 도구에서 다음을 측정한다.

1. 동일한 목표 CPU/GPU·thread 수·정밀도, `eval`·inference mode, batch=1을 고정한다.
2. 대표 길이 구간마다 20회 warmup 후 100회 이상 측정한다. 장치·실행 횟수·입력 길이 목록을 저장한다.
3. GPU는 측정 앞뒤 synchronize 또는 CUDA event 등으로 실제 완료를 측정한다.
4. forward-only, 전송+forward+CTC decode, 문장 종료→feature 완성→최종 gloss 반환의 전체 시간을 분리한다.
5. p50/p95, 최대 T, peak RSS/VRAM, 학습/배포 parameter 수, export bytes를 저장한다. 모델 간 같은 문장 목록을 사용한다.

수어 수행 자체의 촬영 시간을 문장 종료 후 응답 시간에 넣지 않는다. landmark 추출·전처리·서비스 전달 시간이 포함되는지는 명시한다. causal streaming을 주장할 때는 별도로 emission/commit 지연·lookahead·cache 메모리를 측정한다.

### 9.5 선택 규칙

초기 연구 점검선은 validation multi-gloss WER≤0.30, 10~20문장 진단 train WER≤0.05, 목표 장치의 문장 종료 후 전체 p95≤1초로 둔다. 이는 기존 계획·서비스 목적을 반영한 **개발 목표이며 실측값이나 보장치가 아니다.** per-gloss recall 0.80 미만은 support와 함께 우선 분석한다.

최종 비교는 seeds 42/123/2026의 평균±표준편차, 각 signer·핵심 gloss 실패, WER·정렬 기반 F1·지연·크기의 trade-off로 판단한다. 필요하면 동일 발화의 다중 angle 의존성을 반영한 `SEN+signer` 그룹 단위 paired bootstrap을 보조로 사용한다. test signer가 2명뿐이라는 일반화 한계도 남긴다.

예를 들어 WER 차이를 1%p 이내로 동등하게 볼지, p95·메모리 예산을 얼마로 둘지는 **test를 보기 전에** 서비스 조건과 validation에서 고정한다. test 결과를 보고 동등성 기준을 바꾸지 않는다. 성능·속도 우위가 불분명하면 최종 모델을 보류하고 추가 독립 signer 데이터를 수집한다.

## 10. 실험 단계와 인수 조건

| 단계 | 작업 | 통과·산출물 |
|---|---|---|
| G0 | 50개 snapshot·source/QA/누출 audit | ID/hash·제외 사유·coverage·split 고정 |
| G1 | 공통 feature 제작·overlay·사전 점검 | 유효 T·mask·finite·CTC 길이·gloss support 확인 |
| G2 | TCN correctness·checkpoint·export 인수 테스트 | 아래 필수 조건 통과 |
| G3 | 실제 train 문장 10~20개 overfit | train WER≤0.05, 반복 보존, all-blank 붕괴 없음 |
| G4 | TCN 기본형 scratch × 3 seeds | val WER/S/D/I·exact match·F1·recall·시간 저장 |
| G5 | RF 깊이 4/6/7, greedy/beam, 필요 시 sampling | validation에 한정한 동일 탐색 예산 비교 |
| G6 | recurrent/ST-GCN 동일 프로토콜 재학습 | 이번 50개·같은 feature·seed 집합의 표 완성 |
| G7 | 선택 정책·decoder·checkpoint 동결 후 test | closed/available-domain full 결과·누락 분모 기록 |
| G8 | MediaPipe zero-shot·동일 데이터 fine-tune·독립 웹캠 | extractor/domain 차이와 배포 지연 검증 |

필수 테스트는 단순 shape 확인을 넘어 다음 실패를 실제로 잡아야 한다.

- T=1·RF보다 짧은 입력·긴 입력·서로 다른 B/T·극단적인 길이 차이에서 forward/backward가 유한하다.
- 단독/혼합 batch·다른 padding 길이·padding 값·batch 순서에서 유효 logits가 일치한다.
- mask 내부 구멍·빈 입력·잘못된 feature dim·NaN/Inf·짝수 kernel·잘못된 dilation을 거부한다.
- `T<U+R`을 loss 전에 거부하고 blank로 분리된 반복 gloss를 보존한다.
- padding frame은 decode에 들어가지 않고, OOV reference는 full 평가에서 보존된다.
- 모델 이름·구조 버전·라벨 순서·manifest/feature hash가 다른 checkpoint·resume·test protocol을 거부한다.
- 기존 단어 TCN·기존 BiLSTM 문장 checkpoint를 같은 결과로 복원한다.
- causal 모드에서 미래 입력을 바꿔도 과거 logits가 변하지 않는다. streaming 개발 시 cache chunk 동등성도 검사한다.
- TCN export의 여러 B/T·lengths에서 원본 logits와 decode가 일치한다.
- benchmark는 다른 architecture를 허용하면서 동일 실험군의 설정 변경·중복 seed·예산/모집단 불일치를 차단한다.
- 정답 입력을 바꿔도 추론 feature가 같으면 예측은 같다. 진단 overfit checkpoint는 최종 test·정식 집계에서 차단한다.

synthetic feature·고립 단어 연결은 코드 검증용이다. G3 이후 문장 성능 근거에는 실제 자연 문장을 사용한다. 이번 문서 작성 과정에서는 위 테스트를 생성하거나 실행하지 않았다.

## 11. 실행 절차와 CLI 계약

### 11.1 공통 준비 명령 — 현재 옵션이 존재하는 경로

아래 명령은 **이 문서에서 실행하지 않았다.** 원천 확보·snapshot·모집단 결정을 끝낸 후 실행한다. 외부 데이터 원본을 변경하지 않고 결과는 새 artifact 디렉터리에 둔다.

```bash
cd /home/modeep/aaa/sms_server
cp -n '/home/modeep/aaa/sms-data/manifests/new friendly labels.txt' \
  ai/config/sentence-new-friendly50-v1-labels.txt
sha256sum ai/config/sentence-new-friendly50-v1-labels.txt

PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.build_sentence_manifest \
  --metadata-root /home/modeep/aaa/sms-data/raw/sentence/metadata \
  --vocabulary ai/config/sentence-new-friendly50-v1-labels.txt \
  --keypoint-root /home/modeep/aaa/sms-data/raw/sentence/keypoints-selected \
  --archive-root /home/modeep/aaa/sms-data/raw/sentence/keypoints-archives \
  --extraction-reports /home/modeep/aaa/sms-data/manifests \
  --angles D F L R U \
  --available-only \
  --output ai/artifacts/sentence-new-friendly50-v1/data/sentences.jsonl

PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.build_sentence_features \
  --manifest ai/artifacts/sentence-new-friendly50-v1/data/sentences.jsonl \
  --splits train val
```

snapshot이 이미 있으면 덮어쓰지 않고 hash를 확인한다. 복사 후 표시된 SHA-256이 3.1절 원본 hash와 다르면 중단한다. 위 manifest는 현재 데이터로 실행하면 test 원천이 없는 pilot subset이므로 정식 benchmark에 사용하지 않는다. 정식 버전은 REAL17/18 준비·결합 보고서 대응·누락 audit 후 새 dataset version으로 고정한다. `--available-only`의 제외 수를 결과에 남긴다. full val 평가는 별도로 OOV feature를 `--include-oov`로 준비하며, 일반 train loss에는 포함하지 않는다.

manifest builder는 raw 파일 인덱싱과 압축본 hash 읽기를 포함하므로 CPU/RAM/빈 공간을 확인한다. 압축 stream에는 `zstd`가 필요하며 모든 signer를 동시에 복원하지 않는다.

### 11.2 TCN용 목표 CLI — 구현 후에만 사용

**아래 `--model tcn`·`--tcn-*`는 제안하는 신규 CLI이며 현재 문장 trainer에서는 동작하지 않는다.** 다른 기존 옵션도 TCN loader/evaluator를 보완한 뒤 연계할 수 있다. GPU 사용 가능 여부는 실행 환경에서 확인하고, 여기서는 `--device auto`를 사용한다.

```bash
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.train_sequence \
  --manifest ai/artifacts/sentence-new-friendly50-v1/data/sentences.jsonl \
  --vocabulary ai/config/sentence-new-friendly50-v1-labels.txt \
  --output ai/artifacts/sentence-new-friendly50-v1/runs/tcn-rf253/seed-42 \
  --model tcn --hidden-size 256 --num-layers 6 --dropout 0.3 \
  --tcn-kernel-size 3 --tcn-dilations 1 2 4 8 16 32 \
  --tcn-mode noncausal --tcn-norm layernorm \
  --epochs 60 --batch-size 8 --lr 0.0003 --weight-decay 0.0001 \
  --early-stopping 10 --seed 42 --device auto
```

`num_layers`는 TCN에서 residual block 수를 의미하며 dilation 목록 길이와 같은지 검사한다. 사전 점검은 같은 설정에 `--preflight-only`를 추가한다. 진단은 별도 output과 `--diagnostic-samples 20`을 사용하고 정식 validation 결과와 구분한다. seed 123/2026은 출력 폴더와 seed를 함께 바꾸고 split은 유지한다.

```bash
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.evaluate_sequence \
  --manifest ai/artifacts/sentence-new-friendly50-v1/data/sentences.jsonl \
  --checkpoint ai/artifacts/sentence-new-friendly50-v1/runs/tcn-rf253/seed-42/best.pt \
  --split val --scope closed --decoder greedy --batch-size 8 --device auto \
  --output ai/artifacts/sentence-new-friendly50-v1/reports/tcn-rf253-seed42-val
```

val에서 beam을 비교하려면 별도 폴더에 `--decoder beam --beam-width 10`으로 실행하고 실제 decode latency도 측정한다. 모델 간 공통 greedy 결과 표를 반드시 남기고, 모델별로 선택한 decoder 결과는 별도 표로 제시한다.

### 11.3 최종 test와 추론

데이터가 모두 준비되고 TCN 경로를 개발한 뒤 다음 순서를 따른다.

1. 정식 동일 manifest로 학습한 3-seed 정책·checkpoint·decoder·scope·latency 조건을 확정한다.
2. `freeze_sequence_protocol`에 해당 checkpoint와 실제 val `metrics.json`을 전달한다. `scope=both`라면 OOV를 포함한 test feature가 모두 있어야 한다.
3. `build_sentence_features --splits test`로 명시적으로 test feature를 만든다. manifest 내용은 변경하지 않는다.
4. `evaluate_sequence --split test --protocol ...`로 동결한 모든 seed를 평가한다. test 결과로 seed 하나를 다시 고르지 않는다.
5. 학습 checkpoint를 `sentence_session --features 실제문장.npz` 또는 `--video 실제문장.mp4`에 전달해 정답 없는 출력을 확인한다.
6. `export_sequence`의 TCN wrapper로 TorchScript를 만들고 동적 길이 동등성을 확인한다. ONNX는 별도 export 구현·검증이 없는 한 지원한다고 적지 않는다.

## 12. 결과 디렉터리와 보고 형식

```text
/home/modeep/aaa/sms_server/ai/artifacts/sentence-new-friendly50-v1/
├─ data/
│  ├─ sentences.jsonl
│  ├─ sentences.report.json
│  ├─ dataset-audit.json
│  └─ features/                 # 공통 NPZ + meta.json
├─ runs/
│  ├─ tcn-rf253/seed-{42,123,2026}/
│  ├─ bilstm/seed-{42,123,2026}/
│  └─ stgcn/seed-{42,123,2026}/
├─ reports/
│  ├─ validation/
│  ├─ frozen-protocols/
│  ├─ test/
│  ├─ latency/
│  └─ comparison/
├─ predictions/                 # sample별 reference / prediction 분리
└─ exports/
```

예측 JSONL에는 `sample_id`, `reference_glosses`, `predicted_glosses`, signer/angle/source, T, OOV 목록, S/D/I를 저장한다. 평균만 남기지 않고 재채점 가능한 배열을 보존한다. 비교 결과에는 모델·구조 버전·seed 집합·data/feature hash·decoder·측정 장치를 포함한다.

최종 표의 값은 실측 전까지 비워 둔다.

| 모델 | test multi WER ↓ | 전체 WER ↓ | exact match ↑ | alignment macro-F1 ↑ | 최저 supported recall | batch=1 전체 p95 | 배포 params |
|---|---|---|---|---|---|---|---|
| BiLSTM-CTC 또는 명시적 LSTM-CTC | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 |
| TCN-CTC, noncausal RF253 | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 | 계산상 약 2.50M |
| ST-GCN-CTC | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 |

“전체 WER”의 모집단이 closed인지 available-domain full인지 표 제목에 명시한다. 평균±표준편차, single/multi 문장 수, gloss support, coverage, 가장 큰 S/D/I 오류를 함께 보고한다.

## 13. 완료 정의와 이번 문서의 검증 범위

- [ ] 원본 50개와 동일한 snapshot·ID map·hash가 있다.
- [ ] source/QA 제외·OOV·coverage와 signer/group 누출 검사가 기록됐다.
- [ ] 문장 T를 보존한 공통 feature와 검수된 gloss 정답이 대응한다.
- [ ] 새 TCN 문장 encoder·학습·loader·session·평가·동결·export가 연결됐다.
- [ ] padding 불변성·CTC 반복·길이·OOV·resume·export 테스트를 통과했다.
- [ ] 실제 자연 문장 overfit와 scratch 3-seed 학습이 끝났다.
- [ ] 같은 50개·데이터·budget의 recurrent/ST-GCN 비교 결과가 있다.
- [ ] test 전에 선택 정책을 동결하고 최종 WER/F1/recall/coverage를 기록했다.
- [ ] batch=1 지연·parameter·메모리와 MediaPipe/웹캠 domain 차이를 측정했다.
- [ ] 최종 모델을 선택한 근거·실패 사례·다음 개선 가설을 보고서에 남겼다.

이번에는 문서·코드를 읽고, 라벨의 50개 고유성·bytes hash, train 14명의 형태소 주석 140,000건, 추출 보고서 대응 support, 압축 영수증의 report hash/size 대응을 읽기 전용으로 확인했다. validation/test의 gloss를 이번 통계 산출에 사용하지 않았고 모델 forward·학습·성능 평가·export는 실행하지 않았다.

train annotation 감사 입력의 재현용 SHA-256:

```text
b99e98d19acf26da36823fbfee11d29036b6270b9aaad7af7337b482351fb125
```

계산 규칙: `metadata/train/morpheme/**/*_morpheme.json`의 경로를 정렬하고 공식 train 14명·5각도에 해당하는 각 파일에 대해, 데이터 루트 상대 경로 UTF-8 bytes + NUL + 원본 JSON bytes를 차례로 SHA-256에 넣었다. 정답은 NFC/strip·시간순 정렬·구간 QA를 거쳤다. 추출 보고서와의 교집합은 canonical sample ID로 계산했다. 이 hash는 feature hash나 학습 성능 증거가 아니다.

이 설계의 첫 개발 작업은 **50개 어휘 snapshot·원천 coverage 동결 → padding을 처리하는 문장 TCN encoder → CTC 전체 실행 경로 연결 → 실제 문장 overfit**다. 이후 동일 조건 benchmark와 오류 분석으로 최종 모델을 결정한다.
