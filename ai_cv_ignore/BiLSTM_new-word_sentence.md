# 문장 친화 어휘 기반 BiLSTM 문장 수어 → gloss sequence 학습 계획

- 작성일: 2026-10-20 (Asia/Seoul)
- 선정 어휘: [sentence friendly word-labels.txt](</home/modeep/aaa/sms-data/manifests/sentence friendly word-labels.txt>)
- vocabulary version: `sentence-friendly-v1`, **318 gloss**
- 목표: 실제 문장 주석의 어휘와 연결 구조에 맞춰 BiLSTM-CTC를 학습하고, 문장 전체의 수어를 **순서 있는 단어 단위 gloss sequence**로 출력한다.
- 현재 상태: 라벨 선정·주석 분석 기록을 바탕으로 문장 feature와 BiLSTM-CTC 학습을 준비한다. 한국어 문장 생성은 개발 범위에 포함하지 않는다.
- 이번 수정: 출력 계약, 필수 데이터, 평가 지표와 완료 기준을 영상→gloss sequence에 맞춰 정정한다. 아래 선정 통계·초기 코드 점검은 최초 조사 시점의 기록이다.

> 2026-10-21 개발 인계: 이 계획에 따른 BiLSTM-CTC 코드와 후속 실행 절차는 [BiLSTM!!!.md](/home/modeep/aaa/sms_server/BiLSTM!!!.md)에 정리했다. 아래의 미구현 항목·CLI 설명은 계획 수립 시점의 기록이며, 현재 구현 상태와 명령은 인계서를 우선한다. 이번에는 학습·검증·테스트를 실행하지 않았다.

## 1. 새 방향과 선정 결론

기존 응급 단어 50개에 맞춰 문장을 만드는 접근에서, **실제 REAL/SEN 문장을 보존할 수 있는 어휘를 먼저 정하는 접근**으로 전환한다. 원래 50개 또는 정정 49개로 돌아가는 것을 이번 계획의 선행 조건으로 두지 않는다.

이번에 만든 라벨 파일에는 318개를 한 줄에 하나씩 저장했다. 제목·번호·주석·blank/unknown/BOS/EOS는 넣지 않았다. 기존 `read_gloss_vocabulary()`에 바로 전달할 수 있는 형식이다.

핵심 확인 결과:

- 학습 signer 14명의 문장 주석에서 충분한 사람별 support를 갖는 라벨 318개를 선정했다.
- 이 어휘는 유효한 학습 주석 token의 **99.4705%**를 포함한다.
- 두 gloss 이상 문장 표본의 **98.7098%**를 token 삭제 없이 온전히 사용할 수 있다.
- 기존 응급 50개로 같은 학습 자료를 검사하면 사용 가능한 다중 gloss 문장은 **0개**다.
- 따라서 새 어휘는 실제 문장 학습 표본을 확보하는 데 적합하다. 위 수치는 **어휘 커버리지이며 gloss sequence 인식 정확도나 WER 실측값이 아니다.**

현재 REAL/SEN은 길찾기·교통·장소·창구 요청 표현 중심이다. 이 계획은 우선 그 도메인에서 문장 전체의 gloss sequence 인식 성능을 검증한다. 응급·의료 도메인 성능은 해당 자연 문장과 정답 gloss sequence를 추가한 별도 버전으로 평가한다.

## 2. 어휘 선정에 사용한 데이터와 누출 방지

### 2.1 선정용 학습 집합

선정 입력:

```text
/home/modeep/aaa/sms-data/raw/sentence/metadata/train/morpheme/
```

선정에 사용한 signer:

```text
REAL01, REAL02, REAL03, REAL04, REAL05, REAL07,
REAL09, REAL10, REAL11, REAL12, REAL13, REAL14, REAL15, REAL16
```

REAL06/08은 validation, REAL17/18은 official holdout으로 남긴다. **이번 어휘 선정·support 기준·어휘 수 결정에 이 네 사람의 주석을 사용하지 않았다.** 이전 문서에서 전체 데이터의 분포를 살핀 이력과 별개로 이번 선정 통계는 위 14명만으로 다시 계산했다.

1차 선정에서는 각 촬영의 정면 F 하나만 읽었다. 같은 발화를 5개 각도로 센 빈도가 어휘 선정 점수를 부풀리지 않게 하기 위해서다. 선정 후에는 같은 train signer의 D/F/L/R/U 전체를 검사했으며 목록을 수정하지 않았다.

### 2.2 실제 검사 수치

| 항목 | 정면 F | train 5각도 전체 |
|---|---:|---:|
| 읽은 주석 | 28,000 | 140,000 |
| 기본 구조·시간 검사를 통과한 주석 | 27,983 | 139,915 |
| 격리: 빈 정답 | 14 | 70 |
| 격리: 잘못된 시간 구간 | 3 | 15 |
| 유효 주석 중 두 gloss 이상 | 25,888 | 129,440 |
| 유효 주석의 token 수 | 89,146 | 445,730 |
| 관측한 서로 다른 gloss | 441 | 441 |
| 새 318개만으로 완전히 표현되는 주석 | 27,625 | 138,125 |
| 위 표본 중 두 gloss 이상 | 25,554 | 127,770 |
| 새 어휘가 포함하는 token 수 | 88,674 | 443,370 |

5각도는 같은 발화의 다중 시점이다. **138,125개 파일은 27,625개 촬영 그룹**에 해당한다. 5각도를 독립 발화 수 5배로 보고하지 않는다.

같은 `SEN ID + signer` 그룹에서 5개 angle의 정규화된 gloss sequence가 일치하는지도 확인했다. 기본 QA를 통과한 27,983개 그룹은 모두 5각도 정답이 일치했다. 좌표·실제 동작·gloss 의미가 검증됐다는 뜻은 아니다.

기존 문서의 443개는 모든 signer의 F 주석을 본 값이다. 여기의 441개는 train 14명만 사용하고 잘못된 주석을 격리한 뒤의 값이므로 모집단이 다르다.

### 2.3 기본 주석 QA와 정규화

- 파일명에서 SEN ID와 signer를 읽고 angle은 마지막 `D/F/L/R/U` token으로 해석한다.
- `data`를 start 시간순으로 정렬한다.
- 각 구간은 `0 <= start < end <= duration + 0.001`이어야 한다.
- 구간별 `attributes`는 하나여야 하며 빈 target sequence는 격리한다.
- label은 Unicode NFC와 앞뒤 공백 제거만 적용한다.
- 동의어·어미·숫자 표기는 자동 병합하지 않는다. token을 한국어 어절로 다시 나누지도 않는다.
- 원본 주석은 수정·삭제하지 않는다.

## 3. 318개를 선택한 규칙과 근거

### 3.1 선정 규칙

1. 유효한 train F 주석에 나타난 label을 후보로 삼는다.
2. 14명 중 **8명 이상**에게서 관측된 label만 유지한다.
3. 유지한 label을 다음 순서로 정렬한다.
   - 서로 다른 train SEN ID에 나타난 수 내림차순.
   - train F token 빈도 내림차순.
   - 동률은 label의 Unicode 순서.
4. 상위 50개처럼 수를 미리 자르지 않고, 위 사람별 support를 통과한 **318개 전부**를 기본 vocabulary로 채택한다.
5. 최종 목록의 모든 라벨이 in-vocabulary 문장 집합에도 실제 support가 있는지 확인한다.

실제 선정 라벨은 최소 11명의 train signer에게서 나타났으며, 완전히 표현 가능한 문장만 남겨도 318개 모두 학습 표본이 있다. 최소 F token support는 11개다.

관측 441개 중 제외된 123개는 사람별 support가 부족한 후보다. 합계 472 token이며, 한 사람의 표기 변형·드문 표현·오탈자 가능성이 섞여 있다. 낮은 support만으로 잘못된 수어라고 단정하지 않는다. 별도 audit 대상으로 보존한다.

예: `,곳`, `없다'`, `고항`, `쓰려지다`, `U`는 최종 목록에 없다. `도로`, `쥐`, `여기로`처럼 표면상 정상인 항목도 해당 주석에서는 한 signer에만 나타나 이번 기준으로 제외됐다. 이후 전문가가 동작·의미를 확인한 정규화 사전으로 복구할 수 있다.

### 3.2 어휘 수에 따른 완전한 문장 커버리지

아래는 동일한 사람별 support 기준을 통과한 후보를 위 순서로 정렬해 앞부분 K개만 사용한 비교다. 기존 응급 50개와는 다른 목록이다.

| 후보 수 | token 커버리지 | 전체 주석 완전 포함률 | 다중 gloss 문장 완전 포함률 |
|---:|---:|---:|---:|
| 50 | 71.2920% | 29.9682% | 29.9560% |
| 100 | 86.2921% | 67.6089% | 69.8432% |
| 150 | 93.2381% | 82.8896% | 85.1862% |
| 200 | 96.3397% | 90.2083% | 92.0233% |
| 250 | 98.0111% | 94.5538% | 95.3337% |
| 275 | 98.7436% | 96.7909% | 97.0952% |
| 300 | 99.2159% | 98.0417% | 98.0763% |
| **318** | **99.4705%** | **98.7207%** | **98.7098%** |

318개를 기본으로 삼으면 250개보다 실제 다중 gloss 문장을 874개 더 유지하고 드문 요청·시간·장소 표현도 포함한다. 최종 모델의 WER·지연·희소 라벨 오류는 실제 학습에서 확인해야 한다. 250개는 축소 ablation 후보로 남기되 성능 비교 시 공통 문장 집합과 각 목록의 전체 서비스 커버리지를 함께 보고한다.

318개 vocabulary로 적어도 일부 train signer의 주석을 사용할 수 있는 SEN ID는 2,000개다. 그러나 같은 SEN ID의 모든 유효 signer 변형까지 빠짐없이 포함되는 것은 **1,647개**다. “문장 2,000개를 전부 완벽하게 처리한다”는 뜻으로 해석하지 않는다.

### 3.3 실제 연결 표현에 쓰이는 어휘

| 역할 | 선정된 라벨 예시 |
|---|---|
| 지시·사람·질문 | 곳, 여기, 저기, 나, 당신, 사람, 무엇, 어디, 어떻게, 누구, 왜, 얼마 |
| 동작·요청 | 가다, 내리다, 차내리다, 도착, 찾다, 알려주다, 도와주다, 기다리다, 주세요, 말하다 |
| 부정·상태 | 없다, 안, 안되다, 불가능, 아니다, 가능, 있다, 괜찮다, 고장, 불량 |
| 순서·시간·방향 | 다음, 전, 후, 지금, 다시, 아직, 시간, 왼쪽, 오른쪽, 좌회전, 우회전 |
| 교통·장소·창구 | 지하철, 버스, 택시, 갈아타다, 카드, 충전, 안내소, 병원, 응급실, 보건소 |
| 구체 명칭·수량 | 서울역, 명동, 송파, 119, 1호, 9호, 5분, 10분, 1시간, 만원 |

출력의 기본 단위는 데이터셋 gloss다. `차내리다`를 `차 + 내리다`로, `단말기터치`를 임의의 한국어 단어로 분해하지 않는다. `1호/2호`, `만원/오천원`도 현재는 관측한 gloss token 그대로 둔다. 처음 보는 숫자·지명까지 조합하는 능력은 별도 숫자·지문자 branch의 과제다.

`꼿다`, `위쪼이다`, `뼈곳`, `알려받다` 같은 특이 표기는 여러 signer의 원천 주석에 있어 파일에 그대로 보존했다. 일반 한국어 표준어 또는 의미 검수 완료 라벨이라는 뜻은 아니다. 실제 동작과 주석을 대조해 수정이 필요하면 alias·근거를 기록하고 새 vocabulary version으로 생성한다. 정확도를 높이려면 이름을 그럴듯하게 바꾸는 것보다 이 검수가 먼저다.

## 4. 데이터 준비: REAL/SEN 문장을 직접 학습한다

### 4.1 확보된 것과 추가로 필요한 것

| 항목 | 현재 상태 | 후속 작업 |
|---|---|---|
| REAL/SEN 형태소 주석 | 로컬 보유 | 새 vocabulary로 manifest 제작 |
| 318개 vocabulary | 이번에 생성 | hash와 ID 순서 고정 |
| 선택 SEN의 전체 keypoint 또는 원천 MP4 | 학습용 입력으로 준비된 결과 미확인 | 해당 원천 확보·무결성·대응 검사 |
| 문장 `[T,465]` feature | 미준비 | 가변 길이 feature builder 구현 |
| 문장별 정답 gloss sequence | 형태소 주석에서 구성 가능 | 시간순 정렬·동작과의 의미 정합성 검수 |
| 문장 checkpoint | 없음 | BiLSTM-CTC 학습 |

주석의 MP4 URL은 원천 파일을 확보했다는 증거가 아니다. 필요한 SEN의 keypoint를 우선 확보하고, overlay와 MediaPipe 비교에 필요한 영상부터 선택 수집한다. fileKey는 실제 제공 파일 트리에서 확인하고 문서에 추정값을 적지 않는다.

### 4.2 문장 선별과 OOV 처리

- train에서는 기본 QA를 통과하고 전체 gloss가 318개 안에 있는 문장만 사용한다.
- OOV가 있는 경우 **문장 전체를 제외 목록에 기록**한다. 해당 token만 삭제하지 않는다.
- 두 gloss 이상이 주 평가 대상이지만 단일 gloss 발화도 보조 학습에 포함한다.
- 선정된 318개 중 **26개는 현재 완전 포함 표본에서 단일 gloss 발화로만 나타난다.** 따라서 multi-gloss train만 남기면 이 라벨의 학습 support가 0이 된다.
- 특히 왼쪽/오른쪽, 알다/모르다, 아니다 등의 문장 안 연결 사용은 별도 자연 문장 수집으로 보강한다. 단일 gloss 성능을 문장 내 일반화로 대체하지 않는다.

validation은 어휘를 고정한 뒤 in-vocabulary 집합을 만들어 모델 선택에 쓰되 원래 전체 주석 수와 제외율도 공개한다. test는 두 결과를 함께 보고한다.

1. 완전 in-vocabulary 문장의 closed-vocabulary WER.
2. OOV 문장도 보존한 전체 도메인 WER·OOV 비율·서비스 커버리지.

전체 도메인 평가에서는 raw 정답 token을 보존한다. 모델이 낼 수 없는 OOV도 실제 S/D/I 오류에 반영한다. 현재 `SentenceFeatureDataset`은 OOV target을 만나면 실패하므로 **정답 token ID 변환 없이 추론 가능한 평가 dataset**을 별도로 구현해야 한다. test에서 불편한 문장을 조용히 제거해 낮은 WER만 보고하지 않는다.

### 4.3 split과 새로운 조합 평가

| split | signer | 사용 |
|---|---|---|
| train | REAL01~16에서 REAL06/08 제외, 14명 | 어휘 선정·모델 학습 |
| val | REAL06, REAL08 | checkpoint·decoder·학습 설정 선택 |
| test | REAL17, REAL18 | 동결된 protocol의 최종 평가 |

동일 signer 및 동일 `SEN ID + signer`의 여러 angle·파생본은 split을 넘지 않는다. test signer는 isolated pretrain·문장 모델 학습·모델 선택에도 사용하지 않는다. 구형 50-label checkpoint는 REAL17/18을 학습했으므로 기본 초기값으로 사용하지 않는다.

별도 unseen-composition 시험은 train 주석에서 gloss 조합·유사 template를 묶은 뒤 학습 전에 고정한다. 특정 조합을 composition holdout으로 정하면 **다른 signer가 수행한 같은 조합도 학습에서 제거**해야 한다. 구성 token은 train에서 관측됐어야 한다.

이 경우 이번 318개는 signer-only baseline vocabulary다. 엄격한 unseen-composition 실험은 composition train 부분만으로 어휘를 다시 고정하거나 외부 고정 vocabulary라고 명시하고 token support를 검사한다. composition holdout의 글을 사용해 맞춤 vocabulary를 만들지 않는다.

SEN ID가 다르더라도 gloss sequence가 완전히 같거나 원문의 질문/평서만 다른 경우가 있어 ID만으로 template 독립성을 주장하지 않는다.

### 4.4 전처리 계약

```text
full sentence landmarks: [T,74,2] + landmark_mask [T,74]
features: float32 [T,465]
time/padding mask: bool [T]
```

465차원 구성은 기존 common2d와 맞춘다: xy 148 + velocity 148 + landmark mask 74 + hand-local xy 84 + geometry 11.

- 문장을 단어별 crop으로 분해해 이어 붙이지 않고 전이 동작을 보존한다.
- 전체 문장을 T45 하나로 압축하지 않는다. 실제 길이 T를 유지하고 batch에서 뒤에만 padding한다.
- 시간 위치 mask와 검출 실패 landmark mask를 구분한다. 문장 중간의 검출 실패를 input length에서 단순 차감하지 않는다.
- 긴 누락·비정상 fps·annotation/frame 시간축 불일치는 별도 QA로 격리한다.
- MediaPipe xy는 영상 width/height를 곱해 AI Hub와 같은 pixel-equivalent 좌표로 만든다.
- 현재 `extract_mediapipe.py`의 normalized xy 경로는 `webcam_demo.py`의 pixel 변환 경로와 통합해야 한다.
- schema·feature·전처리·시간 정책·vocabulary·split version 및 hash를 저장한다.

단순 문장 형식 예시:

```json
{"sample_id":"NIA_SL_SEN0056_REAL01_F","signer_id":"REAL01","split":"train","features_path":"features/NIA_SL_SEN0056_REAL01_F.npz","glosses":["지금","카드","충전","가능"],"utterance_group":"SEN0056_REAL01","template_group":"card_recharge_possible"}
```

위 gloss는 실제 train 주석에서 확인했으며 template 이름은 형식 설명을 위한 예시다. `glosses` 배열이 학습·평가 정답이며 `korean_text`와 한국어 문장 reference는 필수가 아니다. 실제 feature와 정답 gloss의 시간·의미 대응을 검수해 확정한다.

## 5. 모델과 학습 설계

### 5.1 우선 모델: 문장 BiLSTM-CTC scratch

```text
[B,T,465]
  → LayerNorm
  → packed 2-layer BiLSTM(hidden=256, bidirectional)
  → [B,T,512]
  → per-frame Linear(512,319)
  → CTC: blank=0, gloss IDs=1..318
  → gloss sequence
```

라벨 파일의 줄 순서를 CTC ID 순서로 고정한다. 318개를 sentence ID class로 사용하는 모델이 아니다. 순서 있는 gloss를 출력하므로 학습에 없던 조합을 평가할 수 있다.

고립 단어용 attention pooling과 classifier head는 CTC 예측 경로에서 사용하지 않는다. 기존 `CTCSignRecognizer`를 재사용하되 가변 길이 정확성을 먼저 보완한다.

### 5.2 선택적 warm-start

scratch baseline을 먼저 만든다. 기존 응급 49/50개 encoder 재학습을 문장 학습의 필수 선행 작업으로 넣지 않는다.

의미 정정 49-label 단어 baseline은 이미 학습돼 있다. [단어 모델 학습·시험 보고서](</home/modeep/aaa/sms_server/new label BiLSTM word.md>)의 encoder를 선택적으로 재사용할 수 있으며, 새 318개 vocabulary의 CTC head는 별도로 학습한다.

새 vocabulary와 의미가 일치하는 고립 단어 자료가 충분히 확보될 때만, test signer를 제외한 새 isolated encoder를 학습해 전이 효과를 비교한다. 현재 `build_manifest.py`에는 정확히 50개라는 제약이 있고 `train_sequence.py`는 source/target label map이 정확히 같아야 하므로 다음 구현이 필요하다.

- isolated manifest의 클래스 수 일반화와 의미 기반 WORD ID audit.
- source/target vocabulary가 다른 경우 명시적 encoder-only 전이.
- 모든 필수 encoder key가 로드됐는지 검사하고 shape가 다른 key를 조용히 건너뛰지 않기.
- source checkpoint hash, 사용 signer, 전이된 parameter 목록 저장.

전이 자체의 효과를 비교할 때는 learning rate·동결 기간·탐색 예산을 scratch 대조군과 맞춘다.

### 5.3 정식 run 전 필수 수정

| 항목 | 현재 한계 | 완료 조건 |
|---|---|---|
| BiLSTM 가변 길이 | `GlossLSTM.encode()`가 mask를 무시 | pack/unpack 처리. 짧은 문장의 단독 추론과 긴 batch 동반 추론이 eval 허용 오차 안에서 일치 |
| CTC 길이 | `T >= U`만 검사 | 인접 동일 gloss 쌍 R을 포함해 `T >= U+R` 검사 |
| 누락 frame | `frame_mask.sum()`만으로 길이 산출 | 실제 시간 길이와 검출 누락 분리, 뒤쪽 padding만 제외 |
| loss 오류 | `zero_infinity=True`로 불가능한 정렬이 숨을 수 있음 | 길이·finite loss/gradient·invalid alignment 통계를 사전 검사 |
| 데이터 계약 | schema/hash·unknown split 검사 부족 | train/val/test·vocabulary·feature·source 이력 불일치 거부 |
| 평가 OOV | OOV reference를 loader가 거부 | full-domain 추론·원문 정답 scorer 경로 추가 |
| 재현·resume | optimizer/RNG 이력 부족 | seed, 환경, optimizer/RNG, manifest·label·checkpoint hash 저장 |
| 결과 집계 | path 중심 비교·중복 seed 위험 | content hash·학습 예산·decoder 설정·중복 seed 검사 |

### 5.4 초기 학습 설정

| 항목 | 기본값 |
|---|---|
| model | BiLSTM 2층, hidden 256, bidirectional |
| dropout | 0.3 |
| optimizer | AdamW, lr 3e-4, weight decay 1e-4 |
| batch | 8~16부터 시작, 길이 bucketing 후 메모리 기준 고정 |
| epochs / early stopping | 최대 60, val gloss WER 최소값, patience 10 |
| gradient clipping | 1.0 |
| seeds | 42, 123, 2026 |
| decoding | greedy 기준선 → validation에서 prefix beam search 비교 |
| augmentation | 작은 coordinate jitter·짧은 landmark dropout부터 검증 |

좌우 flip과 정답 동작을 자르는 temporal crop은 기본 사용하지 않는다. frame/time 변형을 추가하면 CTC 길이 조건과 annotation 일치 여부를 다시 확인한다.

고빈도 `곳/내리다/다음`과 희소 라벨의 차이가 크다. 모든 문장에 같은 가중치를 주는 기준선을 먼저 만들고, train 문장 단위의 희소 gloss 보강 sampling을 비교한다. 문장 안 token 순서를 섞거나 isolated용 class-weighted CrossEntropy를 CTC에 그대로 적용하지 않는다.

## 6. 문장 단위 입력과 gloss sequence 출력 계약

### 6.1 목표와 필수 정답

입력은 단어 경계가 주어지지 않은 문장 전체 수어 영상/feature이고, 최종 출력은 원래 수어 순서의 단어 단위 gloss 배열이다. 이 문서에서 문장 단위 수어 번역은 영상→gloss sequence의 연속수어 인식을 뜻한다.

필수 학습 자료는 대응하는 문장 feature와 정답 gloss sequence다. 한국어 문장 reference, gloss↔한국어 pair, 한국어 생성기 학습은 요구하지 않는다. 수어 순서를 한국어 어순으로 바꾸거나 조사·어미·문장부호를 추가하지 않는다.

318개 gloss는 데이터셋의 token 정의를 그대로 따른다. 모델이 문장 전체를 인코딩하더라도 최종 결과가 하나의 sentence ID나 한국어 자유 문장이 되는 것은 아니다.

### 6.2 CTC decoding과 반환 예시

```text
문장 전체 [T,465]
  → BiLSTM의 시간별 문맥 표현
  → 프레임별 318 gloss + blank logits
  → 실제 input length까지 CTC decoding
  → 순서 있는 gloss token 배열 (최종 결과)
```

반환 형식 예시:

```json
{"sample_id":"NIA_SL_SEN0056_REAL01_F","predicted_glosses":["지금","카드","충전","가능"]}
```

- `predicted_glosses`를 저장·전송의 기준으로 사용한다. 화면 표시는 배열을 공백으로 이어 붙일 수 있다.
- blank/padding은 결과에서 제외한다. 인접 동일 ID 축약은 CTC 경로에만 적용하고, blank로 분리된 실제 동일 gloss 반복은 최종 배열에 남긴다.
- 예를 들어 `[아프다, blank, 아프다]`는 `["아프다", "아프다"]`로 반환한다. 후처리에서 같은 단어를 무조건 하나로 줄이지 않는다.
- OOV를 임의의 다른 단어로 대체하거나 원래 정답에서 삭제하지 않는다. 인식 범위·빈 출력·불확실 상태의 정책을 별도로 고정한다.
- 추론은 문장 feature만 입력받는다. 평가 데이터의 정답 gloss는 예측 생성에 전달하지 않는다.

### 6.3 평가 저장 형식

평가 파일은 `sample_id`, `reference_glosses`, `predicted_glosses`를 분리해 저장한다. WER/S/D/I와 sequence exact match는 두 token 배열을 직접 비교해 계산한다. 비수지 표현은 gloss 인식을 돕는 영상 특징·주석으로 활용할 수 있으나 별도의 한국어 문장 생성을 완료 조건에 넣지 않는다.

## 7. 검증·실험 순서와 성능 판단

### 7.1 단계별 실험

| 단계 | 내용 | 통과 조건 |
|---|---|---|
| G0 | 새 vocabulary·정규화·문장 manifest | OOV 처리와 누출·중복·hash 검사 통과 |
| G1 | 10개 이상 실제 문장 영상/landmark overlay | 시간축, 손 좌우, 얼굴·몸 매핑·의미 검수 |
| G2 | 10~20개 실제 문장 train overfit | train WER ≤ 0.05, 반복 gloss 보존, blank collapse 없음 |
| G3 | 318-gloss BiLSTM-CTC × 3 seeds | val WER/S/D/I·길이/signer/라벨별 실패 분석 |
| G4 | 250-gloss 축소 및 beam/sampling 대조 | 동일 공통 집합과 전체 커버리지로 비교 |
| G5 | Gloss 출력 계약 및 MediaPipe 적응 | 정답/예측 gloss 비교, 반복·의미·source별 결과 |
| G6 | 설정 동결 후 test | closed/full-domain·unseen signer·composition 결과 저장 |

최고 seed 하나만 보고하지 않고 평균±표준편차를 제시한다. test 전에 평가할 seed·ensemble·decoder·threshold 정책을 고정한다.

### 7.2 필수 결과와 초기 목표

- corpus gloss WER=(S+D+I)/N, S/D/I 각각의 개수·비율, sentence exact match.
- single-gloss와 multi-gloss, 길이·angle·signer·고빈도/희소 gloss별 분석.
- 어휘 token coverage와 완전한 문장 coverage. 학습/평가 정확도와 별도 표기.
- 부정·방향·시간·금액·장소를 나타내는 gloss의 치환·삭제·삽입 및 token 순서·반복 보존 검수.
- 문장 종료 후 전체 추론 p50/p95, 최대 T, peak RAM/VRAM.
- OpenPose 입력과 MediaPipe 입력, seen composition과 unseen composition 결과 분리.

첫 파일럿의 validation multi-gloss WER ≤ 0.30, 문장 종료 후 목표 장치 p95 1초 이내를 초기 연구 점검선으로 둔다. 실측 보장치나 어휘 선정으로 달성된 결과는 아니다. test 결과에 맞춰 기준·vocabulary를 반복 변경하지 않는다.

`sentence_exact_match`는 정답 gloss 배열 전체와 예측 배열이 길이·순서·반복까지 같은 비율이다. token은 고정 vocabulary의 label 단위로 비교하며 한국어 문장의 어절·문자 단위로 다시 나누지 않는다. 한국어 생성용 metric이나 평가 옵션은 이번 평가에 사용하지 않는다.

## 8. 파일별 구현 계획과 실행 예시

### 8.1 파일 작업

| 파일 | 작업 |
|---|---|
| `sentence friendly word-labels.txt` | **이번에 생성:** 318개, 고정 순서, 1행 1gloss |
| `BiLSTM_new-word_sentence.md` | **이번에 생성:** 본 개발 계획과 선정 근거 |
| `build_sentence_manifest.py` 신규 | 주석 QA, full/in-vocabulary 분류, group·split·정답 gloss sequence 결합 |
| `build_sentence_features.py` 신규 | 문장 전체 가변 T·465차원 feature, 대응·overlay·검출 QA |
| `model.py`, `sequence.py` | packed BiLSTM, CTC 반복·길이, schema·전이 검증 |
| `train_sequence.py` | provenance·resume·길이 bucketing·학습 통계 강화 |
| `evaluate_sequence.py` | OOV 보존 full-domain 평가·부분집합·지연 보고 |
| `benchmark_sequence.py` | content hash·seed·예산 일치 검사 |
| `sentence_session.py`, `export_sequence.py` 신규 | 문장 시작/종료→gloss sequence 반환과 가변 T export |

표의 Python 파일명은 모두 `/home/modeep/aaa/sms_server/ai/src/cv_pipeline/` 기준이다. 신규 파일은 이번 요청에서 구현한 것이 아니라 다음 개발 작업이다.

새 산출물은 `ai/artifacts/sentence-friendly-v1/` 아래에서 버전을 분리한다.

```text
sentence-friendly-v1/
├─ selection.json                  # 이번 train F 선정 통계·입력/라벨 hash
├─ label-support.csv               # 이번 318개 라벨별 token/SEN/signer support
├─ train-all-angle-audit.json       # 이번 train 5각도 검사 결과
├─ data/                           # 이후 문장 manifest·feature·split·정답 gloss
├─ runs/bilstm/seed-{42,123,2026}/   # 이후 CTC run
├─ predictions/                    # sample_id별 predicted_glosses JSONL
└─ reports/                        # 이후 frozen protocol·평가 결과
```

대용량 분석 산출물은 기존 `.gitignore`의 `ai/artifacts/` 정책을 따른다. 선정된 목록과 주요 근거는 저장소 루트의 이번 두 파일에 남긴다.

### 8.2 데이터 준비·정확성 보완 후 사용할 학습 명령

아래 명령은 기존 CLI의 옵션만 사용한다. feature·manifest를 생성하고 5.3절 보완을 끝낸 뒤 실행한다. 이번 작업에서 학습을 시작한 것은 아니다.

```bash
cd /home/modeep/aaa/sms_server
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.train_sequence \
  --manifest ai/artifacts/sentence-friendly-v1/data/sentences.jsonl \
  --vocabulary '/home/modeep/aaa/sms-data/manifests/sentence friendly word-labels.txt' \
  --output ai/artifacts/sentence-friendly-v1/runs/bilstm/seed-42 \
  --model bilstm --hidden-size 256 --num-layers 2 --dropout 0.3 \
  --epochs 60 --batch-size 16 --lr 0.0003 \
  --early-stopping 10 --seed 42 --device cuda
```

seed 123/2026도 같은 고정 split으로 수행한다. 현재 학습 환경은 이전 확인 기준 PyTorch CPU build이므로 실제 GPU 사용 가능 여부와 작은 forward/backward를 실행 환경에서 다시 확인한다. 학습 시간은 최대 T와 소규모 실측값으로 산정한다.

```bash
PYTHONPATH=ai/src .venv/bin/python -m cv_pipeline.evaluate_sequence \
  --manifest ai/artifacts/sentence-friendly-v1/data/sentences.jsonl \
  --checkpoint ai/artifacts/sentence-friendly-v1/runs/bilstm/seed-42/best.pt \
  --split val \
  --output ai/artifacts/sentence-friendly-v1/reports/seed-42-val
```

현재 evaluator는 manifest에 OOV가 없을 때 사용하는 기본 경로다. 평가 출력의 `reference_glosses`와 `predicted_glosses`를 WER/S/D/I 계산에 사용한다. 전체 도메인 OOV 평가·beam search는 필요한 구현을 추가한 뒤 별도 실행한다.

## 9. 완료 정의와 재현 정보

- [x] 학습 signer만으로 문장 친화 vocabulary를 재선정했다.
- [x] 318개 label 파일을 생성하고 중복·빈 label·정규화·기존 loader 호환성을 검사했다.
- [x] train 5각도에서 완전한 문장 커버리지와 촬영 그룹 정합성을 확인했다.
- [ ] 특이 표기·동음이의어·숫자/지명 의미 audit를 완료했다.
- [ ] 선택 SEN의 실제 keypoint/MP4와 검수된 정답 gloss sequence가 대응한다.
- [ ] 가변 길이 BiLSTM·CTC·OOV 평가 보완을 완료했다.
- [ ] 3-seed 실제 문장 학습 checkpoint와 validation 결과가 있다.
- [ ] 문장 전체 feature를 입력해 최종 `predicted_glosses` 배열을 반환한다.
- [ ] 한국어 reference 없이 WER/S/D/I·전체 gloss 배열 exact match·반복 보존을 평가했다.
- [ ] 동결한 test·composition·MediaPipe·지연 평가와 실패 사례를 보고했다.

라벨 파일 SHA-256:

```text
d800a57a2248eafd36f6523b7e16807ba5cb29b60ac5758c06c5058d216e6ed9
```

선정 입력 hash는 상대 경로 정렬 순서에서 `path UTF-8 + NUL + 원본 JSON bytes`를 차례로 SHA-256에 넣어 계산했다.

```text
train F:
5195cb65d4b1abf65fdda5ab2d72e6bb77ee8e2c437a9a857bb3a533c7f7ff54

train D/F/L/R/U:
52774eec0941ac843024c9e0040fcac970ca546e241a5893d439e4ac9777ba3c
```

통계·라벨 support 원본:

- [선정 통계](/home/modeep/aaa/sms_server/ai/artifacts/sentence-friendly-v1/selection.json)
- [318개 라벨 support](/home/modeep/aaa/sms_server/ai/artifacts/sentence-friendly-v1/label-support.csv)
- [train 전체 각도 검사](/home/modeep/aaa/sms_server/ai/artifacts/sentence-friendly-v1/train-all-angle-audit.json)
- [기존 모델·데이터·CTC 정확성 확인](/home/modeep/aaa/sms_server/BiLSTM_sentence.md)

이번 검증에서는 현재 vocabulary loader로 CTC ID 1~318을 읽고, 318개 모두 완전 포함 train 문장에서 관측되는지 확인했다. label hash·support·커버리지 수치를 재계산했고 문서의 링크·JSON 예시·기존 CLI 옵션도 검사했다. 모델 코드는 변경하지 않았고 새 학습은 실행하지 않았다.
