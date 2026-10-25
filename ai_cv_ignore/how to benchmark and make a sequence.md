결론은 두 가지입니다.

1. 모델 구조 벤치마크는 파인튜닝 전과 후를 모두 해야 하지만, 목적을 분리해야 합니다.
2. 자연스러운 문장 수어에는 단어 사이의 확실한 “공백”이 항상 존재하지 않으므로, 최종 서비스가 문장 인식을 목표로 한다면 문장 데이터 학습이 별도로 필요합니다.

## 1. 벤치마킹은 언제 해야 하나

### 구조 비교는 파인튜닝 전에

BiLSTM, TCN, ST-GCN의 순수한 구조 성능을 비교하려면 동일한 AI Hub 데이터와 동일한 조건으로 먼저 비교해야 합니다.

```text
동일한 50 gloss
동일한 canonical keypoint
동일한 12/3/3 signer split
동일한 frame 길이
동일한 augmentation
동일한 seed
동일한 학습 epoch와 early stopping
```

이 단계에서는 AI Hub REAL keypoint만 사용합니다.

이유는 모델마다 서로 다른 실제 웹캠 데이터로 파인튜닝하면 성능 차이가 구조 때문인지 파인튜닝 데이터 때문인지 알 수 없기 때문입니다.

### 최종 배포 모델은 파인튜닝 후 다시 비교

AI Hub 성능이 가장 좋은 모델이 MediaPipe나 실제 웹캠에서도 가장 좋다는 보장은 없습니다. 결측 landmark에 강한 모델, 적은 데이터로 적응을 잘하는 모델이 실제 서비스에서 순위가 올라갈 수 있습니다.

따라서 벤치마크를 다음 사다리로 운영하는 것이 좋습니다.

| 단계 | 입력/학습 | 확인하는 것 |
|---|---|---|
| A | AI Hub keypoint 학습·평가 | 모델 자체의 isolated 단어 분류 능력 |
| B | 학습 없이 동일 MP4의 MediaPipe 입력 평가 | extractor domain gap |
| C | 같은 MediaPipe 데이터로 동일 조건 fine-tuning | 모델별 적응 능력 |
| D | 독립 농인 사용자 웹캠 평가 | 실제 배포 모델 결정 |
| E | 연속 영상 평가 | transition, unknown, 중복 출력, 단어 경계 |

따라서 최종 선택은 D/E 이후에 하지만, 구조 연구 결과는 A와 C를 모두 기록해야 합니다.

예를 들면:

```text
모델       AI Hub F1    MediaPipe zero-shot    fine-tuned F1    streaming FAR
BiLSTM       0.93              0.71                 0.86              4.2%
TCN          0.91              0.75                 0.88              2.9%
ST-GCN       0.94              0.68                 0.85              5.1%
```

이 경우 AI Hub에서는 ST-GCN이 가장 높지만 실제 배포는 TCN이 더 적합할 수 있습니다.

파인튜닝 비교에서도 각 모델에 동일한 사람, 영상 수, epoch, learning rate 탐색 횟수를 부여해야 합니다. test signer 데이터로 파인튜닝하거나 threshold를 조정하면 안 됩니다.

## 2. 단어 인식과 문장 인식은 다른 태스크인가

네. 명확히 다른 태스크입니다.

### 고립 단어 인식

입력 구간에 정확히 단어 하나가 있다고 가정합니다.

```text
영상 한 구간 → gloss 하나
```

예:

```text
[구급차 동작만 담긴 영상] → 구급차
```

현재 BiLSTM 분류기가 이 태스크입니다.

평가 지표:

```text
accuracy
macro-F1
class recall
unknown false accept rate
```

### 연속수어 인식

시작과 끝이 지정되지 않은 긴 영상에서 gloss 열을 출력합니다.

```text
긴 수어 영상 → [나, 숨차다, 구급차, 제발]
```

평가 지표는 주로 다음과 같습니다.

```text
gloss WER
substitution
insertion
deletion
boundary/latency
```

연속수어 인식은 미리 잘린 단어를 분류하는 것보다 어렵고, 일반적으로 시간 경계가 없는 영상과 gloss sequence를 정렬해야 합니다. 대표적인 CSLR 연구도 isolated classification과 continuous recognition을 별도 문제로 정의하며 CTC나 반복적인 시간 정렬을 사용합니다. [CVPR 연속수어 인식 연구](https://openaccess.thecvf.com/content_cvpr_2017/papers/Cui_Recurrent_Convolutional_Neural_CVPR_2017_paper.pdf), [ICCV 2023 CSLR 연구](https://openaccess.thecvf.com/content/ICCV2023/papers/Wei_Improving_Continuous_Sign_Language_Recognition_with_Cross-Lingual_Signs_ICCV_2023_paper.pdf)

## 3. 실제 수어에서 단어 사이에 공백이 있는가

가끔 경계 단서는 있지만, 한국어 글자의 띄어쓰기처럼 모든 단어 사이에 명확한 공백이 존재하지는 않습니다.

관찰 가능한 경계 단서에는 다음이 있습니다.

- 손의 짧은 정지 또는 hold
- 움직임 속도 감소
- 마지막 수어의 길어짐
- 손 위치의 재배치
- 머리 끄덕임
- 눈 깜빡임
- 얼굴 표정 변화
- 몸 방향 변화
- 문장·구 단위의 pause

한국수어 연구에서도 pause, 마지막 수어의 길어짐, hold, 비수지 신호의 시작 등이 운율적 경계 단서로 관찰됐습니다. 다만 이는 주로 구·문장 경계 단서이며 모든 단어마다 나타나는 의무적인 구분자는 아닙니다. [한국수어의 경계와 비수지 신호 연구](https://pmc.ncbi.nlm.nih.gov/articles/PMC12616375/)

연속수어에서는 다음 현상도 생깁니다.

- 앞 단어의 종료 자세가 다음 단어 시작 자세로 바로 이어짐
- 이동 동작이 두 단어 사이에 새로 삽입됨
- 앞뒤 단어 영향으로 손 모양이나 위치가 변함
- hold가 생략됨
- 양손이 서로 다른 시점에 다음 단어로 넘어감
- 얼굴 표정이 여러 단어에 걸쳐 유지됨

이를 coarticulation, movement epenthesis, hold deletion, assimilation 등으로 설명합니다. 그래서 단어별 경계를 사람이 봐도 항상 프레임 하나로 정확히 자르기 어렵습니다. 최근 경계 검출 연구도 isolated 형태와 연속 문장 속 같은 수어가 조금 다를 수 있어 두 종류의 데이터를 함께 사용합니다. [연속수어 경계 검출 연구](https://www.sign-lang.uni-hamburg.de/lrec/pub/26014.html)

## 4. 단어 모델만으로 문장을 읽을 수 있는가

단어 모델에 sliding window를 붙이면 제한적인 실험은 가능하지만 자연스러운 문장 인식기로 보기는 어렵습니다.

예를 들어 실제 입력이:

```text
[나] → 전이 → [숨차다] → 전이 → [구급차]
```

이면 isolated 모델은 다음처럼 출력할 수 있습니다.

```text
나 → 나 → 모르다 → 팔 → 숨차다 → 답답 → 구급차 → 구급차
```

원인은 다음과 같습니다.

- 부분 단어를 완성된 단어로 분류
- 단어 사이 전이를 다른 단어로 오인식
- 같은 단어를 여러 window에서 중복 출력
- 긴 단어가 여러 단어로 분할
- 짧은 단어가 window 안에서 사라짐

따라서 confidence threshold와 중복 제거만으로 해결하기 어렵습니다.

## 5. 문장 데이터를 학습해야 하나

최종 목표가 “농인이 자연스럽게 수어 문장을 표현하면 시스템이 읽는 것”이라면 필요합니다.

다만 문장 2,000개를 2,000개의 class로 학습하면 안 됩니다.

잘못된 방식:

```text
문장 영상 → 문장 ID 137
```

이 방법은 학습한 문장만 암기하고 처음 보는 단어 조합을 처리하지 못합니다.

권장 방식:

```text
문장 영상
  → temporal encoder
  → CTC/RNN-T/sequence decoder
  → gloss sequence
  → 한국어 문장 생성
```

예:

```text
연속 영상 → [나, 숨차다, 구급차, 제발]
          → "숨이 차요. 구급차를 불러 주세요."
```

수어의 어순과 문법은 한국어 문장 구조와 동일하다고 가정하면 안 되므로, gloss 인식과 한국어 생성도 개념적으로 분리하는 편이 안전합니다.

## 6. 이 프로젝트에 맞는 권장 로드맵

### M1: 50개 고립 단어

현재 진행 중인 단계입니다.

```text
입력: 잘린 단어 하나
출력: 50 gloss + unknown
모델: BiLSTM/TCN/ST-GCN
```

목적:

- AI Hub parser 검증
- MediaPipe 호환성 검증
- signer-independent 성능 확인
- 응급 단어의 시각적 혼동 분석

이 단계는 반드시 필요합니다. 이후 연속수어 모델의 encoder 초기값과 단어 특징 학습에 재사용할 수 있습니다.

### M1.5: 제한된 word spotting

자연스러운 문장 전체를 번역하기 전 중간 단계입니다.

```text
긴 영상 속에서 50개 target 단어가 등장했는지 검출
```

예:

```text
연속 수어 → 구급차 검출, 숨차다 검출
```

필요한 것:

- background/blank
- transition sample
- 부분 단어 negative
- temporal smoothing
- 중복 억제
- boundary 또는 event detection
- 분당 false activation 평가

응급 상황에서는 전체 문장을 완벽하게 번역하지 못해도 `숨차다`, `중독`, `임신`, `구급차` 같은 핵심 단어 spotting이 유용할 수 있습니다.

### M2: 제한된 연속수어

50개 vocabulary로 구성된 짧은 응급 문장을 별도로 촬영합니다.

```text
50 gloss
× 실제 응급 표현 조합
× 여러 농인 수어자
× 다양한 연결 순서
```

모델:

```text
temporal encoder + CTC
```

평가:

```text
gloss WER
insertion/deletion/substitution
```

AI Hub 문장 중 현재 50개 gloss로 충분히 설명 가능한 문장을 선별할 수도 있지만, 데이터 도메인이 길찾기·교통·주소 중심이므로 실제 응급 문장은 별도로 수집해야 할 가능성이 큽니다.

### M3: gloss-to-Korean

연속 gloss 인식이 안정된 뒤 한국어 문장 생성기를 붙입니다.

```text
영상 → gloss sequence → 한국어
```

영상 인식 실패와 한국어 생성 실패를 구분해서 평가해야 합니다.

## 실무적 결정

현재는 다음처럼 진행하는 것이 가장 합리적입니다.

```text
1. 50개 isolated 모델을 먼저 완성
2. BiLSTM/TCN/ST-GCN을 AI Hub 조건에서 비교
3. 상위 모델을 동일한 MediaPipe 데이터로 fine-tuning
4. 실제 웹캠 isolated 평가
5. transition/background를 넣어 50개 word spotting
6. 짧은 응급 문장 데이터를 수집
7. CTC 기반 continuous 모델 학습
```

최종 배포 모델은 파인튜닝 후 결정하지만, 파인튜닝 전 벤치마크도 반드시 남겨야 합니다. 그리고 농인이 한 번에 단어 하나씩 버튼을 눌러 표현하는 UX라면 isolated 모델만으로 MVP가 가능하지만, 자연스러운 수어 대화를 목표로 한다면 문장 단위의 연속수어 학습은 선택이 아니라 별도 필수 단계입니다.