# cv_pipeline × MediaPipe × AI Hub 수어 영상 데이터 결합성 검토

작성 기준: 2026-09-27  
검토 범위: `ai/src/cv_pipeline`, MediaPipe, AI Hub 수어 영상 규격

## 브리핑 요약

**현재 상태 그대로는 “문제없이 좋은 성능”을 보장할 수 없다.** 다만 범위를 50개 고립 수어 단어 분류로 제한하고 아래 P0 문제를 해결하면, 데이터와 파이프라인의 결합은 충분히 가능하다.

가장 큰 문제는 다음 네 가지다.

1. AI Hub는 OpenPose 2D 스키마이고 코드는 MediaPipe landmark 인덱스를 기대한다.
2. 현재 15프레임 단일-label BiLSTM은 고립 단어 분류기이며, 문장 번역·연속수어 인식·지문자 문자열 해독기가 아니다.
3. 학습 입력과 실시간 입력의 시간 구간 정의가 다르다. 전체 단어 클립을 15프레임으로 축약해 학습하지만 서비스는 임의의 15프레임 슬라이딩 창을 분류한다.
4. signer 기준 분리만으로는 실사에서 파생된 가상 데이터와 동시 촬영 5시점의 상관관계를 완전히 통제하지 못할 수 있다.

따라서 결론은 **조건부 적합**이다. 50단어 MVP는 가능하지만, 문장·지문자까지 같은 모델로 밀어 넣는 설계는 부적합하다.

## 1. 서로 잘 맞는 부분

| 데이터/요구 | 현재 구현 | 평가 |
|---|---|---|
| 양손 21점씩 | `LEFT_HAND`, `RIGHT_HAND` 각 21점 | 잘 맞음. 단, 손 좌우 convention 검증 필요 |
| 얼굴 비수지 요소 | 눈썹 8 + 입술 12 선택 | MVP에 유용하나 70→20점 의미 매핑 필요 |
| 상체 동작 | 어깨~손가락 pose 12점 | 단어 분류에 유용 |
| 가변 길이 영상 | 15프레임 보간/패딩 | 고립 단어 baseline에는 가능 |
| 결측점 | landmark mask + forward fill | 기본 방어선 존재 |
| 수어자 누수 방지 | signer-disjoint split | 올바른 방향 |
| 대용량 데이터 | NPZ shard + IterableDataset | 적합 |
| 실시간 입력 | 겹치는 window와 ONNX export | 프로토타입 가능 |

MediaPipe는 재학습 대상이 아니라 고정 특징 추출기다. 현재 Google의 Holistic Landmarker 결과도 얼굴·pose·좌·우 손 landmark를 제공하고 비디오/라이브 스트림 실행 모드를 지원한다. 참고: [Holistic Landmarker 결과](https://ai.google.dev/edge/api/mediapipe/python/mp/tasks/vision/HolisticLandmarkerResult), [Holistic Landmarker 실행 모드](https://ai.google.dev/edge/api/mediapipe/python/mp/tasks/vision/HolisticLandmarker)

## 2. P0 - 학습 전 반드시 고칠 문제

### 2.1 OpenPose와 MediaPipe 인덱스는 호환되지 않는다

데이터 문서는 다음 OpenPose 배열을 제공한다.

- pose 25점, 각 점 `(x,y,confidence)`
- left/right hand 각 21점, 각 점 `(x,y,confidence)`
- face 70점, 각 점 `(x,y,confidence)`

반면 `preprocess.py`의 `assemble_74()`는 MediaPipe Face Mesh 인덱스 70, 63, 105, 296, 405 등과 MediaPipe Pose 11~22를 사용한다. OpenPose face 배열은 길이 70이라 70 이상 인덱스가 존재하지 않는다. OpenPose 배열을 그대로 전달하면 얼굴 대부분이 결측 처리되어 학습은 돌아가도 비수지 정보가 사라진다.

**조치:** `aihub_openpose_adapter.py`를 별도로 만들고 OpenPose의 의미상 대응점(눈썹·입술) 20개를 내부 74점 순서로 명시적으로 매핑한다. pose도 BODY_25의 어깨·팔·손목 의미를 MediaPipe 내부 순서로 재배열한다. 손 21점은 양쪽 convention과 mirror 여부를 overlay로 확인한다.

### 2.2 z 좌표 의미가 다르다

AI Hub 값의 세 번째 수는 z가 아니라 confidence다. 현재 내부 배열은 `(x,y,z)`로 해석한다. confidence를 z 자리에 넣으면 공간 형상을 오염시킨다.

**조치:** OpenPose는 `(x/W, y/H, 0)`으로 만들고 confidence는 mask 또는 별도 feature로 보존한다. MediaPipe z와 혼합 학습하려면 우선 공통 2D만 쓰는 ablation을 기준선으로 삼는다.

### 2.3 canonical loader는 실제 AI Hub JSON을 읽지 못한다

`canonical_json.py`는 `{"frames": [{"left_hand": ..., ...}]}` 형태만 읽는다. AI Hub 파일명·프레임별 JSON·`people[0].*_keypoints_2d` 구조를 변환하는 어댑터는 현재 저장소에 없다.

**조치:** 실제 최신 샘플 100개를 기준으로 프레임 정렬, 영상-형태소 JSON 연결, 빈 `people`, 다중 person, 좌표 confidence, 누락 프레임을 처리한다. 파서 단위 테스트와 golden fixture를 추가한다.

### 2.4 학습 clip과 서비스 window의 분포가 다르다

학습은 잘 잘린 단어 전체를 15프레임으로 리샘플링한다. 실시간 세션은 최근 15프레임을 5프레임마다 분류하므로 단어의 앞/뒤 일부와 전이 동작을 자주 보게 된다. 이는 false positive와 반복 gloss의 주요 원인이 된다.

**조치:** 학습 시 다음을 포함한다.

- 완전한 단어뿐 아니라 15/20/30프레임 temporal crop.
- 단어 앞뒤 neutral/transition 프레임.
- `background/unknown` 클래스.
- time stretch, frame drop, 손 landmark dropout.
- 단어 시작/끝 detector 또는 CTC/TCN/Transformer decoder로의 후속 전환.

## 3. P1 - 성능과 재현성을 위해 고칠 문제

### 3.1 15프레임은 지나치게 짧을 수 있다

30 fps 데이터 전체를 15프레임으로 줄이면 반복 횟수, 빠른 손가락 변화, 양손 교차가 손실될 수 있다. 15/30/45프레임 ablation을 수행하고 지연·정확도 곡선으로 결정한다. 서비스 15 fps 기준 30프레임은 2초 window이므로 streaming latency와 함께 평가한다.

### 3.2 얼굴 특징이 너무 거칠다

현재 engineered feature의 눈썹 값은 절대 y 평균이고 눈/코 기준 상대값이 아니다. 머리 기울기나 카메라 위치에 민감하다. 눈썹-눈 거리, 입술 개방도, 입꼬리, head pose를 얼굴 기준으로 정규화하고, 비수지 label이 있는 문장 task에서만 실제 이득을 검증한다.

### 3.3 결측치 처리와 frame mask

한 점만 검출돼도 frame 전체가 유효해진다. 손이 모두 사라졌는데 얼굴 하나만 있으면 학습 가능한 프레임으로 취급된다. 또한 leading miss는 0으로 남고 이후 forward fill만 수행된다.

**조치:** 손별·pose별 group mask를 만들고, 단어 task에서는 최소 한 손과 양 어깨 조건을 둔다. 짧은 gap은 선형 보간, 긴 gap은 mask 유지, leading/trailing gap은 역방향/가장 가까운 값 보간을 검토한다.

### 3.4 split과 synthetic leakage

동일 signer의 5각도는 현재 signer split으로 함께 묶이므로 기본 누수는 막는다. 그러나 실사 동작을 이용해 만든 synthetic sample을 별도 signer로 취급하면 원동작이 train과 test에 걸칠 수 있다.

**조치:** `utterance_group`으로 실사 5시점과 모든 파생본을 묶는 group-disjoint split을 사용한다. synthetic은 우선 train에만 넣고 REAL-only validation/test를 유지한다.

### 3.5 학습 코드의 운영상 빈틈

- best checkpoint가 accuracy 기준이다. macro-F1 또는 제품 비용함수 기준으로 바꿔야 한다.
- test loader와 최종 평가 명령이 없다.
- early stopping, resume optimizer state, distributed training, class weight/sampler, 데이터 통계 보고가 없다.
- fine-tuning은 label map이 완전히 같아야 해 새 클래스 확장이 불가능하다.
- shard의 `feature_version`을 dataset loader가 검증하지 않는다.
- ONNX는 batch만 dynamic이고 시간축은 15로 고정이다. 의도된 고정 규격인지 명시해야 한다.
- `mediapipe`가 dev optional dependency라 운영 추출 환경에서 빠질 수 있다.

## 4. 태스크별 적합성

| 목표 | 현재 파이프라인 | 필요한 변화 |
|---|---|---|
| 50개 고립 단어 분류 | 조건부 적합 | P0 수정, unknown, 시간 crop, signer/group split |
| 300~3,000 고립 단어 분류 | baseline 가능 | 모델 용량·계층적 head·hard negative·class calibration |
| 2,000 문장 ID 분류 | 기술적으로 가능하나 제품 가치 낮음 | 동일 문장 암기일 뿐 자유 문장 번역 아님 |
| 연속 문장에서 gloss 추출 | 부적합 | CTC/sequence decoder, blank, 구간 label |
| 한국어 문장 번역 | 부적합 | gloss recognizer + 한국어 번역 모델 또는 end-to-end seq2seq |
| 지문자/지숫자 문자열 | 부적합 | 손 중심 고해상도 branch + character CTC/decoder |

## 5. 권장 결합 구조

```text
AI Hub OpenPose JSON ──> OpenPose adapter ──┐
                                             ├─> canonical 2D landmarks + masks
웹캠/일부 MP4 ────────> MediaPipe adapter ──┘
                                                        │
                                  공통 좌표 정규화 + 시간 augmentation
                                                        │
                       ┌────────────────────────────────┴───────────────┐
                       │                                                │
                 isolated word classifier                     continuous decoder
                 50→300개 MVP                               CTC/Transformer 후속
                       │                                                │
              unknown/거부 임계값                         gloss sequence→한국어
```

두 extractor를 섞기 전에 같은 영상 500개 정도에서 A/B dataset을 만든다. 손 검출률, 좌표 jitter, left/right swap, 가림 복원, 50단어 test macro-F1을 비교한다. AI Hub 제공 키포인트가 더 안정적이면 학습에는 이를 쓰고, MediaPipe는 서비스 입력에 쓰되 domain adaptation/fine-tuning으로 간극을 줄인다.

## 6. 수용 기준

아래 기준을 사전에 합의하고 모두 통과해야 “좋은 성능”으로 판정한다.

- signer-disjoint REAL test macro-F1 ≥ 0.90 (50단어 MVP의 초기 목표, 실측 후 조정).
- 모든 클래스 recall ≥ 0.80 또는 미달 클래스 원인 보고.
- unknown/background false accept rate ≤ 5%.
- 각도별 macro-F1 편차 ≤ 10%p.
- 팀 웹캠 데이터에서 AI Hub test 대비 하락 ≤ 10%p.
- p95 추론 지연은 목표 기기에서 합의한 실시간 예산 이내.
- 농인 수어자 독립 test와 청인 모사 test를 분리 보고.
- 문장 결과는 단어 accuracy가 아니라 WER/CER/BLEU 등 태스크에 맞는 지표 사용.

이 수치는 보장값이 아니라 go/no-go 목표다. AI Hub 공개 페이지의 기존 WER 수치는 모델·split·task가 다르므로 현재 파이프라인 성능의 약속으로 재사용하면 안 된다.

## 7. 구현 우선순위

1. **P0:** 실제 AI Hub parser와 OpenPose→74점 semantic adapter.
2. **P0:** confidence/mask, 2D 정규화, `feature_version` 분리.
3. **P0:** `utterance_group` split과 누수 검사.
4. **P0:** unknown/background 및 temporal crop.
5. **P1:** 15/30/45프레임 ablation과 MediaPipe/OpenPose A/B.
6. **P1:** test evaluator, macro-F1 checkpoint, confusion/angle/signer report.
7. **P2:** 연속 문장용 CTC/Transformer branch와 지문자 전용 branch.

## 최종 판단

현재 코드는 **대용량 데이터를 shard로 만들고 고립 gloss를 학습하는 골격**으로는 좋다. 그러나 데이터 스키마 어댑터, task 정의, streaming 구간 문제를 해결하지 않은 채 2.63 TB를 넣으면 계산은 진행돼도 제품 성능은 나오지 않을 가능성이 높다. 우선 50단어에서 OpenPose 학습→MediaPipe 실시간 추론의 domain gap을 계량하고, 그 결과가 통과한 뒤 300단어와 연속수어로 확장하는 것이 안전하다.

