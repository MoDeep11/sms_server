# 최종 CV 벤치마크 — 15fps·confidence·질문 판별

## 2026-11-18 native 15fps 연동 자산

현재 기본 모델은 **TCN seed 123**이며 직접 15fps 입력을 사용한다. 문장 모델의 지원 어휘는 50글로스다. 3개 seed의 세 구조 기준선과 두 추출기 공동 학습 TCN을 동일 REAL17에서 비교하고, REAL08 다중 글로스 WER·전체 WER의 3seed 평균으로 구성을 선정한 뒤 해당 구성 안의 최저 WER seed를 선택했다. REAL17은 기존 seed42 공개 평가와 같은 Test를 재사용한다.

선정 체크포인트의 MediaPipe REAL17 3,015편 문장 완전 일치율은 **97.94%**, WER은 **0.62%**다. 최대 6epoch·단일 독립 촬영자 범위의 결과다. [패키지 실행 안내](ai/sign_recognition/README.md) · [3seed CSV](ai/sign_recognition/results/benchmark.csv) · [선정 및 해시](ai/sign_recognition/results/selection.json)

가중치는 [별도 Release](https://github.com/MoDeep11/sms_server/releases/tag/native15-handoff-20261118-cd4e27b2c00b)의 best.pt를 ai/sign_recognition/checkpoints/best.pt에 둔다. 매칭된 inference_profile.json과 vocabulary.json은 저장소와 Release에 함께 제공한다. 모델·전처리는 기존 cv_pipeline을 재사용하며 ai/sign_recognition 아래에 학습·평가·Landmark 추론 진입점을 제공한다.

```bash
python -m pip install -e './ai[service,experiments]'
python -m cv_pipeline.cv_service --bind 127.0.0.1:50051 --device cpu
```

공통 CV proto에 CALIBRATED_NATIVE15=7을 추가했다. backend는 최신 contracts/proto/cv/v1/cv_service.proto로 클라이언트를 다시 생성하고 이 보정 상태를 정상 결과로 처리한다. 기존 enum 숫자와 요청·응답 필드는 보존했다. Native 입력의 model_frames와 input_frames는 같고 model_timebase_fps=15다. glosses는 순서 있는 문자열 배열이며 confidence와 is_question은 optional 계약을 따른다.

실제 Landmark 및 MP4→JPEG→gRPC→MediaPipe→FLUSH 경로, 질문 비활성·preview를 검사했다. [검증 기록](ai/sign_recognition/results/verification.json)에 실행 범위를 기록한다. backend·LLM·TTS의 실제 배포 환경 전체 경로와 자연 카메라 일반화는 팀 연동 단계에서 확인한다.

| 구성 | Seed 수 | 문장 완전 일치율 평균 ± SD | WER 평균 ± SD | Macro-F1 평균 ± SD |
|---|---:|---:|---:|---:|
| bilstm-mediapipe-sentence | 3 | 96.53% ± 1.13pp | 1.11% ± 0.40pp | 98.67% ± 0.58pp |
| stgcn-mediapipe-sentence | 3 | 46.40% ± 11.14pp | 17.61% ± 3.69pp | 73.86% ± 4.70pp |
| tcn-md-joint-all | 3 | 97.80% ± 0.34pp | 0.69% ± 0.10pp | 99.18% ± 0.21pp |
| tcn-mediapipe-sentence | 3 | 96.51% ± 1.64pp | 1.07% ± 0.50pp | 98.73% ± 0.79pp |

## 이전 배포 벤치마크 기록

모델 비교 완료: **2026-10-28 19:42 KST**. 진행 현황 갱신: **2026-10-28**. 기준 실험: `ai/artifacts/cv15-final-v2`. 기계 판독 근거는 [최종 evidence](ai/config/cv15-final-evidence.json), 현재 구현은 [CV 인수인계](cv_ai.md), 실행 검사는 [서비스 검증 기록](ai/config/cv-service-verification.json)을 따른다. 과거 자료는 로컬 `cv_ai_ignore/`에 통합 보관하며 Git에서 제외한다.

## 0. 현재 진행사항과 평가 범위

| 항목 | 현재 상태 | 근거와 범위 |
|---|---|---|
| 세 모델 학습 | BiLSTM·TCN·ST-GCN 각3seed 완료 | 기존 GPU checkpoint9개 사용. API 연결을 위해 gloss 모델 전체를 다시 학습하지 않음 |
| 공통 인식 품질 비교 | 약30fps·직접15fps·15→30 복원 비교 완료 | 동일 corpus/split의 OpenPose 키포인트 평가. 직접15fps와 보간 경로의 점수를 구분 |
| GPU 속도·모델 크기 | 비교 완료 | TITAN Xp 단일 요청, 독립27process/raw39,987건. 서비스 전체 지연과 구분 |
| 배포 모델 | TCN seed42 사용 | 사용자 선택. 배포 seed42와3seed 평균의 정확도 순위 차이를 아래에 명시 |
| confidence·질문 모델 | OpenPose 보정·개발·Test 평가 완료 | MediaPipe에도 추정 confidence 반환. 질문 Test F1=45.45% |
| CV 내부 서비스 | JPEG→MediaPipe→TCN→Protobuf 구현·실행 확인 | 회귀 204개, 한 MP4의 일반/질문 비활성 경로와 prefix preview 확인 |
| MediaPipe 정량 평가 | 전체 정확도·확률 보정 평가 미실시 | 사용자(CV 담당)의 단순 후속 고려사항. 현재 confidence 반환·연동을 차단하지 않음 |
| 외부 전체 통역 연동 | CV 외부 담당 범위 | STOMP 공통 봉투·DB ACK·LLM/TTS·첫 음성 재생까지의 검증은 이번 CV 결과에 포함하지 않음 |

서비스 실행 예제는 92개 관측 프레임을 183개 모델 프레임으로 처리해 `여기/명동/지하철`, confidence 약 0.99313, `is_question=false`를 반환했다. 이 숫자는 **한 영상에서의 출력 예제**이며 MediaPipe 정답 확률 검증·새 인식 정확도·p95 벤치마크가 아니다. 기존 품질/속도 표의 수치는 변경하지 않았다.

### 현재 해석의 한계

- **데이터 일반화:** Test 수행자는2명이고 Test1,187개 중1,186개 정답 gloss 배열이 Train에도 있다. 수행자 분리 결과이며 새로운 문장 조합·자연 대화·실제 사용자 일반화를 보장하지 않는다. 원본 MP4 전량 내용/hash 중복 감사도 별도다.
- **시간축·실시간성:** 15fps의 누락 시각 정보를 보간으로 새로 얻은 것은 아니다. 현재 TCN은 noncausal 전체 문장 CTC이며 FLUSH 뒤 확정한다. prefix preview는 변경 가능하고 causal 인식 성능을 평가한 결과가 아니다.
- **confidence:** OpenPose에서 보정한 점수를 MediaPipe에 전이해 반환한다. `TRANSFERRED_OPENPOSE15_UNVALIDATED`는 정보이고 이 상태만으로 결과를 막지 않는다. 정량 검증은 사용자(CV 담당)의 단순 고려사항이며 기존 QA·저신뢰 threshold는 유지한다.
- **질문:** Test 질문31개 중15개를 찾고16개를 놓쳤으며 비질문20개를 질문으로 오인했다. 전체 질문279개 중277개가 단일 gloss라 자연스러운 다중 gloss 의문문 판별 근거가 부족하다.
- **배포 성능:** GPU 표에는 JPEG·MediaPipe·큐 대기·네트워크·LLM/TTS가 모두 포함되지 않는다. 실제 웹캠/사용자 노트북·새 서비스의 GPU 부하·다중 사용자 p95·전체3초 목표는 별도 실측 대상이다.
- **입력 강건성:** QA는 완전한 no_sign/OOV 거절기가 아니다. 가림·조명·긴 촬영 공백·새 문장·개인 표정 calibration의 성능을 완료된 것으로 보고하지 않는다.

## 1. 최종 선택과 완료 범위

**배포 기본 모델은 TCN seed42**다. 정확도를 우선한다는 사용자 요청에 따라 완료된 결과 검토 후 변경했다. [배포 설정](ai/config/cv-deployment.json)을 문서와 데모 패키지 생성에 함께 적용한다. 가중치·보정기·판정 threshold는 변경하지 않았다.

배포 대상 seed42의 전체 Test 문장 완전 일치율은 TCN 97.64%, BiLSTM 96.97%이고, 기존 검토 threshold를 통과한 문장 정확도는 TCN 99.45%, BiLSTM 98.34%다. 단, 수락 비율은 각각 76.58%, 96.38%로 다르므로 같은 처리 비율에서의 우열을 뜻하지 않는다. TCN은 오역 억제를 우선하되 검토 요청이 늘어나는 선택이다. 이 수락률·정확도는 OpenPose 평가 범위에 한정된다.

반면 **3seed 평균 multi F1·WER·문장 완전 일치는 BiLSTM이 더 좋다.** 개발 multi WER 평균은 BiLSTM0.002936, TCN0.003800, ST-GCN0.119171이었으며, 원래 개발 기준의 선택은 BiLSTM이었다. 이 실험 선택과 동결 기록은 보존한다. TCN을 모든 정확도 지표의 1위로 해석하지 않는다. 현재 배포 변경은 Test 결과가 공개된 뒤의 사용자 결정이므로, TCN을 개발 데이터만으로 최종 선택했거나 Test가 선택에 전혀 관여하지 않았다고 주장하지 않는다. 새 독립 평가가 필요하다.

최종 CV 처리 p95의 BiLSTM-TCN 차이는 약 7.83ms다. 속도와 크기는 부가 이점이며 정확도 우선 선택의 주된 근거로 삼지 않는다. 전체 3초 달성이나 모델 간 통계적 유의성을 주장하지 않는다.

최종 경로는 **OpenPose15fps 관측 → 좌표 보간으로 기존 모델의30fps 시간축 복원 → 문장 CTC+신뢰도 보정 / 별도 질문 판별기 → CV Result**다. 세 gloss 모델의 기존 GPU 가중치를 그대로 사용했으며 전체 재학습은 하지 않았다. 질문 분류기와 신뢰도 보정기만 별도로 학습했다.

15fps를 직접 넣으면 개발 평가에서 gloss 누락이 늘었다. 이를 보고 시간축 복원을 추가했으며, 이는 기존15fps 관측 사이의 보간이다. 삭제된 원본 프레임이나 새로운 시각 정보를 복구한 것이 아니다. 아래 표에서 **직접15fps와15fps입력/복원30fps를 분리**한다. 얼굴 질문 분기는 보간 전15fps 특징을 사용한다.

**MediaPipe 재추출·웹 일반화·LLM/TTS 전체3초 응답은 이번 평가 범위에 포함하지 않는다.** 카메라/영상 입출력 코드는15fps·PTS/도착시간·canonical 매핑에 맞게 수정했지만, MediaPipe에도 기존 보정기의 추정값을 반환하되 검증 상태를 분리해 표시한다.

## 2. 데이터와 누출 방지

- 공통 Train/Validation/Test=8,262/1,181/1,187문장. Test multi=1,099문장. Train 수행자14명, val REAL06/08, test REAL17/18이다.
- 질문 정답은 사용자가 확인한 정책을 적용했다. 의문형 표시가 있으면 문장 전체 질문, 없거나 비어 있으면 비질문이다. [라벨 계약](ai/config/question-label-contract-20261028.json)의 annotation/label hash를 검증했다.
- 질문 양성은 train216/val32/test31개다. 전체279개 중277개는 단일 gloss, 다중 gloss는2개다. Test 질문31개는 모두 단일 gloss다.
- 질문 분류기는 Train만 학습한다. **REAL06은 confidence/질문 점수 보정**, **REAL08은 후보/threshold/원래 실험 기본 모델 선택**에 사용했다. profile hash를 동결한 후 Test를 평가했다. 이후 배포 기본값 변경은 위 별도 설정에 기록했다.
- 기존 gloss checkpoint는 과거 val 전체로 선택한 자산이고 Test 관측 이력도 있다. 이번 작업을 새 독립 미관측 test나 전체 실험의 최초 사전등록으로 주장하지 않는다. 개발 확장 이력은 protocol에 남겼다.
- Train/Test 수행자·sample ID·촬영 단위 ID·원천 경로는 겹치지 않는다. 이는 manifest 식별자 감사이며 원본 MP4 전체의 hash/영상 내용을 전량 대조한 것은 아니다. Test1,187개 중1,186개의 정답 gloss 배열은 Train에도 있다. 익숙한 문장 구성의 새 수행자 평가이며 새 조합 일반화는 제한적이다.
- 원천 QA 실패 `NIA_SL_SEN0734_REAL17_F`는 기존 정책대로 빈 gloss 예측으로 분모에 포함했다. 유효 특징/질문 출력은1,186개이며 QA 거부는1개다.

## 3. 세 모델의30fps와15fps 인식 품질

각 품질은 seeds42/123/2026의 평균±표본 표준편차다. % 표기의 ±는 %p다. Macro F1은 Levenshtein 정렬 후 reference support가 있는 gloss의 corpus F1 평균이다. WER=(대치+삭제+삽입)/정답 토큰 수이며 낮을수록 좋다. 완전 일치는 gloss 배열 내용과 순서가 모두 같은 문장 비율이다.

| 모델 | 입력/모델 시간축 | Multi Macro F1 % ↑ | WER % ↓ | 문장 완전 일치 % ↑ |
|---|---|---:|---:|---:|
| BiLSTM | 원래 약30fps / 원래 시간축 | 99.3123 ± 0.3087 | 0.7475 ± 0.2625 | 97.6342 ± 0.8340 |
| BiLSTM | 15fps / 직접15fps | 94.9212 ± 1.2944 | 5.2325 ± 1.6111 | 83.2878 ± 4.6755 |
| BiLSTM | 15fps / 보간 복원30fps | 99.2931 ± 0.2718 | 0.7562 ± 0.2086 | 97.6039 ± 0.6391 |
| TCN | 원래 약30fps / 원래 시간축 | 99.2677 ± 0.1324 | 1.0952 ± 0.4196 | 96.4816 ± 1.3259 |
| TCN | 15fps / 직접15fps | 69.8352 ± 8.4326 | 26.2929 ± 5.4597 | 34.7589 ± 9.3775 |
| TCN | 15fps / 보간 복원30fps | 99.1851 ± 0.1210 | 1.1734 ± 0.4308 | 96.2997 ± 1.4165 |
| ST-GCN | 원래 약30fps / 원래 시간축 | 87.3183 ± 3.6161 | 9.9522 ± 2.2312 | 68.1832 ± 7.5717 |
| ST-GCN | 15fps / 직접15fps | 50.6574 ± 3.9325 | 45.8583 ± 2.4290 | 11.2830 ± 1.8934 |
| ST-GCN | 15fps / 보간 복원30fps | 86.2848 ± 4.1959 | 10.5346 ± 2.4939 | 66.6060 ± 8.5237 |

직접15fps는 기존 가중치의 입력 시간축을 바꾼 결과다. 최종 선택 경로의 높은 점수를 직접15fps 모델의 결과로 바꿔 말하지 않는다. 약30fps 원본 실험은 로컬 보관 `cv_ai_ignore/docs/pre-cv15/bench_mark_final.md`에 있다.

## 4. GPU 지연과 Model Size

동일 물리 GPU1 TITAN Xp, Torch2.9.1+cu126, eager FP32, batch1·동시 요청1·CPU intra4/inter1이다. 길이별 warmup20/측정100 및 실제 validation1,181개를 사용했고, 각 모델/구간마다 독립3 process를 순차 실행했다. 표는 process별 p50/p95의 중앙값이다. 같은 입력의 model-only 실행 직후 recognition을 재는 기존 순서 문제를 피했다.

| 모델 seed42 | 직접15fps gloss p50/p95 ms | 15→30 복원+gloss p50/p95 ms | 15→30 복원+CTC점수/보정/질문 p50/p95 ms |
|---|---:|---:|---:|
| BiLSTM | 4.566 / 6.109 | 9.029 / 12.305 | 17.753 / 21.478 |
| TCN | 2.235 / 2.320 | 2.926 / 3.168 | 11.760 / 13.643 |
| ST-GCN | 4.886 / 6.606 | 9.599 / 13.349 | 18.364 / 22.448 |

복원+gloss에는 보간/특징 재계산·CPU→GPU 전송·forward·decode가 포함된다. 마지막 열에는 CTC 발생 점수·문장/토큰 보정·얼굴 특징·질문 판별도 포함된다. RAM에 준비된 특징 이후의 처리이며 파일 읽기·모델 로드·영상 decode·MediaPipe·서비스 QA 어댑터/네트워크·LLM/TTS·브라우저 재생을 포함한 E2E가 아니다. CPU 전용 코어 격리나 고정 GPU 클럭은 적용하지 않았다.

| 모델 seed42 | 활성 파라미터 | FP32 TorchScript MiB | 모델별 보정/질문 profile KiB |
|---|---:|---:|---:|
| BiLSTM | 3,084,757 | 11.794 | 39.62 |
| TCN | 2,501,845 | 9.594 | 39.62 |
| ST-GCN | 354,133 | 1.418 | 39.62 |

Model Size는 같은 FP32 TorchScript 자체를 비교하고 auxiliary JSON을 별도 열로 표시했다. 공통 Python runtime·Torch/CUDA 설치·RAM/VRAM·optimizer는 이 열에서 제외한다. 노트북 패키지는 원본 eager checkpoint를 포함하므로 이 TorchScript 크기와 다르다. 실제 전달 파일의 bytes/hash는 `model-manifest.json`에 기록한다.

## 5. Confidence 보정 결과

CTC greedy의 non-blank 발생별 점수와 배열의 CTC log probability 등을 계산한다. 같은 gloss가 blank를 사이에 두고 반복되면 서로 다른 발생으로 보존한다. blank 프레임 점수를 평균해 문장 정답 확률로 쓰지 않는다.

- 토큰 보정 target은 편집 정렬된 각 예측 발생의 정답/오답이다. 삭제된 gloss는 출력 발생이 없으므로 토큰 점수만으로 잡을 수 없다.
- 문장 보정 target은 전체 배열 완전 일치다. `confidence`와 `sentence_confidence`는 같은 값이며 `confidence_scope=sentence_exact_match`다.
- 모델/seed별로 REAL06에서 표준화 로지스틱 보정기를 학습했다. REAL08에서 수락 비율80% 이상 조건의 수락 문장 정확도를 기준으로 review threshold를 선택하고 동결했다.

아래는 seed42의 유효 Test 입력 기준이며, 수락 비율은 QA 거부를 포함한 전체 요청 기준이다. Brier/ECE는 낮을수록 좋다. Test 숫자를 보고 보정이나 threshold를 바꾸지 않았다.

| 모델 seed42 | 문장 Brier 원점수→보정 | 문장 ECE10 원점수→보정 | 토큰 Brier 원점수→보정 | 수락 비율/수락 문장 완전 일치율 % |
|---|---:|---:|---:|---:|
| BiLSTM | 0.02510 → 0.02440 | 0.02015 → 0.00990 | 0.01078 → 0.00552 | 96.38 / 98.34 |
| TCN | 0.02018 → 0.01968 | 0.01959 → 0.01148 | 0.00477 → 0.00355 | 76.58 / 99.45 |
| ST-GCN | 0.18463 → 0.13641 | 0.18346 → 0.03762 | 0.04498 → 0.04287 | 86.86 / 82.83 |

보정 전후 값이 모든 모델·모든 지표에서 개선된다고 보장하지 않는다. 보정값은 이 OpenPose15fps/시간축복원/decoder/가중치 조합에 묶인 점추정이다. 다른 수행자·카메라·MediaPipe에 대한 정답 확률 보장은 없다. 보정기 부재·출처 불명·입력 거부에서는 계산 불가 값을 null로 구분한다. MediaPipe는 사용자 요청으로 기존 보정기의 추정값을 반환하고 전이/미검증 상태를 표시한다. 저신뢰 때문에 토큰을 삭제하거나 LLM으로 추측해 채우지 않는다.

### 배포 TCN의 confidence 해석

`confidence=0.99`는 해당 평가 조건에서 **전체 gloss 배열이 내용과 순서까지 맞을 가능성**에 대한 추정이다. 수어 의미가 99% 전달됐다는 비율이나 모든 사용자에게 보장되는 정확도가 아니다. 단어 평균을 문장 확률로 쓰지 않으며, 질문 여부의 확률도 아니다. 단어 점수가 높아도 gloss 누락이나 배열 순서 오류로 문장이 틀릴 수 있다.

CTC에서 blank를 제외한 각 출력 발생의 log 점수·최저 점수·1/2위 점수 차이·발생 길이·입력 길이·출력 개수를 토큰 보정기에 넣는다. 문장 보정기는 토큰 점수 요약·최저 점수·출력/입력 길이·blank 비율·entropy·예측 배열의 CTC log probability·관측 프레임 비율을 사용한다. REAL06의 정답과 비교해 로지스틱 보정기를 학습하며 실제 추론에는 정답을 전달하지 않는다. 보정은 출력 gloss를 고치거나 재학습하지 않고 점수 해석을 조정한다.

TCN seed42의 문장 Brier는 0.02018→0.01968, ECE10은 0.01959→0.01148이다. ECE10은 10개 확률 구간의 평균 예측값과 실제 정답률 차이를 표본 수로 가중한 값이며, 1.15%p의 구간 평균 오차가 개별 문장의 ±1.15%p 오차 보장은 아니다. 토큰 Brier는 0.00477→0.00355, ECE10은 0.01388→0.00225다. 문장 보정의 Brier 개선은 작고, 문장 ROC-AUC는 0.9067→0.8538로 낮아졌으므로 오답을 점수순으로 찾는 능력까지 개선됐다고 주장하지 않는다.

기존 REAL08 기준 threshold는 0.99다. OpenPose Test 전체 1,187건 중 909건이 수락되고 그중 904건이 완전 일치했다. 즉 수락 정확도 99.45%이며 5건은 threshold를 통과해도 틀렸다. 나머지 278건은 threshold 미달 또는 QA 실패다. 현재 runtime은 저신뢰를 `needs_review`로 표시하고 gloss를 함께 반환한다. 이 상태를 실제 통역 확정/음성 출력에서 어떻게 처리할지는 호출하는 서비스가 적용해야 한다. 이번 변경이 이를 자동 차단하는 backend 정책을 추가한 것은 아니다.

`question_confidence`는 별도 질문 양성 확률이다. 현재 질문 threshold는 0.197430이므로 0.22여도 `is_question=true`가 될 수 있다. 이는 질문 F1 기준 개발 선택이며 고신뢰 질문 판정을 뜻하지 않는다. MediaPipe 카메라/영상에도 기존 OpenPose 보정기의 문장·토큰 confidence와 유효한 질문 점수를 반환한다. 검증 상태는 `transferred_openpose15_unvalidated`이며 이 미검증 여부만으로 응답을 차단하지 않는다. 담당은 사용자(CV)이고 단순 후속 고려사항으로 로컬 보관 `cv_ai_ignore/implementation_problem.md`에 기록했다.

## 6. 학습형 is_question 결과

선택: **logistic-C0.01**, threshold=0.197430. 절대 얼굴 형상과 시간 구간 간 상대 변화 특징을 개발 데이터에서 비교했다. 눈 중심/눈 간 거리 기준 얼굴 국소 좌표를 사용하고3개 시간 구간의 통계·변화량을 요약한다. 상대 변화의 첫 구간은 실제 무표정이라고 가정하지 않는다. 문장 ID·수행자 ID·정답 tag·gloss 배열·문장 길이를 분류기 입력으로 쓰지 않았다.

후보는 정규화 로지스틱 회귀, 얕은 결정트리, 랜덤포레스트다. tree 분기는 train에서 자동 학습했으며 수동 눈썹 threshold를 작성하지 않았다. 질문 점수 보정은 REAL06, 모델·판정 threshold 선택은 REAL08의 질문 F1→낮은 오탐률 순으로 수행했다.

| 구분 | 유효/전체 표본 | 질문 수 | Precision | Recall | 질문 F1 | 비질문 오탐률 | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| 개발 REAL08 | 600/600 | 16 | 0.2727 | 0.3750 | 0.3158 | 0.0274 | 0.1903 |
| Test REAL17/18 | 1186/1187 | 31 | 0.4286 | 0.4839 | 0.4545 | 0.0173 | 0.3829 |

Test confusion: TP=15, FP=20, FN=16, TN=1135, 판별 불가=1개. 항상 비질문이라고 해도 전체 accuracy는약97.4%이므로 이를 단독 성능 지표로 삼지 않았다. AP는 average precision이며 양성 precision-recall 성능을 요약한다.

**질문 인식 성능은 제한적이다. 현재 데이터를 이용한 기능 구현·평가를 완료했지만, 자연 문장 질문을 안정적으로 판별하는 완성된 문법 모델로 주장하지 않는다.** 얼굴 관측이 부족하면 `is_question=null`이다. `question_confidence`는 gloss confidence와 다른 target이며 별도 필드다. 얼굴의 기하 변화와 질문 의도 사이의 일반화는 추가 검증 대상이다.

## 7. 최종 runtime과 남는 한계

`SentenceSession`은 기존 시작/종료·전체 문장 CTC를 유지한다. 최신 profile을 지정하면15fps 입력/복원 정책, 단어·문장 confidence, 별도 질문 모델, QA/검토 상태를 통합한다. `glosses`와 기존 `predicted_glosses`를 함께 제공한다. `ctc_emission_span`은 모델 시간축의 발생 범위이고 물리적 단어 경계가 아니다. 보간 경로의 시간축은30fps이며 첫 제공 샘플 기준 emission 시간을 별도 표시한다.

MediaPipe 경로는15fps 목표, PTS 우선/불가 시 FPS 추정, 실제 도착시간 보존, pose visibility mask, 좌우/바깥 입술 순서를 맞춘 version2 매핑을 적용했다. 이 코드 수정은 MediaPipe 정확도 검증을 대신하지 않는다. 사용자 요청으로 MediaPipe 입력에도 기존 보정기의 confidence 추정값을 반환하며 `calibration_status=transferred_openpose15_unvalidated`, `question_status=experimental_domain_transfer`를 표시한다. 검증 여부는 정보이며 정상 결과를 막는 조건으로 사용하지 않는다. 입력 QA와 기존 confidence threshold 처리는 유지한다.

3초 목표의 잠정 경계는 종료 버튼→첫 통역 음성 재생이다. 위 GPU 수치로 달성을 선언하지 않는다. MediaPipe/영상 처리·LLM·TTS·대기·전송을 포함한 실측, no_sign/OOV·조작 동작·긴 문장·새 문장 조합의 거절/강건성 평가는 후속 과제다. 현재 QA는 완전한 비수어 탐지기나 문법 판별기가 아니다.

## 8. 재현과 보존

- [최종 검증 결과](ai/config/cv15-final-verification.json): 회귀176개, 특징10,629개 hash/시간/차분, 동결 profile9개,27개 latency process의 raw39,987건 hash와 p50/p95 재계산을 확인했다. 질문 runtime은 유효 Test1,186개에서 평가용 특징과 동일 점수/판정을 반환했다.
- 독립 노트북 패키지에서3개 모델의 일반/질문 예제6개와 실제 MP4 한 개의 MediaPipe 처리 경로를 확인했다. MP4 한 개의 실행 성공은 정확도 벤치마크가 아니다. 물리 웹캠/GUI와 사용자의 실제 노트북 환경은 직접 시험하지 않았다.
- 유지 코드: `ai/src/cv_pipeline/cv_result.py`, `sentence_session.py`, `extract_mediapipe.py`, `preprocess.py`.
- 실험: `ai/scripts/run_cv15_campaign.py`, `run_cv15_final.py`. 학습 의존성은 `ai[experiments]`의 scikit-learn1.7.2이며 노트북 runtime에는 필요하지 않다.
- 원시 특징·예측·각 요청 latency·profile·동결 protocol·export 대조는 `ai/artifacts/cv15-final-v2`에 있고 Git 제외다. 최종 요약과 seed42 profile은 `ai/config/`에 보존한다.
- 원본 약30fps NPZ와9개 checkpoint·기존 summary의 hash를 검증해 보존했다. 과거 문서·개발 검사는 로컬 `cv_ai_ignore/`에 있으며 Git 추적에서 제외했다.
- 같은 출력 경로를 덮어쓰지 않는다. 반복 실험은 새 native 결과를 만든 뒤 `run_cv15_final.py --source-openpose15 /새/native --output /새/final`로 분리한다.
- 모델별 데모 소스는 로컬 `cv_ai_ignore/sms-demo/`로 이동했다. 이 보관 폴더와 원본 가중치는 Git 제외이므로 별도 전달이 필요하다. 현재 서비스 실행은 [연결 안내](contracts/README.md)를 따른다.
