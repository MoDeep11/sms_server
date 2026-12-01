# SMS CV 아키텍처 — Softwave 부스 설명 자료

작성: 2026-12-01 · 선택 모델 `rtmw-data-r5-tcn-u97-seed42` · 대상 `MoDeep11/sms_server`, 기준 main `d4f0b1d1a5216ec9cea69fc6bf156ee3ba30c73d`.

## 1. 부스에서 설명할 핵심

“카메라 영상에서 손·얼굴·몸의 움직임을 뽑고, 그 움직임의 시간 순서를 TCN으로 읽어 수어 단어 배열을 인식합니다. 인식된 단어 배열과 질문 여부는 다음 언어 생성 단계로 전달합니다.”

CV가 반환하는 것은 예를 들어 `['목', '통증']` 같은 **순서 있는 Gloss 배열**이다. 한국어 문장 생성은 LLM 파트, 음성 출력은 TTS 파트의 역할이다. CV의 Gloss 정확도와 최종 한국어 번역·음성 품질은 별도로 평가한다.

```mermaid
flowchart LR
  Camera[카메라 / JPEG 15fps] --> Transport[기존 프론트·백엔드·AI 브리지]
  Transport --> CV[CV gRPC / 발화별 버퍼]
  CV --> Person[YOLOX-M 인물 검출·IoU 추적]
  Person --> RTMW[RTMW-x 384×288 / 133점]
  RTMW --> Map[canonical74 좌표·마스크·점수]
  Map --> Feature[15fps / 465차원 특징 + quality]
  Feature --> TCN[TCN / 97 Gloss + CTC blank]
  TCN --> Result[Gloss 배열·신뢰도·질문 여부]
  Result --> LLM[LLM 문장 생성]
  LLM --> TTS[TTS 음성 출력]
```

위 도식은 역할 연결을 설명한다. 이번 코드 검증은 CV 내부 및 AI→CV gRPC 경로이며, 운영 백엔드·LLM·TTS를 포함한 전 구간 시연 완료를 뜻하지 않는다.

## 2. 이번에 고정한 실행 묶음

| 구성 | 값 |
|---|---|
| 추출기 | RTMW-x 384×288, ONNX, RTMLib 0.0.16 전·후처리 |
| 인물 검출기 | **YOLOX-M**, 입력640×640. 기존 서비스의 YOLOX-L을 그대로 쓰지 않음 |
| 수어 인식 | R5 TCN, seed42, FP32, native15 |
| 어휘 | 97개 고유 Gloss = 유효 문장S50 ∪ 응급E49 |
| CTC 출력 | 98개 logit = blank0 + Gloss ID1~97 |
| 파라미터 | 999,238개, 약1.00M |
| best.pt | 4,014,415 bytes, 약4.01MB |
| 체크포인트 SHA256 | `039586501e031fc5ed8dbe80fa362337087a906e6ed5d66c5fd42726ffacae33` |
| RTMW ONNX SHA256 | `bd033156e5104c4f5d2edfe0453e02661e30a2f3da453ec93c8764d561b83054` |
| YOLOX-M SHA256 | `3dea6513388889f0fff4b77bf7a26013600321b9eb9ceb0e9a400a82572f5f23` |
| 매핑 버전 | `coco133-canonical74-v1` |
| quality 정책 | `detector-score-times-observation-mask-mean-v1` |

R5는 RTMW만으로 학습한 모델은 아니다. 실제 MP/DW/RTMW 입력과 DW/RTMW 결합 데이터를 섞어 학습한 TCN이며, 이번 서비스 입력은 RTMW로 고정한다. `R5`는 실험 조건 식별자이고 TCN 블록 개수는4개다.

## 3. RTMW 추출: 재추출 당시의 조건을 유지하는 이유

재추출 데이터와 서비스에서 관절의 의미·좌표계·관측 점수·시간축이 달라지면 같은 모델도 입력 분포가 달라진다. 따라서 이름만 RTMW인 구현을 새로 만드는 대신, 기존 데이터 구축의 가중치와 RTMLib 전·후처리, 마스크·추적 규칙을 고정했다.

1. OpenCV가 읽은 BGR 픽셀 영상을 기존 RTMLib 전처리에 그대로 전달한다. 임의의 미러·색상 변환·추가 smoothing을 끼우지 않는다.
2. YOLOX-M은640×640으로 인물을 찾는다. person score0.5, NMS IoU0.45를 사용한다.
3. 첫 인물은 가장 큰 box로 고른다. 다음 프레임은 직전 box와 IoU가 가장 큰 인물을 따른다. IoU0.1 미만은 즉시 다른 사람으로 갈아타지 않고 미검출로 처리하며31회 연속 소실 뒤 초기화한다.
4. 인물 box의 padding·affine crop·정규화·SimCC decoding은 **RTMLib0.0.16**을 사용한다. pose 입력은 너비288×높이384다.
5. RTMW의 COCO-WholeBody133 결과를 원본 이미지의 픽셀 좌표로 복원하고74점으로 매핑한다. confidence0.3 미만, NaN/Inf, 이미지 범위 밖 좌표는 미관측 처리한다.
6. 손 확대용 RTMPose-Hand와 MediaPipe 보완은 사용하지 않는다. 그것들은 이전 hybrid 후보이며 이번 `rtmw` 설정과 다르다.

[공식 RTMW-x 설정](https://github.com/open-mmlab/mmpose/blob/main/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-x_8xb320-270e_cocktail14-384x288.py)은 TopdownPoseEstimator, CSPNeXt backbone, CSPNeXtPAFPN neck, RTMWHead와 SimCC를 사용하며133점·입력288×384를 정의한다. 이는 상위 모델 구조의 설명이다. 실제 사용한 배포 ONNX는 위 SHA로 식별하고, 실행 전·후처리는 [RTMLib](https://github.com/Tau-J/rtmlib) 및 기존 재추출 구현을 기준으로 검증했다.

사람이 많은 부스에서도 단일 인물을 이어 추적하도록 했지만, 다중 사람을 동시에 번역하는 모델은 아니다. 처음 가장 큰 사람을 선택하므로 시연자는 카메라 앞에 서고, 뒤의 관람객이 시연자를 가리지 않도록 구도를 잡는다. 이 추적만으로 혼잡 환경 정확도가 보장된다고 설명하지 않는다.

## 4. 133점에서 canonical74로 통일

| canonical 위치 | 구성 |
|---|---|
|0~20|해부학적 왼손21점: WholeBody91~111|
|21~41|해부학적 오른손21점: WholeBody112~132|
|42~61|선택한 얼굴20점|
|62~72|양 어깨·팔꿈치·손목·골반·코·눈 등 몸11점|
|73|양 어깨 중점1점|

얼굴 선택 인덱스는 face-local `(26,25,23,22,21,20,18,17,48..59)`에 WholeBody 얼굴 offset23을 더한다. 몸은 WholeBody `(5,6,7,8,9,10,11,12,0,1,2)`다. 화면 왼쪽/오른쪽으로 손을 다시 정렬하지 않는다.

좌표 `float32[T,74,2]`, 관측 마스크 `[T,74]`, 검출 점수 `[T,74]`를 구분해서 보관한다. 점수는 보정된 확률이 아니며1을 넘을 수 있다. quality 계산에서만0~1로 clip한다.

## 5. 15fps와 465차원 특징

발화별 capture timestamp를 기준으로15fps nearest grid에서 관측을 고른다. 입력1프레임은 모델1프레임이며30fps 복원이나 길이45 고정 리샘플링을 하지 않는다. 좌표·마스크·검출 점수에 **동일한 프레임 인덱스**를 사용한다.

| 특징 | 차원 | 의미 |
|---|---:|---|
|전역 정규화 xy|148|74점×2. 어깨 중점을 원점, 어깨 간 거리를 크기 기준으로 사용|
|속도 delta|148|정규화 좌표의 프레임 간 차이|
|관측 마스크|74|실제 관측과 미관측을 구분|
|손 내부 상대 좌표|84|양손42점×2, 손목·손바닥 크기 기준|
|기하 특징|11|손·몸의 상대 관계 및 어깨 방향|
|합계|**465**|시간축 길이를 보존한 `[T,465]`|

전처리는 기존 SMS 공통 구현을 공유하며 최대3프레임의 짧은 결측을 다룬다. 마스크를 관측이 있었다는 의미로 바꾸지 않는다. 별도로 `q[t] = mean(clip(score[t],0,1) * observed_mask[t])`를 계산해 모델에 전달한다. 단순 마스크 평균으로 대체하지 않는다.

## 6. 우리가 학습한 R5 TCN의 내부 구조

```mermaid
flowchart TD
  X[입력 B×T×465] --> LN[입력 LayerNorm465]
  LN --> P[Linear465→192]
  P --> B1[Residual Temporal Block / dilation1]
  B1 --> B2[Residual Temporal Block / dilation2]
  B2 --> B3[Residual Temporal Block / dilation4]
  B3 --> B4[Residual Temporal Block / dilation8]
  Q[프레임 quality / B×T×1] --> QP[Linear1→192]
  B4 --> ADD[hidden + quality embedding]
  QP --> ADD
  ADD --> CTC[Linear192→98 / lexical CTC]
  ADD --> UNK[Linear192→1 / 프레임 weak UNKNOWN 보조 감독]
  ADD --> FACE[유효 얼굴 프레임 pooling]
  FACE --> QUESTION[Linear192→1 / 질문 보조 감독]
```

각 temporal block은 **LayerNorm→Conv1d→GELU→Dropout을 두 번 적용한 뒤 residual 합산**한다. kernel3, hidden192, dilation `[1,2,4,8]`, dropout0.2다. padding 마스크를 각 단계에 적용해 길이가 다른 문장을 함께 배치해도 패딩이 유효 프레임으로 퍼지지 않게 한다.

시간 길이를 줄이는 pooling은 CTC 경로에 없다. 출력은 `[B,T,98]`이다. 이 TCN의 이론적 수용영역은 `1 + 2×(3−1)×(1+2+4+8) = 61프레임`, 15fps에서 약4.07초다. 양방향 문맥을 보는 **noncausal** 구조여서 발화가 끝난 후 전체 문맥을 활용한다. 온라인 causal TCN이나 프레임마다 확정 번역하는 구조라고 설명하지 않는다.

## 7. 단어와 문장을 하나의 CTC로 인식

고립 단어도 길이1의 정답 Gloss 시퀀스로, 문장·결합 데이터도 길이N의 시퀀스로 **동일한97라벨 CTC**를 학습한다. 별도 응급 단어 분류 헤드로 갈라 예측하지 않는다. 예측 시에도 단어 모델/문장 모델을 먼저 고르지 않는다.

CTC는 프레임별 alignment 없이 정답 단어의 순서를 학습한다. greedy decode에서 연속 중복과 blank를 정리해 Gloss 배열을 만든다. 동일 단어가 두 번 등장하려면 중간 blank 등으로 두 emission이 분리돼야 한다. CTC emission time은 모델이 해당 단어를 방출한 구간이며 사람이 붙인 정확한 단어 시작·끝 정답 시간과 같다고 보장하지 않는다.

**CTC blank와 weak UNKNOWN은 다르다.** UNKNOWN은 수어 구간 사이의 무의미 동작을 다루려는 프레임 보조 감독이며97개 Gloss에 OOV 단어로 추가하지 않았다. 현재 추론은 UNKNOWN 출력을 별도 필터로 사용하지 않는다. weak gap은 자동 라벨이라 검수된 모든 차렷·일상 동작을 대표하지 않는다. R5에는 R3의 공유 보조 local CTC 학습을 적용하지 않았다.

## 8. confidence와 is_question

`confidence`는 RTMW 검출기의 관절 점수가 아니다. CTC 출력에서 만든 특징으로 **문장 전체 Gloss 배열의 일치 여부**를 REAL06에서 보정한 값이다. token별 신뢰도도 별도 보정한다. 배포 프로필은 이 체크포인트 SHA와 RTMW 자체 calibration/selection 근거에 묶여 있다. 다른 추출기의 보정 프로필을 빌려 쓰지 않는다.

`is_question`은 유효한 얼굴 관측을 pooling한 질문 logit을 자체 프로필로 보정해 판단한다. 얼굴20점 중8점 이상을 관측한 프레임이3개 이상 필요하다. 질문 기능 off, 얼굴 부족, 보정 불가 상태에서는 false로 단정하지 않고 null/미설정 상태를 반환한다.

REAL06은 AI Hub 촬영 조건의 보정 자료다. 개인별 웹캠·부스 환경의 신뢰도 보정까지 완료된 것은 아니며, gRPC capability의 camera calibration은 false를 유지한다. 낮은 신뢰도·빈 결과·랜드마크 부족은 기존 FALLBACK 경로로 처리한다.

## 9. 데이터 구축과 학습 과정

원천 문장·단어 영상과 시간 구간 라벨을 대응시킨 뒤, MediaPipe·DWPose를15fps로 재추출하고 RTMW도 같은 지원 원본 범위로 추가했다. 어휘 의미가 다른 WORDID와 누락 원본을 분리하고, 좌표·보조 라벨·원천 해시를 묶어 버전을 고정했다. 원본 onepose/OpenPose 계열 특징과 비교한 이전 실험은 별도 단계이며 이번 R5의 실제 입력 출처에 원본 OpenPose가 포함되지는 않는다.

문장 시작/끝·단어 조각을 이용한 결합 키포인트를 별도 구축해 다양한 단어 순서·문맥을 보완했다. 합성은 실제 새 문장 촬영을 대체하지 않으며, 실제 수어의 coarticulation을 완전히 재현했다고 가정하지 않는다. 예약 순서 진단과 실제 문장 Test를 나누었다.

촬영자 기준 Train14명, REAL06 calibration, REAL08 selection, REAL17 Test로 나눴다. 동일 촬영자의5각도와 추출기 변형은 같은 분할에 둔다. 각도5개가 독립 촬영자5명을 뜻하지 않는다. 제외 정책에 따라 REAL18 문장과 REAL06 단어를 새로 다운로드하지 않았다.

R5 학습은16epoch, batch8, AdamW lr0.0003·weight decay0.0001, FP32, RTX2080Ti였다. epoch당41,924건 노출 중 실제 문장70%·응급 단어20%·결합10%를 사용했다. 실제 원본의 MP/DW/RTMW 변형은 한 시퀀스 전체를 순환 선택하며 좌표를 평균하지 않는다. 결합 데이터는 DW/RTMW를 함께 사용한다. best checkpoint는16epoch에서 선택됐다.

지원 어휘는 유효S50∪E49=97개다. 응급50 중 **신체 ‘다리’**는 유효한 양성 자료가 없어 미학습이며, 교량 뜻 WORD1599로 대체하지 않았다. ‘응급50개를 모두 학습했다’고 표현하지 않는다.

## 10. 모델을 고른 과정과 이번 결정의 의미

이전에는 TCN·BiLSTM·ST-GCN을 다양한 데이터·감독 조합으로 비교했다. RTMW 도입 단계에서는 이전 결과를 바탕으로 유력한 BiLSTM/TCN8개를 먼저 비교했다. R0은 RTMW 실제/결합, R1은3추출기 실제+RTMW결합, R2는3추출기 실제+DW/RTMW결합, R3는R2+localCTC0.1, R4는74라벨, R5는R2의TCN이다. REAL08/예약dev 점수로 R3 조건을 골라3seed를 확인했다.

이번 R5 고정은 사용자가 실제 테스트에서 **R5 TCN seed42와 R3 BiLSTM seed123이 잘 나온다**고 확인한 뒤, 그중 R5를 시연용으로 지정한 결정이다. R5는 기존 RTMW Test에서 문장 완전일치가 높고 모델이 작고 빠르지만, 고립 응급 단어는 일부 BiLSTM보다 낮았다. 모든 지표의 절대 최상 모델이라고 주장하지 않는다.

별도의 P0~P5 후속 조합 학습은 계속 진행한다. 완료 후보가 추가돼도 이번 서비스 설정을 자동으로 바꾸지 않는다. 새로운 결과를 확인한 후 모델·프로필·어휘를 함께 교체한다.

## 11. 서비스 내부 변경과 호환성

`rtmw_extractor.py`는 공유 ONNX runtime과 발화별 추적 상태를 분리한다. 세션 사이에 이전 사람 box가 섞이지 않는다. `StreamManager`는 좌표·마스크와 함께 score를 버퍼링하고, snapshot에서 같은 인덱스로 quality를 만든다. CANCEL/종료/실패 정리에서 score 버퍼도 지운다.

`NativeSession.predict_features(..., quality=q)`로 quality를 직접 넘긴다. 공유 모델에 요청별 전역 forward hook을 걸지 않는다. profile/checkpoint SHA를 확인하고 strict state dict로 로딩하며, RTMW에서 점수 quality가 빠지면 실행을 거부한다. 자산은 시작 전에 준비하고 기동 중 자동 다운로드하지 않는다.

외부 gRPC proto·STOMP·백엔드 업무 규격은 유지한다. 기존처럼 Gloss 배열, optional 신뢰도·질문, 토큰 emission 구간과 상태를 반환한다. 최대 발화30초/450프레임, 청크1~3프레임, 기존 타임아웃·제한도 유지한다. 세션 상한은 구현 설정일 뿐8명 동시 처리 성능이 검증됐다는 뜻은 아니다.

## 12. 실행·부스 점검·복구

```bash
# sms_server 저장소 루트, CV 전용 Python3.10~3.12
python -m pip install -r ai/requirements-cv.txt
python -m pip install --no-deps -r ai/requirements-cv-rtmw.txt
export PYTHONPATH="$PWD/ai/src:$PWD/ai"
python ai/scripts/download_rtmw_models.py --download
python -m cv_pipeline.cv_service --bind 127.0.0.1:50052 \
  --device cuda --extractor rtmw --rtmw-provider cuda --threads 2
```

RTMLib는 CPU `onnxruntime`도 의존성으로 요구하므로 위 `--no-deps` 설치를 지킨다. 필요한 NumPy/OpenCV/tqdm/GPU Runtime은 CV requirements에 따로 고정했다. CUDA provider가 실제로 활성화되지 않으면 CPU로 몰래 바꾸지 않고 기동을 중단한다. 모델 Release가 비공개이면 `GITHUB_TOKEN`/`GH_TOKEN` 또는 로컬 자산 옵션을 사용한다.

```bash
docker compose --profile cv build cv
docker compose --profile cv up -d --no-deps cv
docker compose --profile cv exec cv python -m cv_pipeline.healthcheck
```

새 이미지 빌드·운영 E2E·실제 부스 카메라 검증은 벤치마크 문서의 완료 상태를 확인한다. 문장 테스트의98.84%를 부스 방문자의 정확도로 읽지 않는다. 카메라에 두 손과 상체·얼굴을 모두 담고, 먼저 준비된 짧은 표현으로 인물·손 검출 및 Gloss 출력을 확인한다. 학습과 시연이 같은 GPU를 경쟁하지 않도록 한다.

복구는 이전 CV 이미지와 **이전 checkpoint·profile·vocabulary·배포 설정 전체 묶음**으로 수행한다. 이전 자산은 `native15-handoff-20261118-cd4e27b2c00b` Release와 이번 변경 전 기록을 기준으로 한다. 새 가중치와 예전 프로필을 섞지 않는다.

## 13. 개발 기여와 설명 범위

RTMW/YOLOX는 공개 사전학습 모델을 사용했다. 우리 CV 작업은 데이터 선별·검증,15fps 재추출, 공통74점·465차원 계약, 결합 키포인트, 단일 어휘 CTC 학습, 보조 감독, 자체 confidence 보정, 모델 비교, 세션 기반 서비스 통합과 재현 가능한 자산 관리다. RTMW 자체를 처음부터 학습했다고 설명하지 않는다.

부스 질문 “아무 수어나 다 되나요?”에는 “현재 학습한97개 Gloss와 검증한 표현을 중심으로 동작하고, 더 다양한 표현·새 촬영자의 검증을 늘리고 있습니다”라고 답한다. “실시간인가요?”에는 “15fps 입력을 처리하고 발화 종료 후 문맥을 이용해 결과를 확정하며, 전체 지연은 추출·전송·모델·LLM·TTS를 나눠 측정합니다”라고 답한다.
