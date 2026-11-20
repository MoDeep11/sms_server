# Backend ↔ AI 내부 서비스 계약 안내

이 저장소의 `contracts/`에는 서로 다른 두 내부 gRPC 계약이 들어있다. CV(수어 인식) 서비스는 `proto/cv/v1/cv_service.proto` (`sms.cv.v1`)를, BE-AI 번역 서비스는 `proto/sms/ai/v1/sms_ai.proto` (별도 client-streaming 계약)를 사용한다.

## CV 내부 서비스 연결 안내 (`cv/v1`)

### 2026-11-18 native15 기본 모델

최신 배포 자산과 설치 방법은 [sign_recognition 안내](../ai/sign_recognition/README.md)를 따른다. 현재 기본 모델은 TCN seed 123이며 입력과 모델 시간축은 모두 15fps다. 준비된 best.pt와 inference_profile.json의 해시가 일치해야 한다.

공통 proto의 CalibrationStatus에 **CALIBRATED_NATIVE15=7**이 추가됐다. backend 클라이언트를 최신 proto로 생성하고, 이 값과 confidence를 정상 native15 결과로 처리한다. 부족한 관측·빈 글로스·저신뢰 결과는 기존 FALLBACK 경로를 따른다. Python 서비스의 정상적인 최종 응답은 해당 보정 상태, model_timebase_fps=15, 같은 input_frames/model_frames를 포함한다.

### DWPose 실시간 추출

Compose CV 서비스의 기본 추출기는 DWPose whole-body ONNX다. `ai/scripts/download_dwpose_models.sh`로 공식 `yolox_l.onnx`와 `dw-ll_ucoco_384.onnx`를 받은 뒤 이미지를 빌드한다. DWPose 입력은 공동 학습된 native15 모델로 인식하지만 현재 confidence 보정기는 MediaPipe REAL06에서 적합됐으므로 `TRANSFERRED_DWPOSE15_UNVALIDATED`로 명시한다. 이 전이 상태만으로 글로스 결과를 막지는 않으며, confidence는 외부 최종 결과에 보정값으로 노출하지 않는다.

요청·응답의 기존 필드 번호와 enum 값은 유지한다. 실제 JPEG 스트리밍 검증 범위는 [검증 기록](../ai/sign_recognition/results/verification.json)에 있다.

### 기존 계약 세부 사항

`proto/cv/v1/cv_service.proto`는 backend↔CV 내부 gRPC 계약 `sms.cv.v1`이다. 공통 STOMP/Protobuf 외부 API의 대체 구현이 아니다. **backend 코드는 이번 작업에서 수정하지 않았다.** 프론트·backend 공통 봉투, 인증, DB 저장/ACK, LLM/TTS는 각 담당자가 연결한다.

기본 모델(TCN seed 123)을 한 번 로드해 공유하고, JPEG 추출과 문장별 상태는 독립 관리한다. 보정·가중치 파일을 변경하지 않았다. Python bindings는 `ai/src/cv_pipeline/proto/cv/v1/`에 포함돼 있다. Java 클래스는 package `com.sms.cv.v1`로 생성하면 된다. 다른 언어의 생성/실서비스 연동은 해당 담당자의 검증이 필요하다.

### 설치·실행

저장소 루트, Python 3.10~3.12 기준이다. 모델 가중치는 Git 제외이므로 기존 서버 자산 또는 별도 전달 파일이 필요하다.

```bash
python3 -m venv .venv-service
source .venv-service/bin/activate
python -m pip install -r ai/requirements-cv.txt
python -m cv_pipeline.cv_service --bind 127.0.0.1:50052 --device cpu
```

현재 개발 환경에서는 다음처럼 실행할 수 있다.

```bash
PYTHONPATH=ai/src:ai .venv/bin/python -m cv_pipeline.cv_service
```

- 기본 모델(TCN seed 123) 체크포인트: `ai/sign_recognition/checkpoints/best.pt`.
- profile: `ai/sign_recognition/inference_profile.json`; checkpoint SHA256와 seed/정책을 검사한다.
- `--checkpoint`, `--profile`, `--limits`, `--device`, `--threads`, `--max-streams` 지원.
- CPU 경로를 실제 시험했다. TITAN Xp의 CUDA 실행은 기존 `ai/config/stgcn-gpu-runtime-requirements.txt`의 Torch 2.9.1+cu126 자산을 기준으로 별도 서비스 의존성을 설치·검증한다. 이번 서비스 GPU 부하/성능 실측을 완료한 것으로 해석하지 않는다.
- 서비스 extra는 MediaPipe 0.10.21에 맞춰 protobuf 4.25.9·NumPy<2·OpenCV 4.10~4.11을 사용한다. 기존 모델 평가용 CUDA 환경을 임의로 업그레이드하지 않는다.
- 기본 bind는 loopback, 내부 plaintext gRPC다. backend가 다른 호스트에서 접근하려면 내부 네트워크 bind/프록시·접근 제어는 배포 담당이 구성한다. 브라우저 STOMP를 이 포트로 직접 보내지 않는다.

계약 재생성은 runtime 설치와 분리한다.

```bash
python -m pip install -r ai/requirements-cv-dev.txt
python ai/scripts/generate_cv_proto.py
```

`grpcio-tools==1.62.3`으로 생성해 protobuf4와 호환한다. 생성 파일을 직접 수정하지 않는다.

### RPC와 메시지 순서

`Health(HealthRequest) → HealthResponse`는 readiness·모델/profile hash를 반환한다. 서버가 실제 checkpoint/profile을 읽지 못하면 실행 시작에 실패한다.

`Stream(stream CvRequest) → stream CvEvent`는 양방향 RPC다. FLUSH가 진행 중이어도 다음 CANCEL을 수신할 수 있다. 응답은 비동기로 도착할 수 있으므로 `request_sequence`와 `utterance_id`로 매핑한다. CV 응답에는 외부 서버 응답 순번이나 DB 저장 ACK가 없다.

1. backend가 검증·발급한 `session_id`로 `start_session` 전송.
2. `SESSION_READY`에서 capability/제한 확인.
3. 한 문장을 같은 `utterance_id`의 `sign_frame`으로 전송. JPEG 1~3장, frame_index는 문장 내 1부터 연속, 촬영 시각은 UTC Z 형식.
4. 필요 시 `get_status`로 추출 완료 watermark/backlog 확인. STATUS는 CV 메모리 처리 상태이며 durable ACK가 아니다.
5. 문장 종료 시 `control.action=FLUSH`, `last_frame_index`, `last_sign_request_sequence` 전송.
6. `CV_RESULT`, `FALLBACK`, `ERROR` 중 확정 처리 결과 수신. 다음 문장은 새 utterance_id를 사용.
7. `end_session.action=FLUSH_PENDING` 또는 `CANCEL_PENDING`으로 세션 종료. FLUSH_PENDING은 활성 문장과 경계를 함께 지정한다.

모든 요청에는 `api_version=1`, 양수 `request_sequence`, 유효한 `timestamp`가 필요하다. 이 버전은 **내부 계약 버전**이며 외부 v2 명세의 버전과 다르다. ID는 1~128자 공백 없는 ASCII다. `timestamp`/`captured_at`은 UTC Z, 소수 초 0~9자리다.

backend의 global sequence에는 음성/텍스트/다른 CONTROL도 있으므로 CV가 받는 request_sequence는 연속일 필요가 없다. frame_index 연속성과 FLUSH 경계는 별도 검사한다. `last_sign_request_sequence`는 이 문장에 수락된 SIGN_FRAME 요청 중 최댓값이다. STATUS/PREVIEW/다른 CONTROL 순번을 넣지 않는다. FLUSH 자신의 request_sequence는 이 값보다 커야 한다.

동일 request_sequence 재전송은 **timestamp를 포함한 동일 메시지**를 사용한다. 다른 내용은 SEQUENCE_CONFLICT다. 이미 받은 동일 프레임도 추출에 다시 반영하지 않는다. 같은 식별자에 다른 JPEG/촬영 시각이 오면 거절한다. FLUSH의 SEQUENCE_GAP은 누락 프레임을 채운 뒤 동일 FLUSH를 재시도할 수 있다. 확정된 FLUSH는 추론을 다시 실행하지 않고 캐시 결과를 돌려준다.

세션은 해당 RPC stream에 귀속된다. 다른 live stream의 동일 session_id는 SESSION_CONFLICT다. 연결 종료 시 미완료 문장은 취소·정리한다. reconnect/restart 복구는 backend에 보존된 원본 JPEG 전체를 순서대로 재생하는 방식이다. 메모리 상태의 자동 복구를 지원한다고 가정하지 않는다.

### Backend 공통 API 매핑

| 외부 요청/응답 | 내부 CV 계약 | 담당자 적용 사항 |
|---|---|---|
| START_SESSION | start_session / SESSION_READY | backend가 sessionId를 발급한 뒤 CV 호출, ready capability 전달 |
| SIGN_FRAME | sign_frame / STATUS | 프레임 bytes·촬영 시각·문장 ID 전달; DB ACK와 CV 처리 상태 분리 |
| CONTROL FLUSH/CANCEL/PAUSE/RESUME | control | 단일 활성 문장 원칙, pause 전 flush/cancel 필요 |
| END_SESSION | end_session / SESSION_ENDED | 남은 문장 결과 또는 취소를 처리한 뒤 외부 세션 종료 |
| PARTIAL_RESULT | 내부 PARTIAL_RESULT | 변경 가능한 gloss preview; 자연어 생성은 별도 |
| SIGN_TO_SPEECH_RESULT | 내부 CV_RESULT 이후 downstream | gloss를 자연어/TTS와 결합해 backend가 최종 봉투 작성 |
| FALLBACK | 내부 FALLBACK | 성공한 품질 거절, diagnostic_result를 자동 TTS 입력으로 사용하지 않음 |
| ERROR | 내부 ERROR 또는 gRPC status | 공통 error code/retryable로 매핑; gRPC 상태 오류도 처리 |
| AUDIO_CHUNK/TEXT_INPUT/SPEECH_TO_SIGN_RESULT | CV 호출 없음 | 다른 담당 경로로 라우팅 |

API의 `payload.nonManualFeaturesEnabled`는 **질문 분류기 스위치**로 구현했다. absent는 true, false일 때 is_question/question_score/question_confidence를 미설정하고 QUESTION_DISABLED를 반환한다. 학습 특징의 얼굴 점을 지우지는 않는다. 문장 안에서 옵션/해상도/domainContext를 변경하지 않는다.

PAUSE/RESUME는 활성 문장 없이 실행한다. CHANGE_MODE는 backend가 현재 문장을 flush/cancel한 뒤 라우팅을 바꾼다. CV 내부 계약에는 음성 모드나 MODE 전환 메시지를 추가하지 않았다.

### confidence·FALLBACK·표정 calibration

protobuf optional 필드는 **미설정과 false/0을 구분**해야 한다. Java는 `hasConfidence()/hasIsQuestion()`, Python은 `HasField()`를 사용한다. 정상 MediaPipe 추론은 confidence를 제공하며, 입력 거절/질문 비활성 등 실제 계산 불가 경우에 optional 미설정을 사용한다. 수신 기본값 0/false를 미제공의 대체값으로 쓰지 않는다.

현재 네트워크 JPEG의 출처는 서버가 `mediapipe`로 고정한다. 클라이언트가 OpenPose 출처를 지정할 필드는 없다. 사용자 요청으로 기존 OpenPose 보정기의 문장/토큰 confidence와 유효한 question_confidence를 반환한다. 검증 여부는 `TRANSFERRED_OPENPOSE15_UNVALIDATED`, 질문은 `EXPERIMENTAL_DOMAIN_TRANSFER`로 표시한다. raw_score를 confidence에 복사하지 않고 실제 보정기로 계산한다.

**MediaPipe confidence 검증은 사용자(CV 담당)의 단순 후속 고려사항**이며, 현재 결과 반환·API 연동의 필수 선행조건으로 두지 않는다. 정상 QA와 기존 confidence 기준을 통과하면 **CV_RESULT**로 glosses/confidence/is_question을 반환한다. 미검증 상태만으로 FALLBACK을 강제하지 않는다. 입력 품질·빈 gloss·기존 저신뢰 FALLBACK에서는 diagnostic_result와 계산 가능한 observed_confidence를 제공한다. 자세한 내용은 [CV 인수인계의 담당·한계](../cv_ai.md)에 있다.

기존 TCN OpenPose threshold 0.99와 첨부 spec의 0.60은 서로 다른 정책이다. 현재 서비스는 JPEG만 받으므로 OpenPose의 높은 수락 정확도를 서비스에 그대로 적용할 수 없다. QA 실패/빈 gloss는 별도 품질 사유로 구분한다. 영상 미검출을 비질문 정답으로 만들지 않는다.

capability는 `camera_confidence_calibrated=false`, `automatic_camera_finalization=true`로 반환해 검증 여부와 현재 처리 정책을 구분한다.

질문 모델은 별도 얼굴 분류기이며 기존 Test F1=45.45%다. 질문 어미를 강제로 결정하는 신호로 사용하지 않는다. 사용자 개인 표정 calibration은 구현하지 않았고 `personal_expression_calibration=false`로 광고한다. 가짜 CALIBRATION_PROGRESS/100% 이벤트를 보내지 않는다.

### 제한·중간 결과·취소

제한은 `ai/config/cv-service-limits.json`에 있다. 기본은 한 stream당 세션/receipt 최대4개, 세션당 총 문장32개·요청4096개, 활성 문장1개, 문장450프레임/30초/64MiB, JPEG1MiB, gRPC 메시지4MiB, 최대1920×1080, reorder30프레임/decoded32MiB, 유휴 TTL60초다. 서버 최대8streams, 추출/결과 pool 각4개, 모델 동시 추론1개·대기 포함8개 제한이다. 종료 기록도 bounded cache에 남으므로 한도에 도달하면 새 session/stream을 사용한다.

대형 메시지는 애플리케이션 admission 전에 gRPC RESOURCE_EXHAUSTED로 거부될 수 있다. STOMP 전체8MiB 한도와 별개다. STATUS의 processed_frame_index는 추출 완료의 연속 watermark이고 accepted_frame_index는 구멍이 있을 수 있는 수신 최댓값이다. backend는 ACK와 독립적으로 backlog를 관리한다.

선언 FPS15만 지원하며 관측 평균12~18fps, 연속 촬영 공백200ms 이하를 검증한다. 이 허용 범위는 시각 흔들림/실험 QA 범위이며 정확도 보정 범위 확장을 뜻하지 않는다. 저FPS를 복제해 채우지 않는다. 시각 반올림 때문에 정상15fps 프레임을 건너뛰지 않도록 nearest-grid sampler를 사용한다. 기존 benchmark 캐시/시간 정책과 새 `mediapipe-capture15-nearest-grid-v1-restore30` 정책을 구분한다.

preview는 기본 false다. 별도 limits JSON에서 `preview_enabled=true`로 켜고 내부 Preview를 요청하면, 처리 완료된 prefix가15프레임 이상이고 queue가 비었으며 이전 요청으로부터500ms 이상일 때 임시 결과를 계산한다. 기존 완료 문장 보정기의 confidence 추정값도 반환하되 `PARTIAL_NOT_CALIBRATED`/`is_final=false`를 표시한다. preview는 대기열에 쌓지 않고 모델이 바쁘거나 확정 요청이 기다리면 생략한다. noncausal TCN이므로 뒤 프레임에 따라 앞 gloss도 바뀐다.

FLUSH 뒤 preview는 폐기하고, 취소 뒤 늦은 최종 결과도 내보내지 않는다. 실행 중 native 추출/모델 호출 자체를 강제 중단하지는 못한다. deadline/cancel 이후 결과를 버리고 호출이 반환되면 자원을 정리한다. 5초 final timeout은 처리 제한이며 3초 서비스 SLO 달성의 증거가 아니다.

### 로컬 검증과 실행 예제

서비스를 띄운 터미널과 별도 터미널에서:

```bash
PYTHONPATH=ai/src:ai .venv/bin/python ai/scripts/replay_cv_stream.py \
  --video /path/to/sentence.mp4 --output /tmp/cv-replay.json
```

`--disable-question`, `--preview`, `--target`, `--timeout` 지원. JPEG를3장씩 보내고 추출 watermark를 확인하면서 진행한다. 이 도구의 JSON은 결과를 사람이 읽기 위한 저장 형식이며, 네트워크 데이터는 Protobuf다.

실제 서버를 임시 포트에 띄워 자동 종료까지 시험:

```bash
PYTHONPATH=ai/src:ai .venv/bin/python ai/scripts/smoke_cv_service.py \
  --video /path/to/sentence.mp4 --output /tmp/cv-smoke.json
```

로컬 보관 자료가 있는 환경의 개발 회귀 검사는 `PYTHONPATH=ai/src:ai .venv/bin/python -m pytest -q cv_ai_ignore/tests cv_ai_ignore/ai/tests`다. loopback port를 사용할 수 있는 환경에서 실행한다. `cv_ai_ignore/`는 Git 제외이므로 새 clone에는 회귀 검사 소스가 없다. 원본 보관 자료가 필요하다. 가중치가 없으면 실제 TCN 보존 검사는 skip될 수 있다.

[구현/평가 기록](../ai/config/cv-service-verification.json)에 근거를 남긴다. 현재 기록은 한 MP4의 실행 검사이며 새로운 인식 정확도 벤치마크나 다중 사용자 부하 보장이 아니다. STOMP converter·Java/TypeScript binding·DB ACK·LLM/TTS·외부 전체 API 왕복은 backend/frontend 담당자의 연동 확인이 남아 있다.
## BE–AI 번역 계약 (`sms/ai/v1`)

`proto/sms/ai/v1/sms_ai.proto`는 Backend가 입력 요청(`request_id`) 단위 미디어를 AI에 보내고 최종 결과 하나를 받는 client-streaming gRPC 계약이다. 외부 WebSocket ACK와 합성 음성 URL 생성은 Backend 책임이다.

### 흐름

```text
FE ─VIDEO_CHUNK(0.2초)─▶ BE ─DB 저장·ACK─▶ AI (청크 즉시 전달)
FE ─COMMIT─────────────▶ BE ─Commit + half-close─▶ AI 최종 처리 ─▶ StreamResponse 1개
```

### 스트림과 입력 요청

- 입력 요청 하나마다 `TranslateStream` 호출 한 번을 사용한다. `commit`은 FE 입력 구간의 종료 신호이며 BE는 문장 경계를 판단하지 않는다. 메시지 순서는 `start_request` 하나 → 해당 모드 청크(`sequence` 1부터 1씩 증가) → `commit` 하나 → BE half-close다.
- 같은 통역 세션의 여러 입력 요청은 각각 다른 스트림이다. 앞 입력 요청의 응답을 기다리는 동안 다음 입력 요청의 스트림을 열 수 있다. MVP에서는 한 세션에서 입력을 받는 요청이 한 번에 하나다.
- `locale`·`domain_context`는 proto처럼 청크마다 온다. AI 오케스트레이터가 입력 요청의 첫 청크 값으로 고정해 모든 모듈에 넘긴다. 이후 청크에 다른 값이 오면 오류로 보지 않고 경고 로그를 남긴 뒤 무시한다. `StartRequest`에는 `mode`만 있다.
- 응답은 `final_result`, `fallback_result`, `error` 중 정확히 하나다.
- AI는 청크를 모아 두거나 도착할 때마다 MediaPipe 추출 같은 처리를 미리 할 수 있다. 이는 AI 내부 선택이며 계약에는 영향이 없다. COMMIT부터 결과까지 3초 목표를 위해 미리 처리하는 방식을 권장한다.

### 오류와 중단

- 순서 위반은 `INVALID_MESSAGE`와 `retryable=true`로 응답한다. 첫 메시지가 `start_request`가 아닌 경우, `start_request`나 `commit`이 두 번 온 경우, sequence가 건너뛰거나 중복되거나 역전된 경우, commit 뒤 메시지가 온 경우, `last_sequence` 불일치, 청크 없이 commit, commit 없는 half-close, 스트림 안에서 `session_id` 또는 `request_id`가 바뀌는 경우, `payload`가 비어 있는 경우, `start_request.mode`나 `commit.reason`이 `UNSPECIFIED`인 경우가 이에 해당한다.
- 모드와 청크 종류가 다르면 `MODE_INPUT_MISMATCH`다.
- AI는 오류를 발견하면 commit 전이라도 바로 오류 응답을 보내고 RPC를 끝낼 수 있다. BE는 응답을 받으면 더 보내지 않는다.
- BE가 FE 연결 끊김이나 자체 처리 제한 시간 초과로 처리를 중단할 때는 RPC를 cancel한다. AI는 처리를 멈추고 응답하지 않는다.
- gRPC status가 OK가 아닌 값은 응답 메시지를 만들 수 없는 경우에만 쓴다. 동시 스트림 한도는 `RESOURCE_EXHAUSTED`, 서버 종료는 `UNAVAILABLE`, 예상하지 못한 오류는 `INTERNAL`이다. 애플리케이션 오류는 status OK와 `error` 응답으로 보낸다.
- 처리 제한 시간은 BE가 판단한다. 입력 요청 길이가 달라 호출 시작 시점의 짧은 deadline은 사용하지 않는다. BE는 commit 시점부터 설정 시간이 지나면 RPC를 cancel하고 FE에 `PROCESSING_TIMEOUT`을 보낸다. 성능 목표는 COMMIT부터 결과까지 3초 이내다.

`TranslationError.code`는 다음 값 중 하나다.

| code | 의미 | retryable |
| --- | --- | --- |
| `INVALID_MESSAGE` | 필드 누락, 순서 위반 등 | true |
| `INVALID_MEDIA` | JPEG·오디오 디코딩 실패 | false |
| `UNSUPPORTED_MEDIA_FORMAT` | 지원하지 않는 인코딩·fps·해상도 | false |
| `MODE_INPUT_MISMATCH` | 모드와 입력 종류 불일치 | false |
| `MODEL_UNAVAILABLE` | 모델 로드 실패, 외부 LLM API 장애 | true |
| `PROCESSING_TIMEOUT` | AI 내부 모듈이 자체 제한 시간 초과 | true |
| `INTERNAL_ERROR` | 그 밖의 오류 | false |

### 재전송

- 응답 전에 `UNAVAILABLE` 등으로 스트림이 끊기면 BE는 새 스트림을 열고 같은 `request_id`로 `start_request`부터 DB의 청크 1..n을 다시 보낸다. FE `COMMIT`을 이미 받은 입력 요청이면 commit도 보낸다.
- AI는 스트림 사이에 상태를 남기지 않는다. 새 스트림의 같은 `request_id`도 처음부터 다시 처리한다.
- 이 방식은 RPC 간 중복 추론을 막는 exactly-once 실행을 보장하지 않는다. BE는 중복 결과 저장과 FE 중복 응답을 막도록 요청 상태를 관리한다.

### Fallback과 신뢰도

- `confidence`는 선택이다. 모델이 제공하지 않으면 비워 두며 BE는 값을 지어내지 않는다.
- 외부 CV가 최종 `FALLBACK/LOW_CONFIDENCE`를 반환하면 AI는 CV의 판정을 그대로 전달하고 LLM/TTS를 실행하지 않는다. AI 자체 `LOW_CONFIDENCE_THRESHOLD`는 fallback을 확정하지 않은 로컬·mock 인식 결과에만 적용하며 기본은 꺼짐이다.
- 인식 결과가 비었거나 입력 품질이 나빠 결과를 만들 수 없으면 `POOR_INPUT_QUALITY`다.
- `FallbackResult.message`는 기본 안내 문구이며 FE에 보낼 최종 문구는 BE가 정할 수 있다.
- `confidence`는 `float`(단정밀도)다. 0.95가 0.949999988…로 바뀌므로 BE는 FE JSON에 넣기 전에 소수 셋째 자리로 반올림한다. 기준값 비교는 AI 한 곳에서만 하며 BE는 다시 비교하지 않는다.

### 파이프라인과 크기

- SIGN_TO_SPEECH: JPEG → MediaPipe → CV(gloss) → LLM(자연어 문장) → TTS(WAV). `FinalResult.text`는 LLM 문장이며 gloss는 응답에 넣지 않는다.
- SPEECH_TO_TEXT: Audio → STT. `speech`는 채우지 않는다.
- 생성되는 Java 클래스 중 `VideoChunk`, `AudioChunk`, `VideoFrame`, `FinalResult`, `FallbackResult`, `TranslationMode`는 BE `translation.protocol`·`shared`의 클래스와 이름이 같다. BE 매퍼에서는 import alias(예: `import modeep.contracts.ai.v1.VideoChunk as GrpcVideoChunk`)를 쓴다.
- 요청·응답의 단일 메시지 최대 크기는 STOMP와 같은 8 MiB이며 양쪽 채널 옵션을 동일하게 설정한다.
- AI가 중간 결과를 보내지 않으므로 BE는 FE에 `PARTIAL`을 보내지 않는다. FE 명세도 이에 맞춰 조정해야 한다.

팀 API 명세서와 달리 buf STANDARD를 위해 enum 값에 enum 이름 접두사를 붙인다. TTS는 입력용 `AudioEncoding`을 재사용하지 않고 WAV만 가진 `SpeechEncoding`을 쓴다. 서비스가 명세의 `StreamRequest`와 `StreamResponse` 이름을 유지하므로 buf의 `RPC_REQUEST_STANDARD_NAME`, `RPC_RESPONSE_STANDARD_NAME` 규칙만 예외로 둔다.

### Mock AI 서버 로컬 실행

AI 서버는 `grpc.aio` 기반이며 기본적으로 Mock CV·STT·LLM·TTS 구현을 사용한다. 따라서 모델이나 GPU 없이 두 번역 모드의 전체 gRPC 흐름을 확인할 수 있다.

```bash
cd ai
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
./scripts/generate_proto.sh
PYTHONPATH=src:src/app/generated .venv/bin/python -m app.grpc_main
```

기본 주소는 `0.0.0.0:50051`이며 `GRPC_HOST`, `GRPC_PORT`, `LOG_LEVEL`로 변경한다. 동시 스트림 수는 `MAX_CONCURRENT_STREAMS`로 설정하며 기본값은 32다. 한도를 넘으면 gRPC `RESOURCE_EXHAUSTED`를 반환한다. 보정된 confidence에 대한 낮은 신뢰도 fallback은 기본적으로 꺼져 있고, `LOW_CONFIDENCE_THRESHOLD=0.60`처럼 설정하면 활성화된다.

테스트는 생성 코드가 준비된 상태에서 `cd ai && .venv/bin/pytest`로 실행한다. Docker Compose를 사용할 때는 `docker compose up --build ai`로 실행한다.

실제 CV 연동은 `ai/.env`에서 `AI_SIGN_BACKEND=real`로 설정한다. 빌드 전에 Release의
`best.pt`를 `ai/sign_recognition/checkpoints/best.pt`에 내려받아 둔다. Docker 빌드는
체크포인트와 매칭되는 `inference_profile.json`을 CV 이미지에 함께 넣으며, 서버 시작 시
기존 모델 로더가 두 파일의 SHA256 일치를 다시 확인한다. 모델을 교체할 때는 두 파일을
갱신하고 CV 이미지를 다시 빌드한다. 가중치가 없는 개발 환경에서 빌드 실패나 재시작
루프가 생기지 않도록 CV 서비스는 기본 Compose 대상이 아니다.

배포 CV 이미지는 TITAN Xp 호환 조건에 맞춰 PyTorch 2.9.1 CUDA 12.6 빌드를 고정하고
`--device cuda`로 실행한다. Compose의 `gpus: all`이 NVIDIA GPU를 컨테이너에 전달하므로
배포 호스트에 NVIDIA 드라이버와 NVIDIA Container Toolkit이 준비돼 있어야 한다.

```bash
docker compose --profile cv up --build
```

CV의 custom `Health` RPC가 `ready=true`를 반환해야 healthcheck가 통과하며, CV profile을
활성화한 경우 AI 컨테이너는 그 이후 시작한다.
