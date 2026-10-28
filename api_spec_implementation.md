# CV API 명세 구현 계획

작성 기준: 2026-10-28. **CV 내부 Protobuf/gRPC 서비스 구현을 완료했으며, 외부 STOMP/backend 연동 완료 보고서는 아니다.** 현재 학습·평가된 TCN seed42와 `SentenceSession`을 재사용한다. 기준 문서는 [개발 인수인계](ai_cv.md), [벤치마크](bench_mark_final.md), [배포 설정](ai/config/cv-deployment.json)이다.

## 0. 구현 현황

사용자가 backend를 담당하지 않는다는 범위에 따라 **backend 보관 코드·외부 STOMP·DB 저장/ACK는 수정하지 않았다.** CV가 제공할 내부 계약과 실행 서비스를 구현했다. 아래의 외부 payload/status 합의 사항은 backend/frontend 담당자가 확인할 대상이며, CV 내부 계약의 실행/검증을 막는 미구현 항목과 구분한다.

| 단계 | 상태 | 실제 산출물/검증 |
|---|---|---|
| P0 | CV 내부 v1 구현, 외부 공통 계약 연동 확인 필요 | [cv_service.proto](contracts/proto/cv/v1/cv_service.proto), Python 생성 코드, optional/uint64/binary 검사 |
| P1-A | 완료 | JPEG bytes 추출기·문장별 tracker·UTC 정수 시각·nearest-grid 15fps 처리 |
| P1-B | 완료 | 공유 모델 worker, 순서/중복/누락/취소/TTL/FLUSH·종료 처리 |
| P1-C/D | CV 측 완료 | gRPC Health/Stream, 품질 FALLBACK, 질문 disabled, 제한/계측 |
| P2 | 선택 기능 구현, 기본 비활성 | 명시적 Preview, 변경 가능한 prefix gloss·confidence 추정값/미검증 표시, 최종/취소 우선 |
| P3 | 미완료·후속 품질 과제 | MediaPipe 전체 데이터 평가/보정, 질문 데이터/성능 개선, 개인 표정 calibration |

검증: 기존 176개 + 신규 28개 = **204개 통과**(confidence 반환 정책 변경 및 원래 OpenPose 출력 일치 검사 포함). 실제 한 MP4를 일반/질문 비활성 경로로 재생했고 각 92프레임→183개 모델 프레임을 확인했다. 일반 경로의 preview13개, 최종 gloss `여기/명동/지하철`, confidence 미설정과 `FALLBACK(UNCALIBRATED_DOMAIN)`을 확인했었다. 이후 사용자 요청으로 기존 보정기의 confidence 반환 및 전이/미검증 표시 정책으로 변경했다. 현재 실행 검증은 아래 연결 안내와 검증 기록을 따른다. 프레임 촬영 시각 반올림으로 정상15fps 일부가 누락되던 문제를 서비스 sampler에서 수정했다. 기존 benchmark 캐시와 모델/profile은 변경하지 않았다.

실행·backend 전달 안내는 [contracts/README.md](contracts/README.md), 정확한 실행 근거는 [서비스 검증 기록](ai/config/cv-service-verification.json)을 참고한다. 위 영상 시험은 인식 정확도 벤치마크나 전체 3초 서비스 보장이 아니다. 문서의 나머지 부분은 원래 구현 계획과 후속 연동 요구를 함께 보존한다.

## 1. 목표와 범위

CV의 책임은 **수어 프레임 수신 이후 영상 검증 → MediaPipe → canonical74 → 문장 CTC → gloss·신뢰도·질문 보조 정보·품질 상태 반환**이다. TCN seed42, 15fps 관측, 모델 내부 30fps 시간축 보간, greedy decoding을 유지한다. 정확도를 우선하며 청크 단위 독립 인식을 문장 결과처럼 이어 붙이지 않는다.

STOMP 연결·인증·공통 Request/Response 봉투·응답 순번·DB 저장 ACK는 backend 책임이다. 자연어 문장 생성·TTS·오디오 URL·음성 인식·아바타 모션도 CV 구현 범위 밖이다. 단, CV 결과를 이 단계에 넘기는 계약과 품질 정책은 함께 정의해야 한다.

**1차 목표:** 명시적인 문장 종료 요청을 받아 전체 문장의 CV 결과 또는 품질 FALLBACK 사유를 정확히 한 번 확정한다. 프레임 추출은 수신 중 진행해 종료 후 대기 시간을 줄인다. PARTIAL은 변경 가능한 참고 정보로 별도 단계에서 추가한다.

## 2. 두 명세의 우선순위와 차이

우선순위는 **이번 메시지의 공통 형식 + Protobuf 요구사항 → 첨부 STOMP 문서의 연결/미디어 흐름 → 현재 코드** 순서다. 충돌하는 값은 혼합해 이미 지원되는 API로 간주하지 않는다.

첨부 원문: 사용자 제공 「클라이언트 요청 및 응답 (STOMP)」, 2026-10-03. 이번 요청에서 이 원문의 일부를 대체하므로 아래를 v2 목표 계약으로 정리한다. 실제 backend 최신 구현 여부는 이 계획에서 검증하지 않았다. 현재 저장소의 backend와 예제 proto는 `ai_cv_ignore/`에 보관된 자료다.

| 항목 | 첨부 STOMP 문서 | 이번 목표 계약 / CV 계획 |
|---|---|---|
| 본문 인코딩 | JSON, JPEG Base64 | Protobuf binary, JPEG `bytes` 제안 |
| 비즈니스 식별자 | 한 문장당 `requestId` | 통역 세션 `sessionId` + 문장 식별자 `utteranceId` 추가 제안 |
| 입력 | `VIDEO_CHUNK`, 3프레임/200ms | `SIGN_FRAME`; payload에 최대 3개 프레임을 묶는 정책 제안 |
| 문장 종료 | `COMMIT(lastSequence)` | `CONTROL(action=FLUSH)` 제안 |
| 준비 | `/ready` 요청 후 `READY` | `START_SESSION` 성공 후 `SESSION_READY` |
| 순번 | 문장별 청크 순번 | 세션별 공통 요청 `sequence`; CV 프레임 순번과 구분 |
| 응답 | top-level `type`, `requestId` | `success/data/error`, `data.type/status/result` |
| 저신뢰 기준 | confidence < 0.60 | OpenPose TCN 기존 검토 기준은 0.99; 사용자 요청으로 MediaPipe에도 기존 보정기 점수·기존 0.99 기준 사용, 미검증 여부는 정보로 표시 |
| 지연 목표 | COMMIT→FINAL/FALLBACK 3초 | FLUSH→최종 응답 3초를 연동 목표로 측정; CV 단독 수치로 보장하지 않음 |

`utteranceId`, CONTROL action, status의 세부 값, SIGN_FRAME payload 구조는 사용자가 제공한 공통 표에 없는 **제안**이다. backend/frontend와 proto를 동결할 때 확정한다. 이 합의 전에도 CV runtime 분리·JPEG 추출기·리플레이 검증은 진행할 수 있다.

## 3. 현재 자산과 필요한 변경

| 기존 자산 | 재사용 내용 | 추가 개발 |
|---|---|---|
| [sentence_tcn.py](ai/src/cv_pipeline/sentence_tcn.py) | 학습된 문장 TCN+CTC | 가중치 유지, 서버용 공유 추론 worker |
| [sentence_session.py](ai/src/cv_pipeline/sentence_session.py) | start/append/finish, QA, profile/hash 검사 | 세션/문장 관리자, 모델 중복 로드 분리, preview 경로, 오류/취소 정리 |
| [extract_mediapipe.py](ai/src/cv_pipeline/extract_mediapipe.py) | Holistic 설정, 영상 15fps 추출 | 파일 대신 JPEG bytes를 처리하는 상태 유지형 추출기 |
| [preprocess.py](ai/src/cv_pipeline/preprocess.py) | v2 canonical74, visibility, 465차원 특징 | 서버 어댑터에서 동일 경로 호출; 의미 없는 새 정규화 금지 |
| [build_sentence_features.py](ai/src/cv_pipeline/build_sentence_features.py) | 전체 문장 `sentence_features` | 수집한 좌표/관측 mask로 최종 특징 생성 |
| [cv_result.py](ai/src/cv_pipeline/cv_result.py) | 15→30 보간, CTC 점수, 보정, 질문 판별 | 내부 결과의 Protobuf 변환, 원점수/확률/상태 분리 |
| [TCN profile](ai/config/inference_profiles/tcn-seed-42.json) | 체크포인트에 묶인 문장/토큰 보정·질문 모델 | 파일 변경 없이 서버 시작 시 hash 검증 |
| [sms-demo](sms-demo/README.md) | 일반/질문 예제, 카메라 수집, 독립 추론 | Protobuf 입력/결과 리플레이 도구 추가 |

현재 활성 CV 소스에는 `cv_service.py`의 내부 gRPC 서비스와 생성된 Protobuf 코드가 있다. STOMP endpoint는 backend 담당 범위다. 보관된 `example_service.proto`는 예제이며 실제 CV 계약으로 재사용하지 않았다. `SentenceSession`의 모델 로드는 `InferenceWorker`에서 한 번만 실행하며 요청별 메타데이터는 분리한다.

## 4. 연결 구조와 책임

```mermaid
flowchart LR
    Client[클라이언트 JPEG 15fps] -->|STOMP 본문 Protobuf| Backend[Backend 공통 봉투·순번·ACK]
    Backend -->|내부 Protobuf 스트림 제안| Adapter[CV 서비스 어댑터]
    Adapter --> Manager[세션·문장 버퍼와 순서 검증]
    Manager --> Extractor[문장별 MediaPipe tracker]
    Extractor --> Features[canonical74·전체 문장 특징]
    Features --> Model[공유 TCN worker·CTC]
    Model --> Result[CV Result·confidence·질문·QA]
    Result --> Backend
    Backend -->|품질 정책 통과 후| Language[자연어 생성·TTS 담당]
    Backend -->|최종 결과 또는 FALLBACK| Client
```

Backend↔CV는 Protobuf를 사용하는 양방향 gRPC 스트림을 **우선안**으로 제안한다. 외부 STOMP와 내부 gRPC는 서로 다른 전송 계층이다. 설치 의존성·배포 포트·제한값·재연결 동작은 P0에서 backend와 확정한다. CV가 외부 클라이언트마다 STOMP 구독을 직접 관리하는 구조는 만들지 않는다.

- 모델은 worker 시작 시 한 번 로드하고 읽기 전용으로 공유한다. 문장별 좌표·timestamps·tracker·추론 진행 상태만 분리한다.
- 프레임 순서가 맞은 데이터만 해당 문장의 tracker에 넣는다. 서로 다른 사용자/문장에 Holistic 추적 상태를 공유하지 않는다.
- 상태 변경은 문장별 직렬화하고 GPU 추론에는 동시성 제한을 둔다. CPU tracker 작업이 네트워크 ACK를 막지 않게 분리한다.
- 입력 출처는 서버가 `mediapipe`로 부여한다. 클라이언트가 `aihub_openpose`라고 보내 보정 범위를 우회하게 하지 않는다.

## 5. Protobuf 계약 계획

### 5.1 외부 공통 봉투

사용자 지정 필드명과 의미를 유지한다.

- Request: `sessionId`, `sequence:uint64`, `timestamp:string`, `type:enum`, 타입별 `payload`.
- Response: `success`, 성공 시 `data`, 실패 시 `error`. `data`에는 `sessionId`, 서버 응답 `sequence`, `acknowledgedRequestSequence`, `type`, `status`, 타입별 `result`.
- `payload`와 `result`는 JSON blob/임의 object가 아니라 typed message + `oneof`로 설계한다. 별도 `type` enum을 유지한다면 payload 종류와 맞는지 검증한다.
- proto3의 스칼라 값만으로는 0/false와 미제공 상태를 구분하기 어려우므로 `optional` 또는 `oneof` presence를 사용한다. Protobuf wire에서는 JSON `null`을 전송하지 않는다. 예: confidence 미제공은 **필드 미설정 + 상태 enum**으로 표현한다. [공식 presence 설명](https://protobuf.dev/programming-guides/field_presence/)
- `uint64`는 클라이언트 생성 코드의 정확한 정수 표현을 사용한다. JavaScript `Number` 변환으로 순번을 반올림하지 않도록 큰 값 round-trip 계약 검사를 넣는다. 범위를 넘는 값, 0, 감소한 순번을 검증한다.
- 기존 wire field number가 있다면 유지하고 삭제 번호를 재사용하지 않는다. enum의 0은 `UNSPECIFIED`로 두고 미지원 값의 처리를 정한다. [공식 proto3 guide](https://protobuf.dev/programming-guides/proto3/)

Protobuf 본문은 binary로 전송하고 `content-type: application/protobuf`를 연동 값으로 제안한다. STOMP의 `content-length`는 직렬화된 **바이트 수**다. 본문 내부 NUL을 끝으로 오인하지 않도록 binary 송수신을 사용하고, STOMP 프레임 분할·재조립 뒤 Protobuf 한 메시지를 파싱한다. 기존 JSON 문자열 전용 converter는 교체/추가가 필요하다. [STOMP 1.2 본문/헤더 규칙](https://stomp.github.io/stomp-specification-1.2.html#Body)

첨부본의 `/app/translations`, `/user/queue/translations`, 명시적인 구독 순서는 유지 가능한 연동안이다. 다만 기존 JSON validator와 허용 type 목록으로는 v2가 동작하지 않는다. API 버전 협상/별도 destination 중 한 방법을 backend가 선택해 v1과 구분한다. v2는 START_SESSION→SESSION_READY, v1은 `/ready`→READY로 유지하며 둘을 이중 전송하지 않는다. `/app/translations/ready`의 JSON `{}`를 Protobuf 서비스의 필수 단계로 그대로 복사하지 않는다.

### 5.2 SIGN_FRAME payload 제안

| 필드 | 제안 타입 | 의미 |
|---|---|---|
| `utteranceId` | string | 세션 내 한 문장 식별자. 문장 간 CTC 버퍼 분리 |
| `frames` | repeated Frame | 원칙적으로 3프레임/200ms, 마지막 묶음은 1~2개 허용 |
| `Frame.frameIndex` | uint64 | 문장 안에서 1부터 증가하는 원본 프레임 번호 |
| `Frame.capturedAt` | string | ISO 8601 UTC 촬영 시각 |
| `Frame.jpeg` | bytes | JPEG 원본. Base64 중복 인코딩하지 않음 |
| `width`, `height` | uint32 | 실제 decode 결과와 비교할 크기 |
| `fps` | uint32 | 1차 목표 15, 실제 도착/촬영 간격도 별도 확인 |
| `nonManualFeaturesEnabled` | optional bool | 기본 true. false는 질문 분기 비활성화 |
| `domainContext` | string | downstream 문장 생성용 전달 정보; TCN 점수 입력 아님 |

여기서 `SIGN_FRAME`의 복수 프레임 payload는 청크 오버헤드를 줄이기 위한 제안이다. 최종 공통 proto가 단일 프레임으로 정해지면 같은 어댑터가 1개씩 받도록 한다. **모델 추론 단위는 전송 묶음 크기와 무관하게 전체 문장**이다.

JPEG는 실제 크기·채널·decode 성공 여부를 검증한다. 첨부본의 최대 8MiB는 **STOMP 프레임 전체** 기준이며 CV 내부 gRPC 한도는 별도 명시해야 한다. 프레임 수·픽셀 수·decode 후 메모리에도 상한을 둔다. 해상도/회전/좌우 반전 규칙은 문장 안에서 고정한다. 화면 미리보기만 반전하고 모델 입력을 임의 반전하지 않는다.

### 5.3 CV 내부 결과 스케치

아래는 CV 결과 계약의 스케치이며, 완성된 공통 API proto나 확정 field number가 아니다. 실제 파일은 P0에서 `contracts/proto/cv/v1/cv_service.proto` 경로로 새로 만들 것을 제안한다.

```proto
syntax = "proto3";
package sms.cv.v1;

message GlossOccurrence {
  uint32 index = 1;
  string gloss = 2;
  float raw_score = 3;
  optional float confidence = 4;
  uint32 emission_start_model_frame = 5;
  uint32 emission_end_model_frame = 6; // exclusive, CTC 발생 범위
}

message CvResult {
  string session_id = 1;
  string utterance_id = 2;
  uint64 processed_request_sequence = 3;
  bool is_final = 4;
  repeated string glosses = 5;
  repeated GlossOccurrence token_confidences = 6;
  optional float confidence = 7;
  optional bool is_question = 8;
  optional float question_confidence = 9;
  string calibration_status = 10; // 실제 계약에서는 상태 enum으로 구체화
  string question_status = 11;
  string quality_status = 12;
  string input_source = 13;
  string model_version = 14;
  string profile_sha256 = 15;
  float raw_score = 16; // 정답 확률로 표시하지 않음
  optional float question_score = 17; // MediaPipe에서는 실험용 점수
}
```

실제 schema에는 feature/mapping/time-policy 버전, 입력/모델 프레임 수, 관측 FPS, 단계별 지연, fallback 사유와 correlation metadata를 추가한다. `confidence`의 의미는 `sentence_exact_match`로 고정한다. 내부 `predicted_glosses`는 호환 alias이므로 외부 계약에서 `glosses`와 중복 저장할 필요는 없다. CTC emission 범위는 실제 단어 경계/자막 시각으로 확정하지 않는다.

## 6. 요청별 CV 동작

| 공통 Request type | CV 동작 | 관련 공통 Response |
|---|---|---|
| `START_SESSION` | 모델/profile readiness 확인, 세션 자원·정책 초기화. 세션 ID 생성은 backend | `SESSION_READY`, 이후 필요하면 `STATUS` |
| `SIGN_FRAME` | 문장 생성/조회, 프레임 검증·정렬·중복 제거, JPEG→키포인트 누적 | 처리 현황 `STATUS`, 선택적으로 `PARTIAL_RESULT` |
| `CONTROL` | 아래 action 제안에 따라 pause/resume/flush/cancel/mode 처리 | `STATUS`, flush 결과에 따라 최종 결과 또는 `FALLBACK` |
| `END_SESSION` | 남은 문장 flush 여부를 명시적으로 처리하고 worker 정리 | 최종 결과 또는 `FALLBACK` 후 `SESSION_ENDED` |
| `AUDIO_CHUNK` | CV 호출하지 않음. backend가 음성 담당으로 라우팅 | CV가 생성하지 않음 |
| `TEXT_INPUT` | CV 호출하지 않음. backend가 텍스트/아바타 담당으로 라우팅 | CV가 생성하지 않음 |

`SPEECH_TO_SIGN_RESULT`는 음성/텍스트→아바타 담당 결과이며 CV가 생성하지 않는다. `SIGN_TO_SPEECH_RESULT`도 CV가 gloss만으로 직접 전송하지 않고, backend가 downstream의 텍스트·음성을 결합해 공통 봉투로 보낸다. CV는 내부 `CvResult` 또는 품질/처리 실패 사유를 반환한다.

### CONTROL payload 제안

| action | 동작 |
|---|---|
| `PAUSE` | 활성 문장이 있으면 먼저 FLUSH 또는 CANCEL을 명시하도록 요구한다. 문장 중간의 긴 시간을 잘라 붙이지 않음 |
| `RESUME` | 새 문장으로 재개, tracker/time origin 초기화. 기존 문장과 자동 연결하지 않음 |
| `FLUSH` | `utteranceId`, `lastSignRequestSequence`, `lastFrameIndex`로 입력 경계를 고정하고 전체 문장 확정 |
| `CANCEL` | 해당 문장 작업 취소·버퍼 폐기·상태 확정. 음성 생성으로 넘기지 않음 |
| `CHANGE_MODE` | backend 책임. 기존 문장 flush/cancel 종료 후 CV 자원 정리 |

CONTROL action 이름과 필드는 공통 계약에서 확정할 항목이다. 세션 종료가 문장 flush를 포함하는지 명시해 종료 버튼 없이 마지막 입력이 사라지지 않도록 한다. 이미 처리 중인 문장은 결과 완료 또는 명시적 취소가 정해진 뒤 SESSION_ENDED를 보낸다.

## 7. 세션·문장 상태와 순번

CV 내부 상태 제안은 `IDLE → RECEIVING → FINALIZING → FINALIZED`이며, 대안 종료는 `CANCELLED/FAILED`다. 이 이름은 미제공된 공통 `status` enum의 확정값으로 간주하지 않는다. backend가 공통 enum으로 매핑한다.

### 7.1 sessionId와 utteranceId

`START_SESSION`은 여러 문장이 오갈 통역 세션을 만든다. CV는 `(sessionId, utteranceId)`로 문장 버퍼를 분리한다. 첨부본의 한 문장 `requestId`는 `utteranceId`로 매핑하고 STOMP `connectionId`를 sessionId로 대체하지 않는다. 재연결 시 세션 소유권·복구 가능 여부는 backend가 검증한다.

`utteranceId` 추가가 불가능하다면 한 세션=한 문장으로 명시해야 한다. 현재 제안은 여러 문장을 지원하는 전자다. 이 선택을 암묵적으로 처리하지 않는다.

### 7.2 세 종류의 순번

1. **Request.sequence:** START/CONTROL/AUDIO를 포함하는 세션별 공통 요청 순번. 최초 START sequence=1, 다음 요청부터 증가한다. 실패한 START 재시도도 처리 가능한 backend idempotency 규칙을 별도로 정한다.
2. **Response.sequence:** backend가 모든 응답 이벤트에 부여하는 독립 순번. PARTIAL 숫자를 Request.sequence로 재사용하지 않는다.
3. **Frame.frameIndex:** 특정 문장에 속하는 촬영 프레임 순번. tracker 입력 순서와 문장 완결성을 검사한다.

`acknowledgedRequestSequence`는 backend가 수신·검증을 확인한 공통 요청의 연속 watermark로 제안한다. 이는 AI가 처리를 끝낸 프레임 번호가 아니다. CV 결과에는 별도로 `processedRequestSequence`를 둔다. backend가 다른 ACK 의미를 채택하면 이를 명시적으로 수정한다. 저장 보장을 뜻하는 ACK는 DB commit 이후에만 진행한다.

신규 Response enum에는 ACK가 없으므로 별도 ACK 이벤트를 임의 추가하지 않는다. 저장/수신 확인이 필요하면 `STATUS.result`에 acknowledgement 의미와 상태를 정의하는 안을 합의한다. STOMP RECEIPT를 DB 저장/AI 처리 완료로 해석하지 않는다.

### 7.3 중복·순서 역전·재연결

- 같은 문장/요청/프레임의 동일 payload 재전송은 한 번만 tracker·모델에 반영한다. 같은 식별자에 다른 bytes가 오면 충돌 오류를 반환한다.
- 순서가 앞선 프레임은 제한된 reorder buffer에 보관한다. 누락 프레임을 건너뛰고 tracker를 진행한 뒤 과거 프레임을 끼워 넣지 않는다.
- FLUSH는 지정한 frameIndex까지 준비되고 관련 수신 작업이 완료된 후 확정한다. `1..lastSignRequestSequence`가 모두 SIGN_FRAME이어야 한다고 검사하면 CONTROL/다른 입력 때문에 오판하므로 금지한다.
- 누락된 요청은 backend의 전체 sequence 기록으로, 누락된 문장 프레임은 frameIndex로 검사한다. 기한 내 복구 실패 시 해당 문장을 확정하지 않는다.
- FLUSH 이후 프레임 추가는 거절하고 중복 FLUSH에는 같은 최종 결과를 재사용한다. 최종 처리와 취소의 경쟁은 문장별 lock/generation ID로 정리한다.
- CV worker 재시작 시 in-memory tracker 복구를 가장하지 않는다. backend에 보존된 전체 문장 JPEG가 있으면 순서대로 재생하고, 없으면 재입력 가능한 종료 사유를 반환한다.

## 8. 실제 CV 처리와 시간 정책

1. **수신/검증:** backend에서 넘어온 세션·문장·순번·촬영 시각과 JPEG metadata 검증.
2. **추출:** 문장별 Holistic로 순서대로 처리. RGB 변환, pose visibility 적용, `mediapipe-canonical74-v2`, 픽셀 상당 xy와 landmark mask 생성.
3. **시간 처리:** 절대 UTC는 원본 문자열/정수 시간으로 보존하고 첫 문장 촬영 시각을 뺀 상대 seconds로 변환한다. 큰 epoch timestamp를 float32로 저장해 67ms 간격이 사라지게 하지 않는다.
4. **버퍼:** raw xy/mask/상대 시각을 저장한다. 전체 JPEG는 복구/보관 정책이 없으면 CV에서 불필요하게 중복 저장하지 않는다.
5. **문장 종료:** 목표 15fps로 시간 샘플링한 뒤 기존 `sentence_features`로 전체 문장을 변환한다. 465차원과 time mask/landmark mask의 의미를 유지한다.
6. **시간축 복원:** 기존 `restore_training_timebase`로 30fps 모델 시간축을 만들고 delta·local/geometry를 재계산한다. 새로운 영상 정보를 복구했다고 표현하지 않는다.
7. **인식/후처리:** TCN+greedy CTC, 단어/문장 점수, 별도 질문 분기, 품질 상태 생성.
8. **반환/해제:** CV protobuf 변환, 호출자에게 최종 결과를 캐시하고 문장 tracker/buffer를 정리한다.

네트워크 도착 시각으로 촬영 간격을 덮어쓰지 않는다. UTC는 촬영 추적, 서버 monotonic clock은 처리 지연 측정에 사용한다. 낮은 실제 FPS·긴 촬영 공백을 15fps라고 표기하고 프레임을 복제하지 않는다. 현재 시간축 복원은 고정 2배 배열을 사용하므로 불규칙/저FPS 입력의 장시간 공백까지 보정하지 못한다. 공백·속도 이상은 QA로 처리하고 허용 오차는 리플레이 실측으로 정한다.

현재 코드의 파일 영상 추출기를 매 청크마다 호출하거나 MediaPipe를 프레임마다 재생성하지 않는다. 영상 파일 extractor는 로컬 회귀 비교용으로 유지하고, JPEG stream extractor와 공통 landmark 변환 함수를 공유한다.

## 9. confidence·질문·표정 calibration 정책

### 9.1 현재 confidence의 적용 범위

- TCN 문장 confidence는 전체 gloss 배열 완전 일치의 보정 추정이다. 토큰 평균, 자연어 번역 정답률, 전체 서비스 성공 확률과 구분한다.
- **OpenPose 평가 경로:** TCN seed42 기존 threshold=0.99. 전체 Test 1,187건 중 909건 수락, 904건 완전 일치. 이 조건은 새로운 입력 일반화 보장이 아니다.
- **MediaPipe 웹캠 경로:** 기존 OpenPose 보정기의 문장/토큰 confidence를 반환하고 `calibration_status=transferred_openpose15_unvalidated`를 표시한다. raw_score를 confidence에 복사하거나 출처 태그를 바꾸지 않는다.
- 첨부본의 0.60은 서비스 초안값이다. 0.99를 0.60으로 내리거나 null을 0/1로 바꿔 수락률을 맞추지 않는다. 향후 다른 정책은 개발 데이터의 coverage/정확도 곡선으로 평가한다.

### 9.2 1차 서비스 품질 정책 제안

| CV 상태 | Backend에 전달할 판단 | 외부 응답 제안 |
|---|---|---|
| `invalid_input` / 빈 gloss / 손·어깨 관측 부족 | 최종 통역 확정 불가 | `FALLBACK`, 입력 품질 사유 |
| OpenPose 검증 입력, confidence < 0.99 | 검토 필요 | 정확도 우선 모드에서 `FALLBACK` |
| OpenPose 검증 입력, confidence ≥ 0.99, QA 통과 | CV 단계 통과 | downstream 처리 후 `SIGN_TO_SPEECH_RESULT` 가능 |
| MediaPipe, 보정 범위 밖 | 기존 보정기의 추정 confidence와 미검증 정보 반환 | 미검증만으로 차단하지 않음. QA/기존 threshold에 따라 CV_RESULT 또는 FALLBACK |
| 질문 관측 불가/분석 비활성 | 질문 정보 미제공 | gloss 통과 여부와 분리; 질문 어미를 강제하지 않음 |

**현재 사용자 결정:** MediaPipe confidence 검증은 사용자(CV 담당자)의 단순 후속 고려사항이다. confidence 반환·API 연동의 필수 선행조건이나 미검증 상태만의 차단 조건으로 두지 않는다. 기존 보정기의 추정값을 제공하고 검증 상태를 함께 표시한다. 이 변경은 MediaPipe 정량 검증 완료를 뜻하지 않는다. [implementation_problem.md](implementation_problem.md)에 담당·현재 정책·추후 검토 방법을 기록했다.

`FALLBACK`은 처리 가능한 품질 결과이므로 `success=true`로 제안하고, 처리 오류는 `ERROR(success=false)`로 구분한다. `observedConfidence`가 없을 수 있으므로 protobuf presence + reason을 사용한다. 공통 result schema에 이를 표현할 필드가 필요하다. 내부 reason 예시는 `INSUFFICIENT_LANDMARKS`, `EMPTY_RECOGNITION`, `LOW_CONFIDENCE`, `UNCALIBRATED_DOMAIN`이며 확정된 외부 error code가 아니다.

### 9.3 is_question

현재 질문 분류기는 얼굴 시간 변화의 경량 로지스틱 모델이다. Test TP15/FP20/FN16/TN1135, 양성 F1=45.45%다. 전체 질문 279개 중 다중 gloss 질문은 2개이며 Test 질문은 모두 단일 gloss다. 일반 문장 의문문 이해 성능으로 해석하지 않는다.

- API에는 optional `isQuestion`, 질문 점수/보정 상태를 함께 전달한다. gloss confidence와 곱하거나 둘 중 하나로 대체하지 않는다.
- MediaPipe에서도 유효한 질문 예측/점수를 반환하고 전이/미검증 상태를 표시한다. 질문 모델은 TCN 선택과 독립적이다.
- `nonManualFeaturesEnabled=false`이면 질문 결과를 미제공 + `disabled`로 설정한다. 현재 `enriched_result`에는 이 스위치가 없으므로 서버 어댑터/후처리 옵션을 추가해야 한다.
- 이 옵션 때문에 gloss 모델 입력의 얼굴 20개 점을 지우지 않는다. 학습 때 사용한 465차원 feature 계약은 유지한다. 얼굴 분석 자체를 금지하는 의미로 합의한다면 별도 feature/model 평가가 필요하다.
- 질문 분류기 오답이 전체 통역 문장의 의미를 강제로 바꾸지 않게 downstream에 보조 정보로 전달한다.

### 9.4 CALIBRATION_PROGRESS의 의미

API의 **사용자 표정 calibration**과 이미 수행한 **통계적 confidence 보정**은 다른 작업이다. 현재 코드에는 무표정 기준 수집·완료 판정·개인별 표정 보정이 구현돼 있지 않다. 질문 feature의 첫 구간도 무표정이라고 가정하지 않는다.

1차 구현은 `SESSION_READY.result.capabilities`에 `personalExpressionCalibration=false`, 지원 여부/상태를 명시하는 확장을 제안한다. 지원하지 않는 기능의 100% 완료 이벤트를 만들지 않고 CALIBRATION_PROGRESS는 생략한다. 모든 세션에서 이 이벤트가 필수라면 backend와 `NOT_SUPPORTED/SKIPPED` 표현을 먼저 합의한다.

후속 구현은 사용자 중립 표정 수집 → 관측 품질 확인 → baseline 저장 → 진행 이벤트 → 개인화 feature 평가 순서다. 이로 인해 feature 분포가 바뀌면 질문 분류기/보정기를 다시 검증해야 한다. 중립 표정 몇 초를 찍었다고 OpenPose confidence가 MediaPipe에서 보정되는 것은 아니다.

## 10. PARTIAL_RESULT와 최종 결과의 경계

배포 TCN checkpoint는 **noncausal**이고 dilation `[1,2,4,8,16,32]`, kernel=3, 6 blocks다. 모델 코드상 receptive field는 253개 모델 프레임, 약 8.43초 범위다. 전처리/CTC도 전체 문장 기준이므로 3프레임 청크를 각각 최종 인식한 뒤 이어 붙이면 기존 벤치마크와 다른 시스템이 된다.

- **P1 기본:** 수신 중에는 추출 진행/처리량 STATUS를 보내고 FLUSH 후 전체 문장을 한 번 확정한다. 공통 Response enum에 PARTIAL_RESULT가 있어도 매 청크 전송을 필수로 가정하지 않는다.
- **P2 선택:** 누적된 전체 prefix를 읽기 전용 snapshot으로 재추론해 임시 gloss를 보낸다. `SentenceSession.finish()`는 reset하므로 preview 용도로 직접 호출하지 않는다. `predict_preview()` 또는 별도 버퍼 snapshot 경로를 만든다.
- preview는 미리 정한 간격으로 제한하고 backlog가 있으면 오래된 preview 작업을 합친다. **원본 프레임과 최종 추론은 버리지 않는다.** 최종 작업이 preview보다 우선한다.
- `isFinal=false`, `utteranceId`, `processedRequestSequence`, `resultRevision` 제안을 포함한다. 같은 문장 안에서 오래된 결과를 폐기하고 확정 결과 이후 preview를 보내지 않는다.
- 사용자 요청으로 prefix에도 기존 보정기의 confidence 추정값을 제공하고 `PARTIAL_NOT_CALIBRATED`/`is_final=false`를 표시한다. 최종 문장 정확도의 보장값으로 표현하지 않는다.
- CV의 임시 gloss를 자연스러운 `partialText`로 직접 번역했다고 표기하지 않는다. 텍스트 생성이 필요하면 downstream 별도 책임으로 연결한다.

STOMP 실시간 수신과 진정한 causal gloss 인식은 구분한다. 후자가 반드시 필요해지면 causal/streaming 학습·평가를 별도 과제로 잡는다. 이번 연동만을 위해 기존 TCN 전체 재학습을 선행 조건으로 삼지 않는다.

## 11. 오류·제한·성능 계획

### 오류와 품질 실패

| 상황 | CV 내부 처리 | 공통 API 매핑 담당/제안 |
|---|---|---|
| 손상 JPEG·잘못된 크기·timestamp 역전 | tracker 투입 전 거절 | backend `ERROR`; 확정 error code 필요 |
| 누락 프레임/순번 충돌 | 복구 대기 또는 문장 실패 | backend sequence 오류 정책 |
| 손/얼굴 미검출 | 관측 mask 유지, 문장 QA·질문 unavailable | `FALLBACK` 또는 부분 기능 미제공 |
| 모델/profile hash 불일치 | worker readiness 실패 | SESSION_READY 성공을 보내지 않음 |
| worker 단절·예외·deadline 초과 | 취소/정리, 중복 결과 방지 | backend `ERROR`; 첨부본의 AI_SERVER_UNAVAILABLE/PROCESSING_TIMEOUT 연동 제안 |
| 문장 길이/메모리/큐 한도 초과 | 조용히 자르지 않고 종료 사유 전달 | 합의된 제한 오류/재입력 안내 |

명세에서 enum으로 확정되지 않은 status/reason/code는 계획 단계 제안이다. 임의 문자열을 현행 API 지원값으로 문서화하지 않는다. no_sign/OOV를 QA가 완전히 탐지한다고 주장하지 않는다.

### 자원과 STATUS

최대 활성 세션, 문장 길이/프레임 수, JPEG 누적 bytes, reorder buffer, worker queue, 유휴 TTL을 설정화한다. 현재 CLI의 `max_frames=18000`을 운영 한도로 그대로 복사하지 않는다. P1에서 제한값을 설정하고 경계 테스트를 마쳐야 하며, 초과 시 처리 정책을 공개한다.

STATUS에는 수신/추출 완료 watermark, backlog, 목표/관측 FPS, 제한 도달 여부를 제안한다. 권장 전송 속도는 정상 상태 15fps다. 과부하 때 임의의 더 낮은 FPS로 계속 인식하도록 유도하면 평가 조건이 달라지므로 세션 수 제한/일시 정지/재시도 정책을 우선한다. 저FPS 서비스는 별도 평가 후 지원한다.

### 3초 목표의 측정

TCN의 GPU CV 후처리 포함 p95 약 13.64ms는 RAM 특징 이후의 단일 요청 실험이다. JPEG decode/MediaPipe/대기/새 서비스 어댑터/LLM/TTS/네트워크를 포함하지 않는다.

수신 중 MediaPipe 추출을 선행해 FLUSH 시점의 잔여 작업을 줄인다. `FLUSH 수신 → 누락/진행 작업 barrier → 최종 특징/TCN/후처리 → CV 반환 → downstream 완료`를 단계별 monotonic timer로 측정한다. CV에는 downstream 예산을 남기는 내부 deadline을 P1 실측 후 배정한다. 현재 임의의 200~400ms를 측정값으로 넣지 않는다.

평가는 문장 길이별·동시 세션별 p50/p95, queue wait, 추출 FPS, QA/FALLBACK 비율, CPU/GPU/RAM peak를 포함한다. `processingLatencyMs`는 backend의 FLUSH 수신부터 최종 응답 전송까지로 정의하는 안이다. 클라이언트 첫 음성 재생까지의 지연은 별도 지표다.

## 12. 구현 순서와 산출물

아래 표는 원래 개발 순서다. 실제 생성 경로와 현재 완료 상태는 0장 및 서비스 연결 안내를 따른다. 학습·배포 runtime과 별도 어댑터를 나눠 기존 실험 재현성을 보존했다.

| 단계 | 할 일 | 산출물 제안 | 완료 조건 |
|---|---|---|---|
| P0 계약 동결 | v2 envelope, SIGN_FRAME/CONTROL, utterance, ACK, presence, 버전/오류/제한 합의 | `contracts/proto/cv/v1/cv_service.proto`, 공통 proto와 매핑 문서 | Python/backend/클라이언트 binary 왕복, optional false/0/미제공 구분 |
| P1-A 추출기 | JPEG stream→canonical74, 문장 tracker/time 처리 | `ai/src/cv_pipeline/stream_extractor.py` | 순차 JPEG와 파일 리플레이 좌표·순서·출처 검증 |
| P1-B 문장 관리 | 세션/문장 격리·dedup·reorder·FLUSH·cancel·공유 모델 | `stream_session.py`, `inference_worker.py` | 중복/역전/종료 경합에도 최종 결과 한 번 |
| P1-C 서비스 | Protobuf 어댑터·deadline·readiness·품질 결과 변환 | `cv_service.py`, 설치 extra/설정 | backend 없이 CV 단독 리플레이, backend 연동 후 봉투 매핑 |
| P1-D 정책 연결 | confidence 추정값/미검증 표시, 질문 disabled, fallback/확정 분기 | `result_adapter.py`, 정책 설정 | 기존 보정기로 계산·출처 유지, 미검증만으로 차단 안 함 |
| P2 preview | 누적 prefix 재추론·revision·최종 우선 처리 | preview worker와 PARTIAL 계약 | 오래된 preview 폐기, 확정 뒤 partial 없음 |
| P3 도메인 검증 | MediaPipe 영상 평가/보정, 필요 시 질문 개선 | 새 버전의 evidence/profile/보고서 | 개발·보정·Test 분리 후 coverage/오류율/질문 지표 공개 |

P1-A/B는 P0의 입력 계약 초안으로 독립 구현할 수 있지만 P1-C 연동/릴리스는 동결 계약을 따라야 한다. P3는 웹캠 자동 확정 품질을 개선하는 후속 단계이며, 현재 마감 조건인 OpenPose 재평가만으로 대체할 수 없다. MediaPipe confidence 정량 검증은 CV 담당자의 단순 후속 고려사항이며, 현재 반환·연동을 차단하는 조건으로 두지 않는다.

## 13. 검증과 인수 기준

실제 실패를 확인할 수 있는 계약·통합 검사를 작성한다. 기존 176개 회귀 검사는 이전 runtime 검증이며 새 서비스 검사를 이미 통과했다는 의미가 아니다.

1. **계약:** Protobuf binary 안의 NUL, 분할 STOMP 프레임, 잘못된 payload/type 조합, confidence 미제공/0, 질문 미제공/false, uint64 큰 값, schema 버전 불일치.
2. **프레임:** 3장 묶음과 마지막 1~2장, 동일 재전송·충돌 bytes·역순 도착·손상 JPEG·잘못된 크기·시각 역전·낮은 FPS·긴 공백·픽셀 제한.
3. **상태:** 동시 두 사용자/두 문장의 tracker 격리, FLUSH 중 재전송/종료/취소, 중복 FLUSH, 종료 후 늦은 프레임, worker 재시작 리플레이, TTL 해제.
4. **기존 추론 보존:** 같은 canonical 특징과 frozen profile을 넣으면 기존 TCN gloss·confidence·질문 판정과 일치. 새 어댑터 배선 때문에 모델 점수를 바꾸지 않음.
5. **카메라 도메인:** 동일 JPEG를 시간순 스트림 처리했을 때 문장 전체 로컬 MediaPipe 경로와 비교. OpenPose 점수와 동일해야 한다고 요구하지 않음. 실제 손/얼굴 미검출을 포함한 fallback 동작 검증.
6. **정책:** MediaPipe confidence 수치와 미검증 상태 동시 제공, `nonManualFeaturesEnabled=false`에서 질문 미제공, calibration 미지원 광고, `needs_review`가 자동 음성 확정으로 흘러가지 않는지 backend 통합 확인.
7. **지연/부하:** 사전 합의한 장비·문장 길이·동시성에서 p50/p95·추출 FPS·queue/memory peak. JPEG 수신→CV와 FLUSH→최종 응답을 구분. 최종 음성 응답 검증은 downstream 담당과 수행.

완료 판정은 **“실제 프레임으로 상태·순서·품질 결과가 계약대로 동작함”**과 **“MediaPipe 자동 통역 품질이 충분함”**을 나누어 기록한다. 현재 사용자 결정에 따라 두 번째는 CV 담당자의 단순 후속 고려사항으로 남기고 confidence 반환·연동을 진행한다. 첫 번째 검증을 두 번째 품질 검증으로 바꿔 보고하지 않는다.

## 14. 인수인계 및 문서 관리

이 파일은 현재 개발에 필요한 계획이므로 root에 유지한다. 구현되면 단계별 상태와 실제 생성 파일/검증 근거를 추가하고 `ai_cv.md`에서 참조한다. 새 실험 결과만 `bench_mark_final.md`에 추가하고 계획값을 측정값으로 섞지 않는다.

시행착오 문서·완료된 과거 설계·비실행 샘플은 `cv_ai_ignore/`로 보관한다. 공통 proto·서비스 runtime·배포 정책은 실행에 필요한 자산이므로 ignore 폴더로 이동하지 않는다. 원본 checkpoint/profile/실험 evidence는 덮어쓰지 않는다.
