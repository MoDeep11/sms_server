# BE–AI 번역 계약

`proto/sms/ai/v1/sms_ai.proto`는 Backend가 입력 요청(`request_id`) 단위 미디어를 AI에 보내고 최종 결과 하나를 받는 client-streaming gRPC 계약이다. 외부 WebSocket ACK와 합성 음성 URL 생성은 Backend 책임이다.

## 흐름

```text
FE ─VIDEO_CHUNK(0.2초)─▶ BE ─DB 저장·ACK─▶ AI (청크 즉시 전달)
FE ─COMMIT─────────────▶ BE ─Commit + half-close─▶ AI 최종 처리 ─▶ StreamResponse 1개
```

## 스트림과 입력 요청

- 입력 요청 하나마다 `TranslateStream` 호출 한 번을 사용한다. `commit`은 FE 입력 구간의 종료 신호이며 BE는 문장 경계를 판단하지 않는다. 메시지 순서는 `start_request` 하나 → 해당 모드 청크(`sequence` 1부터 1씩 증가) → `commit` 하나 → BE half-close다.
- 같은 통역 세션의 여러 입력 요청은 각각 다른 스트림이다. 앞 입력 요청의 응답을 기다리는 동안 다음 입력 요청의 스트림을 열 수 있다. MVP에서는 한 세션에서 입력을 받는 요청이 한 번에 하나다.
- `locale`·`domain_context`는 proto처럼 청크마다 온다. AI 오케스트레이터가 입력 요청의 첫 청크 값으로 고정해 모든 모듈에 넘긴다. 이후 청크에 다른 값이 오면 오류로 보지 않고 경고 로그를 남긴 뒤 무시한다. `StartRequest`에는 `mode`만 있다.
- 응답은 `final_result`, `fallback_result`, `error` 중 정확히 하나다.
- AI는 청크를 모아 두거나 도착할 때마다 MediaPipe 추출 같은 처리를 미리 할 수 있다. 이는 AI 내부 선택이며 계약에는 영향이 없다. COMMIT부터 결과까지 3초 목표를 위해 미리 처리하는 방식을 권장한다.

## 오류와 중단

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

## 재전송

- 응답 전에 `UNAVAILABLE` 등으로 스트림이 끊기면 BE는 새 스트림을 열고 같은 `request_id`로 `start_request`부터 DB의 청크 1..n을 다시 보낸다. FE `COMMIT`을 이미 받은 입력 요청이면 commit도 보낸다.
- AI는 스트림 사이에 상태를 남기지 않는다. 새 스트림의 같은 `request_id`도 처음부터 다시 처리한다.
- 이 방식은 RPC 간 중복 추론을 막는 exactly-once 실행을 보장하지 않는다. BE는 중복 결과 저장과 FE 중복 응답을 막도록 요청 상태를 관리한다.

## Fallback과 신뢰도

- `confidence`는 선택이다. 모델이 제공하지 않으면 비워 두며 BE는 값을 지어내지 않는다.
- `LOW_CONFIDENCE`는 보정된 신뢰도가 있고 기준값이 설정됐을 때만 쓴다. 후보 기준값은 0.60이지만 모델별 보정을 확인하기 전까지 기본은 꺼짐이다.
- 인식 결과가 비었거나 입력 품질이 나빠 결과를 만들 수 없으면 `POOR_INPUT_QUALITY`다.
- `FallbackResult.message`는 기본 안내 문구이며 FE에 보낼 최종 문구는 BE가 정할 수 있다.
- `confidence`는 `float`(단정밀도)다. 0.95가 0.949999988…로 바뀌므로 BE는 FE JSON에 넣기 전에 소수 셋째 자리로 반올림한다. 기준값 비교는 AI 한 곳에서만 하며 BE는 다시 비교하지 않는다.

## 파이프라인과 크기

- SIGN_TO_SPEECH: JPEG → MediaPipe → CV(gloss) → LLM(자연어 문장) → TTS(WAV). `FinalResult.text`는 LLM 문장이며 gloss는 응답에 넣지 않는다.
- SPEECH_TO_TEXT: Audio → STT. `speech`는 채우지 않는다.
- 생성되는 Java 클래스 중 `VideoChunk`, `AudioChunk`, `VideoFrame`, `FinalResult`, `FallbackResult`, `TranslationMode`는 BE `translation.protocol`·`shared`의 클래스와 이름이 같다. BE 매퍼에서는 import alias(예: `import modeep.contracts.ai.v1.VideoChunk as GrpcVideoChunk`)를 쓴다.
- 요청·응답의 단일 메시지 최대 크기는 STOMP와 같은 8 MiB이며 양쪽 채널 옵션을 동일하게 설정한다.
- AI가 중간 결과를 보내지 않으므로 BE는 FE에 `PARTIAL`을 보내지 않는다. FE 명세도 이에 맞춰 조정해야 한다.

팀 API 명세서와 달리 buf STANDARD를 위해 enum 값에 enum 이름 접두사를 붙인다. TTS는 입력용 `AudioEncoding`을 재사용하지 않고 WAV만 가진 `SpeechEncoding`을 쓴다. 서비스가 명세의 `StreamRequest`와 `StreamResponse` 이름을 유지하므로 buf의 `RPC_REQUEST_STANDARD_NAME`, `RPC_RESPONSE_STANDARD_NAME` 규칙만 예외로 둔다.

## Mock AI 서버 로컬 실행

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
