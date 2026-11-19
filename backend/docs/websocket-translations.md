# 클라이언트 변환 STOMP WebSocket

## 연결과 메시지 경로

| 용도 | 경로 |
| --- | --- |
| WebSocket 연결 | `/ws/v1/translations` |
| 응답 구독 (SUBSCRIBE) | `/user/queue/translations` |
| READY 요청 (SEND) | `/app/translations/ready` |
| 변환 요청 (SEND) | `/app/translations` |

연결 Query는 `mode=SIGN_TO_SPEECH|SPEECH_TO_TEXT` 하나다.
잘못된 Query는 HTTP 400, 허용하지 않은 Origin은 HTTP 403으로 거절한다.

**기존 raw WebSocket 클라이언트와 호환되지 않는다.** 연결 후 STOMP CONNECT → CONNECTED → 응답 구독 → READY 요청 순서로 진행한다. READY는 HTTP Upgrade 직후 자동 전송되지 않는다. READY 요청 본문은 `{}`를 사용한다.

변환 요청은 기존 `VIDEO_CHUNK`, `AUDIO_CHUNK`, `COMMIT` JSON을 STOMP SEND 본문으로 보낸다. 응답은 STOMP MESSAGE의 JSON 본문에 담긴다. 모든 응답은 요청한 연결에만 전달되며, 다른 연결이나 브로커 내부 경로를 직접 구독·송신하는 요청은 거절한다.

## 클라이언트 예시

아래는 `@stomp/stompjs`를 사용하는 클라이언트 예시다. 서버에는 새로운 의존성을 추가하지 않았다.

```javascript
import { Client } from '@stomp/stompjs';

const client = new Client({
  brokerURL: 'ws://localhost:8080/ws/v1/translations?mode=SPEECH_TO_TEXT',
  splitLargeFrames: true,
  maxWebSocketChunkSize: 16 * 1024,
  onConnect: () => {
    client.subscribe('/user/queue/translations', ({ body }) => {
      const message = JSON.parse(body);
      console.log(message);
      if (message.type === 'READY') {
        client.publish({
          destination: '/app/translations',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({
            type: 'AUDIO_CHUNK', requestId: crypto.randomUUID(), sequence: 1,
            timestamp: new Date().toISOString(),
            input: {
              capturedAt: new Date().toISOString(), encoding: 'PCM_S16LE',
              sampleRateHz: 16000, channels: 1, durationMs: 1000,
              contentBase64: btoa(String.fromCharCode(...new Uint8Array(32000)))
            }
          })
        });
      }
    });
    client.publish({ destination: '/app/translations/ready', body: '{}' });
  },
  onStompError: frame => console.error('STOMP 연결 오류', frame.headers.message),
  onWebSocketError: () => console.error('WebSocket 전송 오류')
});
client.activate();
// 화면 종료 시 await client.deactivate();
```

## Mock 응답 모드 (클라이언트 연동용)

`translation.mock.enabled=true`(환경 변수 `TRANSLATION_MOCK_ENABLED`, 현재 기본값 `true`)이면 DB 저장·AI 처리 없이 검증을 통과한 요청마다 가짜 응답을 보낸다. 형식이 잘못된 요청은 mock에서도 그대로 `ERROR`를 받는다. 실제 처리로 돌리려면 `TRANSLATION_MOCK_ENABLED=false`로 실행한다.

| 요청 | 응답 순서 |
| --- | --- |
| `AUDIO_CHUNK` / `VIDEO_CHUNK` (sequence=n) | `ACK`(`RECEIVING`, n) → `PARTIAL` (`processedSequence`=n, 단어 n개까지의 문장) |
| `COMMIT` (lastSequence=n) | `ACK`(`PROCESSING`, n) → `FINAL` |

- 음성→텍스트 문장: `안녕하세요 오늘 날씨가 정말 좋네요` (FINAL은 끝에 `.`)
- 수어→음성 문장: `저는 내일 병원에 가고 싶습니다` (FINAL에 `speech.audioUrl`=`https://example.com/mock/audio/{requestId}.mp3` 포함, 실제 파일 없음)
- 신뢰도는 PARTIAL 0.82, FINAL 0.95 고정이다. `FALLBACK`은 보내지 않는다.
- 상태를 저장하지 않으므로 중복 청크(`duplicate`)·`SEQUENCE_GAP` 검사와 재전송 동작은 mock에서 재현되지 않는다.

## 현재 구현 범위

아래는 mock을 끈 실제 처리 기준이다.

음성 청크(`AUDIO_CHUNK`)와 수어 프레임 묶음(`VIDEO_CHUNK`)은 PostgreSQL에 커밋한 뒤 `ACK`를 보낸다. 수어 프레임 묶음은 S3 연결 전까지 `sign_frame_batch.frame_data`(bytea)에 한 행으로 저장한다. `COMMIT` 뒤 AI 결과는 `FINAL`·`FALLBACK`·`ERROR`로 같은 연결에 보낸다. `PARTIAL`은 아직 구현 전이다. 잘못된 JSON·필드·미디어는 JSON `ERROR` 응답을 보낸다. STOMP RECEIPT는 저장 성공을 의미하지 않는다.

| 응답 | 의미 | 클라이언트 동작 |
| --- | --- | --- |
| `ACK` (`status=RECEIVING`) | `acknowledgedSequence` 청크가 DB에 저장됨. 재전송이면 `duplicate=true` | 그 청크는 버려도 된다 |
| `ERROR` `STORAGE_UNAVAILABLE` | 저장 실패. 저장되지 않음 | 같은 청크를 다시 보낸다 |
| `COMMIT` 후 `ACK` (`status=PROCESSING`) | 1..`lastSequence` 모두 저장되어 최종 처리 시작 | 결과를 기다린다 |
| `COMMIT` 후 `ERROR` `SEQUENCE_GAP` | 빠진 번호가 있음. `details.missingSequences`(최대 20개) 제공 | 빠진 청크를 보낸 뒤 COMMIT |
| `FINAL` / `FALLBACK` | 처리 결과 | 같은 `requestId`로 다시 COMMIT하면 `ACK`(`PROCESSING`)만 오고 결과는 다시 보내지 않는다 |
| 결과 `ERROR` (`retryable=true`) | AI 처리 실패 (`MODEL_UNAVAILABLE`, `PROCESSING_TIMEOUT` 등) | 같은 `requestId`로 COMMIT을 다시 보내면 저장된 청크로 처음부터 다시 처리한다. 청크는 다시 보내지 않아도 된다 |
| 결과 `ERROR` (`retryable=false`) | 다시 처리해도 같은 결과 | 같은 `requestId`로 COMMIT하면 같은 `ERROR`를 다시 받는다. 새 입력은 새 `requestId`로 보낸다 |

연결이 끊기면 같은 `requestId`로 재연결해 ACK를 받지 못한 청크만 다시 보내면 된다. 끊긴 연결의 AI 처리는 취소되고, 재연결 뒤 BE가 AI 스트림을 새로 열어 DB에 저장된 청크 1..n부터 다시 보낸다. 모든 청크가 이미 ACK됐다면 COMMIT만 보내면 된다. 저장 보존 기간은 `TRANSLATION_STORAGE_RETENTION_HOURS`(기본 24시간)이다.

재전송에 필요한 값(음성의 메시지 시각·캡처 시각·locale·domainContext, 수어의 메시지 시각·fps·비수지 신호 사용 여부·domainContext)은 청크와 함께 저장한다. 이 열이 생기기 전에 저장된 행은 받은 시각, `ko-KR`, 15fps, 비수지 신호 사용으로 채워 보낸다. dev(`ddl-auto: update`)는 열이 자동으로 추가되지만 prod(`ddl-auto: validate`)는 배포 전에 아래를 실행해야 한다.

```sql
ALTER TABLE speech_audio_chunk
    ADD COLUMN sent_at timestamp(6) with time zone,
    ADD COLUMN captured_at timestamp(6) with time zone,
    ADD COLUMN locale varchar(35),
    ADD COLUMN domain_context text;
ALTER TABLE sign_frame_batch
    ADD COLUMN fps integer,
    ADD COLUMN sent_at timestamp(6) with time zone,
    ADD COLUMN non_manual_features_enabled boolean,
    ADD COLUMN domain_context text;
```

- `TranslationWebSocketConfig`: STOMP endpoint, 연결 검사, 내장 simple broker, 경로 제한
- `TranslationStompController`: `@MessageMapping`, 연결별 `@SendToUser(broadcast = false)`, 예외 응답
- `TranslationService`: 입력 파싱·검증, 음성 청크 저장 후 ACK, COMMIT 누락 검사
- `SpeechAudioService`: 음성 청크 JPA 저장, COMMIT 시 빠진 번호 확인
- `SignFrameService`: 수어 프레임 묶음 JPA 저장, COMMIT 시 빠진 번호 확인 (음성과 같은 규칙)
- `dto/`: 요청·응답 DTO (클래스당 한 파일. 공통은 `dto`, 클라이언트→서버는 `dto/request`, 서버→클라이언트는 `dto/response`)

별도 세션 맵·스레드풀·대기열은 만들지 않는다. Spring이 STOMP 연결·구독과 종료 시 정리를 담당한다. 수신·응답 순서 보존 설정을 사용한다. 실제 저장·AI 처리는 `TranslationService.receive`에 연결하고 그때 필요한 비동기 처리와 스트림 취소를 추가한다.

## 설정과 제한

- 허용 Origin: `TRANSLATION_WS_ALLOWED_ORIGINS`, 기본값 `http://localhost:5173,http://localhost:3000`
- 큰 STOMP 요청은 16 KiB 단위 WebSocket 메시지로 나누어 전송한다. Spring이 합쳐서 처리한다. 위 예시의 `splitLargeFrames` 설정을 유지한다.
- STOMP 프레임 최대 크기: 8 MiB (헤더 포함). 초과 시 STOMP ERROR 후 연결을 종료한다.
- 잘못된 STOMP 프레임이나 허용되지 않은 destination도 STOMP ERROR 후 종료한다.
- STOMP는 WebSocket 텍스트·바이너리 프레임 모두로 전달될 수 있다. 변환 메시지 본문은 JSON이다.
- 기존 JPEG/Base64/모드·미디어 파라미터 검증은 유지한다.
- 내장 브로커를 사용하며 SockJS, 외부 메시지 브로커, 인증 기능은 추가하지 않았다.

## 검증

```powershell
.\gradlew.bat test
```

외부 DB/AI 없이 실제 Tomcat과 JDK WebSocket 클라이언트로 STOMP 연결·구독·READY·분할 프레임·검증 오류·연결별 응답 격리·경로 차단·크기 제한·DISCONNECT·재연결을 검증한다. 기존 `BackendApplicationTests.contextLoads`는 DB 등 애플리케이션 실행 환경이 필요하다.

참고: [Spring STOMP 설정](https://docs.spring.io/spring-framework/reference/web/websocket/stomp/enable.html), [연결별 응답](https://docs.spring.io/spring-framework/reference/web/websocket/stomp/user-destination.html).
