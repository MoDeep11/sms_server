# 클라이언트 변환 STOMP WebSocket

## 연결과 메시지 경로

| 용도 | 경로 |
| --- | --- |
| WebSocket 연결 | `/ws/v1/translations` |
| 응답 구독 (SUBSCRIBE) | `/user/queue/translations` |
| READY 요청 (SEND) | `/app/translations/ready` |
| 변환 요청 (SEND) | `/app/translations` |

연결 Query는 기존과 같다: `mode=SIGN_TO_SPEECH|SPEECH_TO_TEXT`, `clientType=WEB|APP`, `clientVersion=1.0.0`.
잘못된 Query는 HTTP 400, 허용하지 않은 Origin은 HTTP 403으로 거절한다.

**기존 raw WebSocket 클라이언트와 호환되지 않는다.** 연결 후 STOMP CONNECT → CONNECTED → 응답 구독 → READY 요청 순서로 진행한다. READY는 HTTP Upgrade 직후 자동 전송되지 않는다. READY 요청 본문은 `{}`를 사용한다.

변환 요청은 기존 `VIDEO_CHUNK`, `AUDIO_CHUNK`, `COMMIT` JSON을 STOMP SEND 본문으로 보낸다. 응답은 STOMP MESSAGE의 JSON 본문에 담긴다. 모든 응답은 요청한 연결에만 전달되며, 다른 연결이나 브로커 내부 경로를 직접 구독·송신하는 요청은 거절한다.

## 클라이언트 예시

아래는 `@stomp/stompjs`를 사용하는 클라이언트 예시다. 서버에는 새로운 의존성을 추가하지 않았다.

```javascript
import { Client } from '@stomp/stompjs';

const client = new Client({
  brokerURL: 'ws://localhost:8080/ws/v1/translations?mode=SPEECH_TO_TEXT&clientType=WEB&clientVersion=1.0.0',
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

## 현재 구현 범위

**정상 변환 입력은 검증까지만 수행하며 응답을 보내지 않는다.** 저장·AI 연동 전이므로 `ACK`, `PARTIAL`, `FINAL`, `FALLBACK`은 아직 보내지 않는다. 잘못된 JSON·필드·미디어는 JSON `ERROR` 응답을 보낸다. STOMP RECEIPT는 저장 성공을 의미하지 않는다.

- `TranslationWebSocketConfig`: STOMP endpoint, 연결 검사, 내장 simple broker, 경로 제한
- `TranslationStompController`: `@MessageMapping`, 연결별 `@SendToUser(broadcast = false)`, 예외 응답
- `TranslationService`: 기존 입력 파싱·검증
- `TranslationMessages`: 기존 요청·응답 DTO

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
