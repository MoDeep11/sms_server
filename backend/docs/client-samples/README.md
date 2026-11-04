# 클라이언트 테스트용 샘플 메시지

서버 검증(`TranslationCommandDecoder`)을 그대로 통과하는 실제 데이터다.
- 수어: 160x120 JPEG **3장씩, 0.2초마다** 전송 (15fps 기준). 청크 5개 = 1초 분량, frameIndex는 1~15로 이어진다.
- 음성: 16kHz mono PCM 1초(32,000 bytes)씩 청크 3개.

## 연결

```
wss://<ngrok 도메인>/ws/v1/translations?mode=SPEECH_TO_TEXT
wss://<ngrok 도메인>/ws/v1/translations?mode=SIGN_TO_SPEECH
```

- ngrok은 https라 `ws://`가 아니라 **`wss://`** 를 쓴다.
- 브라우저 클라이언트의 Origin이 `http://localhost:5173`, `http://localhost:3000`이 아니면 **403**. 다른 주소에서 띄우면 서버 `.env`에 `TRANSLATION_WS_ALLOWED_ORIGINS`를 추가한다. (앱·Postman처럼 Origin 헤더가 없는 클라이언트는 통과)
- 큰 메시지(음성 청크 약 43KB)는 stompjs `splitLargeFrames: true`, `maxWebSocketChunkSize: 16 * 1024`를 켠다.

## 보내는 순서

1. STOMP CONNECT
2. SUBSCRIBE `/user/queue/translations`
3. SEND `/app/translations/ready` ← `00-ready.json` (`{}`)
4. SEND `/app/translations` ← 청크를 순서대로
   - 음성: `01`~`03` (1초 간격)
   - 수어: `01`~`05` (0.2초 간격)
5. SEND `/app/translations` ← commit (음성 `04-commit.json`, 수어 `06-commit.json`)

| 폴더 | 연결 mode | requestId |
| --- | --- | --- |
| `speech-to-text/` | `SPEECH_TO_TEXT` | `11111111-1111-4111-8111-111111111111` |
| `sign-to-speech/` | `SIGN_TO_SPEECH` | `22222222-2222-4222-8222-222222222222` |
| `errors/` | `SPEECH_TO_TEXT` | `33333333-3333-4333-8333-333333333333` |

## 받게 될 응답 (mock 모드)

| 보낸 것 | 응답 |
| --- | --- |
| ready | `READY` (connectionId, mode, mediaPolicy) |
| 청크 sequence=n | `ACK` → `PARTIAL` (단어 n개) |
| commit | `ACK` → `FINAL` |

응답은 모두 `{ "type", "requestId", "success": true, "data", "error": null }` 형태다 (READY에는 requestId 없음).

**READY.data**

| 필드 | 값 |
| --- | --- |
| `connectionId` | STOMP 세션 ID (연결마다 바뀜) |
| `mode` | 연결 mode |
| `mediaPolicy` | `videoFps` 15, `videoFramesPerChunk` 3, `videoChunkIntervalMs` 200, `audioChunkIntervalMs` 1000, `maxMessageBytes` 8388608 |

**ACK.data**

| 필드 | 청크 sequence=n | commit |
| --- | --- | --- |
| `status` | `RECEIVING` | `PROCESSING` |
| `acknowledgedSequence` | n | lastSequence |
| `lastStoredSequence` | n | lastSequence |
| `nextExpectedSequence` | n + 1 | lastSequence + 1 |
| `duplicate` | `false` | `false` |

> mock 모드는 상태를 저장하지 않아 `lastStoredSequence` = `acknowledgedSequence`, `duplicate` = `false`로 고정이다. 실제 저장 모드에서는 빠진 순번·재전송에 따라 달라진다.

**PARTIAL.data** — `mode`, `status`(`RECEIVING`), `processedSequence`(n), `result.partialText`, `result.confidence`(0.82), `result.isFinal`(`false`)

**FINAL.data** — `mode`, `status`(`COMPLETED`), `result.text`, `result.confidence`(0.95), `processingLatencyMs`(320), 수어→음성만 `result.speech`(`encoding` `MP3`, `audioUrl`, `durationMs` 2400)

- 음성→텍스트: `안녕하세요` → `안녕하세요 오늘` → `안녕하세요 오늘 날씨가` → FINAL `안녕하세요 오늘 날씨가 정말 좋네요.` (`speech` 필드 없음)
- 수어→음성: `저는` → `저는 내일` → `저는 내일 병원에` → `저는 내일 병원에 가고` → `저는 내일 병원에 가고 싶습니다` → FINAL `저는 내일 병원에 가고 싶습니다.` + `speech.audioUrl` = `https://example.com/mock/audio/<requestId>.mp3` (가짜 URL, 파일 없음)

## 에러 케이스 (`errors/`, SPEECH_TO_TEXT 연결에서 전송)

| 파일 | 기대 error.code | retryable |
| --- | --- | --- |
| `invalid-message-missing-sequence.json` | `INVALID_MESSAGE` | false |
| `invalid-message-unknown-type.json` | `INVALID_MESSAGE` | false |
| `invalid-message-bad-commit-reason.json` | `INVALID_MESSAGE` | false |
| `invalid-media-bad-base64.json` | `INVALID_MEDIA` | true |
| `invalid-media-pcm-odd-length.json` | `INVALID_MEDIA` | true |
| `unsupported-media-format.json` | `UNSUPPORTED_MEDIA_FORMAT` | false |
| `mode-input-mismatch-video-on-speech.json` | `MODE_INPUT_MISMATCH` | false |

에러가 와도 STOMP 연결은 유지된다.

## 다시 만들기

```
python generate.py            # 고정 requestId
python generate.py --random   # 새 requestId (같은 요청 반복 테스트 시)
```
Pillow 필요 (`pip install pillow`).
