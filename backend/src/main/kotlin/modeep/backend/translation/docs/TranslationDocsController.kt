package modeep.backend.translation.docs

import io.swagger.v3.oas.annotations.OpenAPIDefinition
import io.swagger.v3.oas.annotations.Operation
import io.swagger.v3.oas.annotations.responses.ApiResponse
import io.swagger.v3.oas.annotations.tags.Tag
import org.springframework.http.MediaType
import org.springframework.web.bind.annotation.GetMapping
import org.springframework.web.bind.annotation.PostMapping
import org.springframework.web.bind.annotation.RequestBody
import org.springframework.web.bind.annotation.RequestMapping
import org.springframework.web.bind.annotation.RestController

private const val CLIENT_TAG = "웹소켓 · 클라이언트 → 서버"
private const val SERVER_TAG = "웹소켓 · 서버 → 클라이언트"

/**
 * 웹소켓(STOMP) 메시지 형식을 Swagger에 보여 주기 위한 문서 전용 컨트롤러.
 *
 * 실제 통신은 [modeep.backend.translation.transport.TranslationStompController]가 처리한다.
 * 여기 엔드포인트는 메시지 하나를 HTTP 하나로 표현했을 뿐이며 요청을 받아도 아무것도 저장·처리하지 않는다.
 * POST는 "클라이언트가 보내는 메시지"의 본문 형식, GET은 "서버가 보내는 메시지"의 형식과 예시를 담는다.
 */
@RestController
@RequestMapping("/docs/websocket", produces = [MediaType.APPLICATION_JSON_VALUE])
@OpenAPIDefinition(
    tags = [
        Tag(
            name = CLIENT_TAG,
            description = """
**연결** `ws://{host}/ws/v1/translations?mode=SPEECH_TO_TEXT|SIGN_TO_SPEECH`

STOMP over WebSocket이다. 잘못된 query는 HTTP 400, 허용하지 않은 Origin은 HTTP 403으로 거절한다.

**진행 순서**
1. STOMP CONNECT → CONNECTED
2. `/user/queue/translations` 구독 (모든 응답이 이 경로로 온다. 요청한 연결에만 전달된다)
3. `/app/translations/ready` 로 `{}` 전송 → `READY` 수신
4. 청크를 `/app/translations` 로 sequence 1, 2, 3... 순서로 전송 (음성 1초마다, 수어 0.2초마다 3프레임씩) → 청크마다 `ACK`, `PARTIAL`
5. 다 보내면 `COMMIT` 전송 → `ACK`(PROCESSING) 후 `FINAL` 또는 `FALLBACK`

청크와 COMMIT은 모두 `/app/translations` 로 보내고 본문의 `type`으로 구분한다.
`ACK`를 받지 못한 청크는 같은 sequence로 다시 보낸다(중복은 `duplicate=true`).
큰 프레임은 16 KiB 단위 WebSocket 메시지로 나누어 보내고, STOMP 프레임은 헤더 포함 8 MiB까지다.
""",
        ),
        Tag(
            name = SERVER_TAG,
            description = """
`/user/queue/translations` 구독으로 받는 STOMP MESSAGE의 JSON 본문이다.
모든 응답은 `type`, `requestId`, `success`, `data`, `error` 봉투에 담긴다.
성공이면 `data`, 실패(`ERROR`)면 `error`가 채워지고 나머지는 null이다.
""",
        ),
    ],
)
class TranslationDocsController {

    // 클라이언트 -> 서버

    @PostMapping("/client/ready")
    @Tag(name = CLIENT_TAG)
    @Operation(
        summary = "READY 요청",
        description = "**SEND** `/app/translations/ready`. 구독을 마친 뒤 본문 `{}`을 보낸다. 자동 전송되지 않는다.",
    )
    @ApiResponse(responseCode = "200", description = "서버는 `READY`를 보낸다 (아래 응답 형식)")
    fun ready(@RequestBody body: ReadyRequest): ReadyMessage = TranslationDocsExamples.ready

    @PostMapping("/client/audio-chunk")
    @Tag(name = CLIENT_TAG)
    @Operation(
        summary = "AUDIO_CHUNK (음성 청크)",
        description = """
**SEND** `/app/translations`. `mode=SPEECH_TO_TEXT` 연결에서만 보낼 수 있다(`SIGN_TO_SPEECH`면 `MODE_INPUT_MISMATCH`).

저장에 성공하면 `ACK`(RECEIVING) 후 `PARTIAL`이 온다. 저장 실패는 `STORAGE_UNAVAILABLE`이며 같은 청크를 다시 보낸다.
형식 오류는 `INVALID_MESSAGE`, `INVALID_MEDIA`, `UNSUPPORTED_MEDIA_FORMAT`이다.
""",
    )
    @ApiResponse(responseCode = "200", description = "서버는 `ACK` → `PARTIAL` 순서로 보낸다 (아래는 `ACK`)")
    fun audioChunk(@RequestBody body: AudioChunkMessage): AckMessage = TranslationDocsExamples.ack

    @PostMapping("/client/video-chunk")
    @Tag(name = CLIENT_TAG)
    @Operation(
        summary = "VIDEO_CHUNK (수어 영상 청크)",
        description = """
**SEND** `/app/translations`. `mode=SIGN_TO_SPEECH` 연결에서만 보낼 수 있다(`SPEECH_TO_TEXT`면 `MODE_INPUT_MISMATCH`).

프레임은 JPEG이어야 하고 각 프레임의 실제 크기가 `width`x`height`와 같아야 한다. 어긋나면 `INVALID_MEDIA`다.
처리되면 `ACK`(RECEIVING) 후 `PARTIAL`이 온다.
""",
    )
    @ApiResponse(responseCode = "200", description = "서버는 `ACK` → `PARTIAL` 순서로 보낸다 (아래는 `ACK`)")
    fun videoChunk(@RequestBody body: VideoChunkMessage): AckMessage = TranslationDocsExamples.ack

    @PostMapping("/client/commit")
    @Tag(name = CLIENT_TAG)
    @Operation(
        summary = "COMMIT (문장 확정)",
        description = """
**SEND** `/app/translations`. 두 모드 모두 사용한다.

1..`lastSequence`가 모두 저장돼 있으면 `ACK`(PROCESSING) 후 `FINAL`(신뢰도가 낮으면 `FALLBACK`)이 온다.
빠진 청크가 있으면 `ERROR` `SEQUENCE_GAP`이 오고 `error.details.missingSequences`에 빠진 순번(최대 20개)이 담긴다.
빠진 청크를 보낸 뒤 COMMIT을 다시 보낸다.
""",
    )
    @ApiResponse(
        responseCode = "200",
        description = "서버는 `ACK`(PROCESSING) → `FINAL` 또는 `FALLBACK` 순서로 보낸다 (아래는 `ACK`)",
    )
    fun commit(@RequestBody body: CommitMessage): AckMessage = TranslationDocsExamples.commitAck

    // 서버 -> 클라이언트

    @GetMapping("/server/ready")
    @Tag(name = SERVER_TAG)
    @Operation(
        summary = "READY",
        description = "READY 요청에 대한 응답. 연결 정보와 클라이언트가 지켜야 할 전송 기준(`mediaPolicy`)이 온다.",
    )
    fun readyMessage(): ReadyMessage = TranslationDocsExamples.ready

    @GetMapping("/server/ack")
    @Tag(name = SERVER_TAG)
    @Operation(
        summary = "ACK",
        description = """
`status=RECEIVING`은 청크가 저장됐다는 뜻이라 그 청크는 버려도 된다.
`status=PROCESSING`은 COMMIT이 수락돼 최종 처리를 시작했다는 뜻이다.
`nextExpectedSequence`는 재연결 후 다시 보낼 기준이다.
""",
    )
    fun ackMessage(): AckMessage = TranslationDocsExamples.ack

    @GetMapping("/server/partial")
    @Tag(name = SERVER_TAG)
    @Operation(
        summary = "PARTIAL",
        description = "지금까지 인식한 임시 텍스트. 이후 입력에 따라 바뀔 수 있다. `processedSequence`보다 작은 값이 늦게 도착하면 무시한다.",
    )
    fun partialMessage(): PartialMessage = TranslationDocsExamples.partial

    @GetMapping("/server/final")
    @Tag(name = SERVER_TAG)
    @Operation(
        summary = "FINAL",
        description = "COMMIT 이후 확정된 결과. `SIGN_TO_SPEECH`에서만 `result.speech`(음성 URL)가 포함된다. 아래 예시는 수어→음성이다.",
    )
    fun finalMessage(): FinalMessage = TranslationDocsExamples.final

    @GetMapping("/server/fallback")
    @Tag(name = SERVER_TAG)
    @Operation(
        summary = "FALLBACK",
        description = "최종 신뢰도가 기준값 미만이거나(LOW_CONFIDENCE) 입력 품질이 나쁘면(POOR_INPUT_QUALITY) FINAL 대신 온다. 서버 오류가 아니며 사용자에게 `message`를 보여 주고 다시 시도하게 한다.",
    )
    fun fallbackMessage(): FallbackMessage = TranslationDocsExamples.fallback

    @GetMapping("/server/error")
    @Tag(name = SERVER_TAG)
    @Operation(
        summary = "ERROR",
        description = """
요청 처리 실패. STOMP 연결은 끊기지 않는다. `error.retryable`이 true면 같은 요청을 다시 보낸다.
단, 허용하지 않은 destination 사용, 잘못된 STOMP 프레임, 8 MiB 초과 프레임은 이 메시지가 아니라 STOMP ERROR 프레임을 받고 연결이 종료된다.
""",
    )
    fun errorMessage(): ErrorMessage = TranslationDocsExamples.error
}
