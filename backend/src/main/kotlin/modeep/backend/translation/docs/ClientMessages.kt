package modeep.backend.translation.docs

import io.swagger.v3.oas.annotations.media.Schema
import modeep.backend.translation.protocol.request.AudioInput
import modeep.backend.translation.protocol.request.CommitInput
import modeep.backend.translation.protocol.request.VideoInput
import java.time.Instant
import java.util.*

/*
 * Swagger 문서 전용 모델. 웹소켓 메시지는 Swagger가 읽지 못하므로 STOMP SEND 본문의 JSON 형태를 그대로 옮겼다.
 * 실제 요청은 TranslationCommandDecoder가 파싱하며, 이 클래스들은 서버 로직에서 쓰지 않는다.
 * 실제 응답과 필드가 어긋나지 않는지는 TranslationDocsTests가 확인한다.
 */

@Schema(description = "[SEND /app/translations/ready] READY 요청. 본문은 빈 객체 {}")
class ReadyRequest

@Schema(description = "[SEND /app/translations] 1초 분량의 음성 청크. SPEECH_TO_TEXT 연결에서만 보낼 수 있다")
data class AudioChunkMessage(
    @Schema(description = "메시지 종류", allowableValues = ["AUDIO_CHUNK"], example = "AUDIO_CHUNK")
    val type: String,
    @Schema(
        description = "한 문장의 변환 요청 전체를 식별하는 UUID. 청크와 COMMIT이 같은 값을 쓴다",
        example = "550e8400-e29b-41d4-a716-446655440000",
    )
    val requestId: UUID,
    @Schema(description = "청크 순번. 1부터 1씩 증가한다", example = "1", minimum = "1")
    val sequence: Int,
    @Schema(description = "메시지 생성 시각(UTC)", example = "2026-09-06T12:05:01.000Z")
    val timestamp: Instant,
    val input: AudioInput,
)

@Schema(description = "[SEND /app/translations] 0.2초 분량(15fps 기준 3프레임)의 수어 영상 청크. SIGN_TO_SPEECH 연결에서만 보낼 수 있다")
data class VideoChunkMessage(
    @Schema(description = "메시지 종류", allowableValues = ["VIDEO_CHUNK"], example = "VIDEO_CHUNK")
    val type: String,
    @Schema(
        description = "한 문장의 변환 요청 전체를 식별하는 UUID. 청크와 COMMIT이 같은 값을 쓴다",
        example = "550e8400-e29b-41d4-a716-446655440000",
    )
    val requestId: UUID,
    @Schema(description = "청크 순번. 1부터 1씩 증가한다", example = "1", minimum = "1")
    val sequence: Int,
    @Schema(description = "메시지 생성 시각(UTC)", example = "2026-09-06T12:00:01.000Z")
    val timestamp: Instant,
    val input: VideoInput,
)

@Schema(description = "[SEND /app/translations] 문장 확정 요청. 1..lastSequence 청크를 모두 보낸 뒤 보낸다")
data class CommitMessage(
    @Schema(description = "메시지 종류", allowableValues = ["COMMIT"], example = "COMMIT")
    val type: String,
    @Schema(description = "확정할 요청의 UUID. 청크와 같은 값", example = "550e8400-e29b-41d4-a716-446655440000")
    val requestId: UUID,
    @Schema(description = "메시지 생성 시각(UTC)", example = "2026-09-06T12:05:03.200Z")
    val timestamp: Instant,
    val input: CommitInput,
)
