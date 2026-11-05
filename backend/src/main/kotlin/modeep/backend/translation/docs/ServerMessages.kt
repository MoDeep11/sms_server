package modeep.backend.translation.docs

import io.swagger.v3.oas.annotations.media.Schema
import modeep.backend.translation.protocol.response.AckData
import modeep.backend.translation.protocol.response.FallbackData
import modeep.backend.translation.protocol.response.FinalData
import modeep.backend.translation.protocol.response.PartialData
import modeep.backend.translation.protocol.response.ReadyData
import modeep.backend.translation.protocol.response.TranslationError
import modeep.backend.translation.protocol.response.TranslationResponse
import java.util.*

/*
 * Swagger 문서 전용 모델. 실제로는 TranslationResponse 하나가 type에 따라 data 타입이 달라지는 봉투로 전송된다.
 * data가 Any라 Swagger에서 타입이 보이지 않아 메시지 종류마다 봉투를 나누어 적었다.
 * 응답은 /user/queue/translations 구독으로 받고, STOMP MESSAGE 본문이 아래 JSON이다.
 */

@Schema(description = "[READY] 연결 직후 READY 요청에 대한 응답")
data class ReadyMessage(
    @Schema(description = "메시지 종류", allowableValues = ["READY"], example = "READY")
    val type: String,
    @Schema(description = "항상 true", example = "true")
    val success: Boolean,
    val data: ReadyData,
    @Schema(description = "성공 시 null", nullable = true)
    val error: TranslationError?,
)

@Schema(description = "[ACK] 청크 저장 완료 또는 COMMIT 수락")
data class AckMessage(
    @Schema(description = "메시지 종류", allowableValues = ["ACK"], example = "ACK")
    val type: String,
    @Schema(description = "요청한 청크·COMMIT의 requestId", example = "550e8400-e29b-41d4-a716-446655440000")
    val requestId: UUID,
    @Schema(description = "항상 true", example = "true")
    val success: Boolean,
    val data: AckData,
    @Schema(description = "성공 시 null", nullable = true)
    val error: TranslationError?,
)

@Schema(description = "[PARTIAL] 지금까지 인식한 임시 텍스트. 청크를 받을 때마다 갱신되어 올 수 있다")
data class PartialMessage(
    @Schema(description = "메시지 종류", allowableValues = ["PARTIAL"], example = "PARTIAL")
    val type: String,
    @Schema(description = "요청의 requestId", example = "550e8400-e29b-41d4-a716-446655440000")
    val requestId: UUID,
    @Schema(description = "항상 true", example = "true")
    val success: Boolean,
    val data: PartialData,
    @Schema(description = "성공 시 null", nullable = true)
    val error: TranslationError?,
)

@Schema(description = "[FINAL] COMMIT 이후 확정된 최종 결과")
data class FinalMessage(
    @Schema(description = "메시지 종류", allowableValues = ["FINAL"], example = "FINAL")
    val type: String,
    @Schema(description = "요청의 requestId", example = "550e8400-e29b-41d4-a716-446655440000")
    val requestId: UUID,
    @Schema(description = "항상 true", example = "true")
    val success: Boolean,
    val data: FinalData,
    @Schema(description = "성공 시 null", nullable = true)
    val error: TranslationError?,
)

@Schema(description = "[FALLBACK] 최종 신뢰도가 기준 미만일 때 FINAL 대신 오는 결과. 서버 오류가 아니다")
data class FallbackMessage(
    @Schema(description = "메시지 종류", allowableValues = ["FALLBACK"], example = "FALLBACK")
    val type: String,
    @Schema(description = "요청의 requestId", example = "550e8400-e29b-41d4-a716-446655440000")
    val requestId: UUID,
    @Schema(description = "항상 true", example = "true")
    val success: Boolean,
    val data: FallbackData,
    @Schema(description = "성공 시 null", nullable = true)
    val error: TranslationError?,
)

@Schema(description = "[ERROR] 요청 처리 실패. STOMP 연결은 끊기지 않으며 retryable이 true면 같은 요청을 다시 보낸다")
data class ErrorMessage(
    @Schema(description = "메시지 종류", allowableValues = ["ERROR"], example = "ERROR")
    val type: String,
    @Schema(
        description = "요청의 requestId. JSON에서 읽지 못한 경우 필드가 없다",
        example = "550e8400-e29b-41d4-a716-446655440000",
        nullable = true
    )
    val requestId: UUID?,
    @Schema(description = "항상 false", example = "false")
    val success: Boolean,
    @Schema(description = "실패 시 null", nullable = true)
    val data: Any?,
    val error: TranslationError,
)
