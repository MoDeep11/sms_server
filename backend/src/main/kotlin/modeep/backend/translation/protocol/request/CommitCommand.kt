package modeep.backend.translation.protocol.request

import io.swagger.v3.oas.annotations.media.Schema
import java.time.Instant
import java.util.*

/** 문장 확정 요청 (COMMIT). */
data class CommitCommand(
    override val requestId: UUID,
    override val timestamp: Instant,
    val input: CommitInput,
) : TranslationCommand()

/** [lastSequence]는 클라이언트가 보낸 마지막 청크의 sequence다. */
@Schema(description = "COMMIT의 input")
data class CommitInput(
    @Schema(description = "클라이언트가 보낸 마지막 청크의 sequence. 1..lastSequence가 모두 저장돼 있어야 한다", example = "3", minimum = "1")
    val lastSequence: Int,
    @Schema(description = "확정 사유", allowableValues = ["USER_FINISHED"], example = "USER_FINISHED")
    val reason: String,
)
