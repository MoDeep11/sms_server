package modeep.backend.shared.translation.dto.request

import java.time.Instant
import java.util.UUID

/** 문장 확정 요청 (COMMIT). */
data class CommitCommand(
    override val requestId: UUID,
    override val timestamp: Instant,
    val input: CommitInput,
) : TranslationCommand()

/** [lastSequence]는 클라이언트가 보낸 마지막 청크의 sequence다. */
data class CommitInput(
    val lastSequence: Int,
    val reason: String,
)
