package modeep.backend.translation.protocol

import java.util.*

class TranslationProtocolException(
    val code: String,
    override val message: String,
    val retryable: Boolean = false,
    val requestId: UUID? = null,
) : RuntimeException(message)
