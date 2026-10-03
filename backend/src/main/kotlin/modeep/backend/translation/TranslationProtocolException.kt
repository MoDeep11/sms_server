package modeep.backend.translation

import java.util.*

class TranslationProtocolException(
    val code: String,
    override val message: String,
    val retryable: Boolean = false,
    val requestId: UUID? = null,
) : RuntimeException(message)
