package modeep.backend.translation.logging

import org.slf4j.MDC
import java.util.*

/**
 * 로그 상관관계용 MDC 키. 구조화 로그(`logging.structured.format.console`)에서는 JSON 필드로 그대로 나간다.
 *
 * 값은 AI 서버로 넘기는 gRPC `session_id` / `request_id`와 같아서 BE → AI → CV 로그를 같은 값으로 찾을 수 있다.
 */
object TranslationMdc {
    /** STOMP 세션 ID. AI 요청의 `session_id`와 같다. */
    const val SESSION_ID = "sessionId"

    /** FE requestId. AI 요청의 `request_id`와 같다. */
    const val REQUEST_ID = "requestId"

    @PublishedApi
    internal fun restore(key: String, previous: String?) {
        if (previous == null) MDC.remove(key) else MDC.put(key, previous)
    }
}

/**
 * [block]을 실행하는 동안 MDC에 [sessionId] / [requestId]를 넣고 끝나면 이전 값으로 되돌린다.
 * null인 값은 건드리지 않아서, 바깥에서 넣은 sessionId 안에서 requestId만 더할 수 있다.
 */
inline fun <T> withTranslationMdc(sessionId: String? = null, requestId: UUID? = null, block: () -> T): T {
    val previousSession = MDC.get(TranslationMdc.SESSION_ID)
    val previousRequest = MDC.get(TranslationMdc.REQUEST_ID)
    sessionId?.let { MDC.put(TranslationMdc.SESSION_ID, it) }
    requestId?.let { MDC.put(TranslationMdc.REQUEST_ID, it.toString()) }
    try {
        return block()
    } finally {
        TranslationMdc.restore(TranslationMdc.SESSION_ID, previousSession)
        TranslationMdc.restore(TranslationMdc.REQUEST_ID, previousRequest)
    }
}
