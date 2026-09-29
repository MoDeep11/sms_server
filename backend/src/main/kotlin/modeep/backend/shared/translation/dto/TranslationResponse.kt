package modeep.backend.shared.translation.dto

import com.fasterxml.jackson.annotation.JsonInclude
import java.util.UUID

/**
 * 서버 → 클라이언트 응답 봉투. 영속성 엔티티는 소켓으로 직접 직렬화하지 않는다.
 *
 * [type]은 READY / ACK / PARTIAL / FINAL / FALLBACK / ERROR 중 하나이고,
 * 성공 시 [data], 실패 시 [error]가 채워진다.
 */
data class TranslationResponse(
    val type: String,
    @get:JsonInclude(JsonInclude.Include.NON_NULL)
    val requestId: UUID? = null,
    val success: Boolean = true,
    val data: Any? = null,
    val error: TranslationError? = null,
)

/** 에러 응답 본문 (명세 8). [details]에는 SEQUENCE_GAP의 누락 순번 같은 부가 정보를 담는다. */
data class TranslationError(
    val code: String,
    val message: String,
    val retryable: Boolean,
    val details: Map<String, Any> = emptyMap(),
)
