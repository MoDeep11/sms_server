package modeep.backend.translation.ai

import io.grpc.Status
import java.util.*

/**
 * 입력 요청 하나에 대해 AI 스트림이 끝난 결과. 요청마다 정확히 한 번 전달된다.
 *
 * [Final] / [Fallback] / [Error]는 AI가 보낸 `StreamResponse`이고,
 * [Failed] / [TimedOut]은 응답 메시지 없이 RPC가 끝난 경우다.
 */
sealed interface AiResult {
    val requestId: UUID

    /** 정상 결과. [confidence]는 모델이 주지 않았으면 null이며 소수 셋째 자리로 반올림돼 있다. */
    data class Final(
        override val requestId: UUID,
        val text: String,
        val confidence: Double?,
        val speech: Speech?,
        val processingLatencyMs: Long,
    ) : AiResult

    /** 수어→음성 결과의 합성 음성(WAV 원본). 저장과 URL 생성은 BE가 한다. */
    class Speech(val wav: ByteArray, val durationMs: Int)

    /** 신뢰도·입력 품질 때문에 정상 결과 대신 온 결과. [reason]은 `LOW_CONFIDENCE` / `POOR_INPUT_QUALITY`다. */
    data class Fallback(
        override val requestId: UUID,
        val reason: String,
        val observedConfidence: Double?,
        val message: String,
        val retryable: Boolean,
    ) : AiResult

    /** AI가 status OK와 함께 돌려준 애플리케이션 오류. [code]는 계약의 7개 오류 코드 중 하나다. */
    data class Error(
        override val requestId: UUID,
        val code: String,
        val message: String,
        val retryable: Boolean,
    ) : AiResult

    /**
     * 응답 없이 gRPC status 오류로 끝났다. `UNAVAILABLE`이면 새 스트림으로 같은 요청을 처음부터 다시 보낼 수 있다.
     */
    data class Failed(
        override val requestId: UUID,
        val status: Status.Code,
        val description: String?,
    ) : AiResult {
        val retryable: Boolean get() = status == Status.Code.UNAVAILABLE || status == Status.Code.RESOURCE_EXHAUSTED
    }

    /** COMMIT 뒤 처리 제한 시간 안에 응답이 없어 BE가 RPC를 cancel했다. */
    data class TimedOut(override val requestId: UUID) : AiResult
}
