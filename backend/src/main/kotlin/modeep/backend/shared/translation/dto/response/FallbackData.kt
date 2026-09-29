package modeep.backend.shared.translation.dto.response

import modeep.backend.shared.translation.dto.TranslationMode
import modeep.backend.shared.translation.dto.TranslationStatus

/** FALLBACK 본문 (명세 7). */
data class FallbackData(
    override val mode: TranslationMode,
    override val status: TranslationStatus = TranslationStatus.COMPLETED,
    val result: FallbackResult,
) : TranslationResultData()

/** 최종 신뢰도가 [threshold] 미만일 때의 결과 (명세 7). 서버 오류가 아니다. */
data class FallbackResult(
    val observedConfidence: Double,
    val reason: String = "LOW_CONFIDENCE",
    val threshold: Double = 0.60,
    val message: String = "입력을 정확하게 인식하기 어렵습니다. 다시 시도해 주세요.",
    val retryable: Boolean = true,
)
