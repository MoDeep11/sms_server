package modeep.backend.translation.dto.response

import io.swagger.v3.oas.annotations.media.Schema
import modeep.backend.translation.dto.TranslationMode
import modeep.backend.translation.dto.TranslationStatus

/** FALLBACK 본문 (명세 7). */
@Schema(description = "FALLBACK의 data. 최종 신뢰도가 기준 미만일 때 FINAL 대신 온다. 서버 오류가 아니다")
data class FallbackData(
    override val mode: TranslationMode,
    override val status: TranslationStatus = TranslationStatus.COMPLETED,
    val result: FallbackResult,
) : TranslationResultData()

/** 최종 신뢰도가 [threshold] 미만일 때의 결과 (명세 7). 서버 오류가 아니다. */
@Schema(description = "낮은 신뢰도 결과")
data class FallbackResult(
    @Schema(description = "관측된 최종 신뢰도", example = "0.42", minimum = "0", maximum = "1")
    val observedConfidence: Double,
    @Schema(description = "fallback 사유", example = "LOW_CONFIDENCE")
    val reason: String = "LOW_CONFIDENCE",
    @Schema(description = "fallback 기준 신뢰도. 이보다 낮으면 FALLBACK", example = "0.6")
    val threshold: Double = 0.60,
    @Schema(description = "사용자에게 보여 줄 안내 문구", example = "입력을 정확하게 인식하기 어렵습니다. 다시 시도해 주세요.")
    val message: String = "입력을 정확하게 인식하기 어렵습니다. 다시 시도해 주세요.",
    @Schema(description = "같은 입력을 다시 시도할 수 있는지", example = "true")
    val retryable: Boolean = true,
)
