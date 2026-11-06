package modeep.backend.translation.protocol.response

import com.fasterxml.jackson.annotation.JsonInclude
import io.swagger.v3.oas.annotations.media.Schema
import modeep.backend.shared.TranslationMode
import modeep.backend.shared.TranslationStatus

/** FALLBACK 본문 (명세 7). */
@Schema(description = "FALLBACK의 data. 최종 신뢰도가 기준 미만일 때 FINAL 대신 온다. 서버 오류가 아니다")
data class FallbackData(
    override val mode: TranslationMode,
    override val status: TranslationStatus = TranslationStatus.COMPLETED,
    val result: FallbackResult,
) : TranslationResultData()

/**
 * 신뢰도가 낮거나(LOW_CONFIDENCE) 입력 품질이 나빠(POOR_INPUT_QUALITY) 정상 결과 대신 보내는 결과 (명세 7). 서버 오류가 아니다.
 *
 * 기준값 비교는 AI 한 곳에서만 하므로 BE는 [threshold]를 알 때만 채운다.
 */
@Schema(description = "fallback 결과")
data class FallbackResult(
    @Schema(description = "관측된 최종 신뢰도. 모델이 제공하지 않으면 null", example = "0.42", minimum = "0", maximum = "1", nullable = true)
    val observedConfidence: Double?,
    @Schema(description = "fallback 사유", allowableValues = ["LOW_CONFIDENCE", "POOR_INPUT_QUALITY"], example = "LOW_CONFIDENCE")
    val reason: String = "LOW_CONFIDENCE",
    @Schema(description = "fallback 기준 신뢰도. BE가 알 때만 포함한다", example = "0.6", nullable = true)
    @get:JsonInclude(JsonInclude.Include.NON_NULL)
    val threshold: Double? = null,
    @Schema(description = "사용자에게 보여 줄 안내 문구", example = "입력을 정확하게 인식하기 어렵습니다. 다시 시도해 주세요.")
    val message: String = "입력을 정확하게 인식하기 어렵습니다. 다시 시도해 주세요.",
    @Schema(description = "같은 입력을 다시 시도할 수 있는지", example = "true")
    val retryable: Boolean = true,
)
