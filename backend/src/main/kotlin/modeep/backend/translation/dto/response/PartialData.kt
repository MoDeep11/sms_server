package modeep.backend.translation.dto.response

import io.swagger.v3.oas.annotations.media.Schema
import modeep.backend.translation.dto.TranslationMode
import modeep.backend.translation.dto.TranslationStatus

/**
 * PARTIAL 본문 (명세 5.4, 6.4).
 *
 * [processedSequence]는 이 텍스트에 반영된 마지막 입력 청크 순번이다.
 * 더 작은 값의 응답이 늦게 도착하면 클라이언트는 무시한다.
 */
@Schema(description = "PARTIAL의 data. 지금까지 인식한 임시 텍스트")
data class PartialData(
    override val mode: TranslationMode,
    override val status: TranslationStatus,
    @Schema(description = "이 텍스트에 반영된 마지막 입력 청크 순번. 더 작은 값이 늦게 오면 무시한다", example = "2")
    val processedSequence: Int,
    val result: PartialResult,
) : TranslationResultData()

/** 서버가 현재까지 인식한 임시 텍스트. 이후 입력에 따라 바뀔 수 있다. */
@Schema(description = "임시 인식 결과")
data class PartialResult(
    @Schema(description = "현재까지 인식한 임시 텍스트. 이후 입력에 따라 바뀔 수 있다", example = "안녕하세요 오늘")
    val partialText: String,
    @Schema(description = "인식 신뢰도 0.0..1.0", example = "0.82", minimum = "0", maximum = "1")
    override val confidence: Double,
    @Schema(description = "항상 false. 확정 텍스트는 FINAL로 온다", example = "false")
    val isFinal: Boolean = false,
) : RecognizedText()
