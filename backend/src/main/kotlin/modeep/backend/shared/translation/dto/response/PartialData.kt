package modeep.backend.shared.translation.dto.response

import modeep.backend.shared.translation.dto.TranslationMode
import modeep.backend.shared.translation.dto.TranslationStatus

/**
 * PARTIAL 본문 (명세 5.4, 6.4).
 *
 * [processedSequence]는 이 텍스트에 반영된 마지막 입력 청크 순번이다.
 * 더 작은 값의 응답이 늦게 도착하면 클라이언트는 무시한다.
 */
data class PartialData(
    override val mode: TranslationMode,
    override val status: TranslationStatus,
    val processedSequence: Int,
    val result: PartialResult,
) : TranslationResultData()

/** 서버가 현재까지 인식한 임시 텍스트. 이후 입력에 따라 바뀔 수 있다. */
data class PartialResult(
    val partialText: String,
    override val confidence: Double,
    val isFinal: Boolean = false,
) : RecognizedText()
