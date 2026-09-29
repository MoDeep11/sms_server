package modeep.backend.shared.translation.dto.response

import com.fasterxml.jackson.annotation.JsonInclude
import modeep.backend.shared.translation.dto.TranslationMode
import modeep.backend.shared.translation.dto.TranslationStatus

/** FINAL 본문 (명세 5.6, 6.6). */
data class FinalData(
    override val mode: TranslationMode,
    override val status: TranslationStatus = TranslationStatus.COMPLETED,
    val result: FinalResult,
    val processingLatencyMs: Long,
) : TranslationResultData()

/** 확정 결과. 음성→텍스트 모드에서는 [speech]가 없다. */
data class FinalResult(
    val text: String,
    override val confidence: Double,
    @get:JsonInclude(JsonInclude.Include.NON_NULL)
    val speech: SpeechResult? = null,
) : RecognizedText()

/** 수어→음성 결과의 음성 정보. [audioUrl]은 서버가 만든 임시 HTTPS URL이며 DB에는 객체 키만 저장한다. */
data class SpeechResult(
    val encoding: String,
    val audioUrl: String,
    val durationMs: Int,
)
