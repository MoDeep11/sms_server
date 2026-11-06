package modeep.backend.translation.protocol.response

import com.fasterxml.jackson.annotation.JsonInclude
import io.swagger.v3.oas.annotations.media.Schema
import modeep.backend.shared.TranslationMode
import modeep.backend.shared.TranslationStatus

/** FINAL 본문 (명세 5.6, 6.6). */
@Schema(description = "FINAL의 data. 확정된 최종 결과")
data class FinalData(
    override val mode: TranslationMode,
    override val status: TranslationStatus = TranslationStatus.COMPLETED,
    val result: FinalResult,
    @Schema(description = "COMMIT 이후 최종 결과를 만들기까지 걸린 시간(ms)", example = "320")
    val processingLatencyMs: Long,
) : TranslationResultData()

/** 확정 결과. 음성→텍스트 모드에서는 [speech]가 없다. */
@Schema(description = "확정 결과")
data class FinalResult(
    @Schema(description = "확정된 최종 텍스트", example = "안녕하세요 오늘 날씨가 정말 좋네요.")
    val text: String,
    @Schema(description = "최종 신뢰도 0.0..1.0. 모델이 제공하지 않으면 null", example = "0.95", minimum = "0", maximum = "1", nullable = true)
    override val confidence: Double?,
    @Schema(description = "수어→음성 모드에서만 포함되는 음성 정보. 음성→텍스트 모드에서는 필드가 없다")
    @get:JsonInclude(JsonInclude.Include.NON_NULL)
    val speech: SpeechResult? = null,
) : RecognizedText()

/** 수어→음성 결과의 음성 정보. [audioUrl]은 서버가 만든 임시 HTTPS URL이며 DB에는 객체 키만 저장한다. */
@Schema(description = "수어→음성 결과의 음성 정보")
data class SpeechResult(
    @Schema(description = "음성 파일 인코딩", example = "MP3")
    val encoding: String,
    @Schema(
        description = "서버가 만든 임시 HTTPS URL. 만료되므로 받은 즉시 사용한다",
        example = "https://example.com/mock/audio/550e8400-e29b-41d4-a716-446655440000.mp3",
    )
    val audioUrl: String,
    @Schema(description = "음성 길이(ms)", example = "2400")
    val durationMs: Int,
)
