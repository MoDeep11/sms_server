package modeep.backend.shared.translation

import com.fasterxml.jackson.annotation.JsonInclude
import modeep.backend.shared.IntergrationRequestEnum
import java.time.Instant
import java.util.UUID

/** STOMP 메시지에서 사용하는 DTO. 영속성 엔티티는 소켓으로 직접 직렬화하지 않는다. */
typealias TranslationMode = IntergrationRequestEnum

enum class TranslationStatus {
    RECEIVING,
    PROCESSING,
    COMPLETED,
    FAILED,
}

data class MediaPolicy(
    val videoFps: Int = 15,
    val videoFramesPerChunk: Int = 15,
    val videoChunkIntervalMs: Int = 1000,
    val audioChunkIntervalMs: Int = 1000,
    val maxMessageBytes: Int = 8_388_608,
)

data class ReadyData(
    val connectionId: String,
    val mode: TranslationMode,
    val clientType: String,
    val mediaPolicy: MediaPolicy = MediaPolicy(),
)

data class TranslationResponse(
    val type: String,
    @get:JsonInclude(JsonInclude.Include.NON_NULL)
    val requestId: UUID? = null,
    val success: Boolean = true,
    val data: Any? = null,
    val error: TranslationError? = null,
)

data class TranslationError(
    val code: String,
    val message: String,
    val retryable: Boolean,
    val details: Map<String, Any> = emptyMap(),
)

data class AckData(
    val status: TranslationStatus,
    val acknowledgedSequence: Int,
    val lastStoredSequence: Int,
    val nextExpectedSequence: Int,
    val duplicate: Boolean,
)

data class PartialResult(
    val partialText: String,
    val confidence: Double,
    val isFinal: Boolean = false,
)

data class PartialData(
    val mode: TranslationMode,
    val status: TranslationStatus,
    val processedSequence: Int,
    val result: PartialResult,
)

data class SpeechResult(
    val encoding: String,
    val audioUrl: String,
    val durationMs: Int,
)

data class FinalResult(
    val text: String,
    val confidence: Double,
    @get:JsonInclude(JsonInclude.Include.NON_NULL)
    val speech: SpeechResult? = null,
)

data class FinalData(
    val mode: TranslationMode,
    val status: TranslationStatus = TranslationStatus.COMPLETED,
    val result: FinalResult,
    val processingLatencyMs: Long,
)

data class FallbackResult(
    val observedConfidence: Double,
    val reason: String = "LOW_CONFIDENCE",
    val threshold: Double = 0.60,
    val message: String = "입력을 정확하게 인식하기 어렵습니다. 다시 시도해 주세요.",
    val retryable: Boolean = true,
)

data class FallbackData(
    val mode: TranslationMode,
    val status: TranslationStatus = TranslationStatus.COMPLETED,
    val result: FallbackResult,
)

sealed interface TranslationCommand {
    val requestId: UUID
    val timestamp: Instant
}

data class VideoFrame(
    val frameIndex: Int,
    val capturedAt: Instant,
    val contentBase64: String,
)

data class VideoInput(
    val encoding: String,
    val width: Int,
    val height: Int,
    val fps: Int,
    val frames: List<VideoFrame>,
    val nonManualFeaturesEnabled: Boolean = true,
    val domainContext: String? = null,
)

data class VideoChunk(
    override val requestId: UUID,
    override val timestamp: Instant,
    val sequence: Int,
    val input: VideoInput,
) : TranslationCommand

data class AudioInput(
    val capturedAt: Instant,
    val encoding: String,
    val sampleRateHz: Int,
    val channels: Int,
    val durationMs: Int,
    val contentBase64: String,
    val locale: String = "ko-KR",
    val domainContext: String? = null,
)

data class AudioChunk(
    override val requestId: UUID,
    override val timestamp: Instant,
    val sequence: Int,
    val input: AudioInput,
) : TranslationCommand

data class CommitInput(
    val lastSequence: Int,
    val reason: String,
)

data class CommitCommand(
    override val requestId: UUID,
    override val timestamp: Instant,
    val input: CommitInput,
) : TranslationCommand
