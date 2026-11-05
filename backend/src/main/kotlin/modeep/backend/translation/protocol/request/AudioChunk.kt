package modeep.backend.translation.protocol.request

import io.swagger.v3.oas.annotations.media.Schema
import java.time.Instant
import java.util.*

/** 1초 분량의 음성 묶음 (AUDIO_CHUNK). */
data class AudioChunk(
    override val requestId: UUID,
    override val timestamp: Instant,
    override val sequence: Int,
    override val input: AudioInput,
) : MediaChunk()

@Schema(description = "AUDIO_CHUNK의 input. 음성 1초 분량과 인코딩 정보")
data class AudioInput(
    @Schema(description = "음성을 캡처한 시각(UTC)", example = "2026-09-06T12:05:00.000Z")
    val capturedAt: Instant,
    @Schema(description = "음성 인코딩", allowableValues = ["WEBM_OPUS", "OPUS", "PCM_S16LE"], example = "PCM_S16LE")
    override val encoding: String,
    @Schema(description = "샘플레이트(Hz). 1..192000", example = "16000", minimum = "1", maximum = "192000")
    val sampleRateHz: Int,
    @Schema(description = "채널 수. 1..8", example = "1", minimum = "1", maximum = "8")
    val channels: Int,
    @Schema(description = "이 청크의 음성 길이(ms). 1..30000", example = "1000", minimum = "1", maximum = "30000")
    val durationMs: Int,
    @Schema(
        description = "Base64로 인코딩한 음성 바이트. 비어 있으면 안 된다. " +
                "PCM_S16LE는 길이가 2 x channels의 배수여야 한다",
        example = "AAA=",
    )
    val contentBase64: String,
    @Schema(description = "음성 언어. 생략하면 ko-KR", example = "ko-KR", defaultValue = "ko-KR")
    val locale: String = "ko-KR",
    @Schema(description = "인식 정확도를 높이기 위한 도메인 힌트(선택)", example = "병원", nullable = true)
    override val domainContext: String? = null,
) : MediaInput()
