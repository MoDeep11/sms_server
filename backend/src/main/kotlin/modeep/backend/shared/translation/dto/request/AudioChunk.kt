package modeep.backend.shared.translation.dto.request

import java.time.Instant
import java.util.UUID

/** 1초 분량의 음성 묶음 (AUDIO_CHUNK). */
data class AudioChunk(
    override val requestId: UUID,
    override val timestamp: Instant,
    override val sequence: Int,
    override val input: AudioInput,
) : MediaChunk()

data class AudioInput(
    val capturedAt: Instant,
    override val encoding: String,
    val sampleRateHz: Int,
    val channels: Int,
    val durationMs: Int,
    val contentBase64: String,
    val locale: String = "ko-KR",
    override val domainContext: String? = null,
) : MediaInput()
