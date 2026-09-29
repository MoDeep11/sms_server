package modeep.backend.audio

import java.util.UUID

/** audio 모듈에 음성 청크를 저장할 때 넘기는 값. 전송 프로토콜(translation) 타입에 의존하지 않는다. */
data class SpeechAudioChunk(
    val requestId: UUID,
    val sequence: Int,
    val encoding: String,
    val durationMs: Int,
    val sampleRateHz: Int?,
    val channels: Int?,
)
