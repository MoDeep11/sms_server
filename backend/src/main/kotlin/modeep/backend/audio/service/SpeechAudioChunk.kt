package modeep.backend.audio.service

import org.springframework.modulith.NamedInterface
import java.util.UUID

/** audio 모듈에 음성 청크를 저장할 때 넘기는 값. 전송 프로토콜(shared.translation) 타입에 의존하지 않는다. */
@NamedInterface("service")
data class SpeechAudioChunk(
    val requestId: UUID,
    val sequence: Int,
    val encoding: String,
    val durationMs: Int,
    val sampleRateHz: Int?,
    val channels: Int?,
)
