package modeep.backend.speech

import java.time.Instant
import java.util.*

/**
 * speech 모듈에 음성 청크를 저장할 때 넘기는 값. 전송 프로토콜(translation) 타입에 의존하지 않는다.
 *
 * [sentAt]·[capturedAt]·[locale]·[domainContext]는 재연결·재시도 때 DB에서 AI로 같은 청크를 다시 보내려고 함께 저장한다.
 */
data class SpeechAudioChunk(
    val requestId: UUID,
    val sequence: Int,
    val encoding: String,
    val durationMs: Int,
    val sampleRateHz: Int?,
    val channels: Int?,
    val sentAt: Instant,
    val capturedAt: Instant,
    val locale: String,
    val domainContext: String?,
)

/** DB에서 다시 읽은 음성 청크와 그 바이트. */
class StoredSpeechAudio(val chunk: SpeechAudioChunk, val audio: ByteArray)
