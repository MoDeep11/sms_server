package modeep.backend.translation

import modeep.backend.shared.TranslationMode
import modeep.backend.sign.SignFrameService
import modeep.backend.speech.SpeechAudioService
import modeep.backend.translation.protocol.request.AudioChunk
import modeep.backend.translation.protocol.request.AudioInput
import modeep.backend.translation.protocol.request.MediaChunk
import modeep.backend.translation.protocol.request.VideoChunk
import modeep.backend.translation.protocol.request.VideoFrame
import modeep.backend.translation.protocol.request.VideoInput
import org.springframework.stereotype.Component
import java.util.*

/**
 * DB에 저장된 청크를 FE가 보냈던 청크([MediaChunk])로 다시 만든다.
 * 재연결이나 오류 뒤 재시도로 AI 스트림을 새로 열 때 [TranslationAiBridge]가 1..n을 다시 보내는 데 쓴다.
 */
@Component
class StoredChunkReader(
    private val speechAudio: SpeechAudioService,
    private val signFrames: SignFrameService,
) {
    /** [fromSequence] 이상으로 저장된 청크를 순번 순서로 돌려준다. */
    fun read(mode: TranslationMode, requestId: UUID, fromSequence: Int): List<MediaChunk> = when (mode) {
        TranslationMode.SPEECH_TO_TEXT -> speechAudio.storedChunks(requestId, fromSequence).map { stored ->
            val chunk = stored.chunk
            AudioChunk(
                requestId = requestId,
                timestamp = chunk.sentAt,
                sequence = chunk.sequence,
                input = AudioInput(
                    capturedAt = chunk.capturedAt,
                    encoding = chunk.encoding,
                    sampleRateHz = checkNotNull(chunk.sampleRateHz) { "stored audio chunk has no sample rate" },
                    channels = checkNotNull(chunk.channels) { "stored audio chunk has no channel count" },
                    durationMs = chunk.durationMs,
                    contentBase64 = base64(stored.audio),
                    locale = chunk.locale,
                    domainContext = chunk.domainContext,
                ),
            )
        }

        TranslationMode.SIGN_TO_SPEECH -> signFrames.storedBatches(requestId, fromSequence).map { batch ->
            VideoChunk(
                requestId = requestId,
                timestamp = batch.sentAt,
                sequence = batch.sequence,
                input = VideoInput(
                    encoding = batch.encoding,
                    width = batch.width,
                    height = batch.height,
                    fps = batch.fps,
                    frames = batch.frames.map { VideoFrame(it.frameIndex, it.capturedAt, base64(it.jpeg)) },
                    nonManualFeaturesEnabled = batch.nonManualFeaturesEnabled,
                    domainContext = batch.domainContext,
                ),
            )
        }
    }

    private fun base64(bytes: ByteArray): String = Base64.getEncoder().encodeToString(bytes)
}
