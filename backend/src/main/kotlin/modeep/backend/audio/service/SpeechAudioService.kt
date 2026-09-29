package modeep.backend.audio.service

import modeep.backend.audio.entity.SpeechAudioChunkEntity
import modeep.backend.audio.entity.SpeechTranslationEntity
import modeep.backend.audio.repository.SpeechRepository
import modeep.backend.audio.repository.SpeechTranslationRepository
import org.springframework.beans.factory.annotation.Value
import org.springframework.modulith.NamedInterface
import org.springframework.stereotype.Service
import org.springframework.transaction.annotation.Transactional
import java.time.LocalDateTime
import java.util.UUID

@Service
@NamedInterface("service")
class SpeechAudioService(
    private val translations: SpeechTranslationRepository,
    private val chunks: SpeechRepository,
    @Value("\${translation.storage.retention-hours:24}")
    private val retentionHours: Long,
) {
    /**
     * 청크를 저장한다. 메서드가 끝나면 커밋된 상태이므로 그 뒤에 ACK를 보내면 된다.
     * 이미 저장된 sequence(재전송)면 저장하지 않고 false를 돌려준다.
     */
    @Transactional
    fun save(chunk: SpeechAudioChunk, audio: ByteArray): Boolean {
        val translation = translations.findByRequestId(chunk.requestId)
            ?: translations.save(
                SpeechTranslationEntity(
                    requestId = chunk.requestId,
                    status = "RECEIVING",
                    lastStoredSequence = 0,
                    expiresAt = LocalDateTime.now().plusHours(retentionHours),
                ),
            )
        if (chunks.existsBySpeechTranslationAndSequence(translation, chunk.sequence)) return false

        chunks.save(
            SpeechAudioChunkEntity(
                speechTranslation = translation,
                sequence = chunk.sequence,
                audioData = audio,
                encoding = chunk.encoding,
                durationMs = chunk.durationMs,
                sampleRateHz = chunk.sampleRateHz,
                channels = chunk.channels,
            ),
        )
        return true
    }

    /**
     * 1..lastSequence 중 저장되지 않은 번호를 최대 20개 돌려준다.
     * 빠진 번호가 없으면 요청을 PROCESSING으로 바꾸고 빈 목록을 돌려준다.
     */
    @Transactional
    fun commit(requestId: UUID, lastSequence: Int): List<Int> {
        val translation = translations.findByRequestId(requestId) ?: return (1..minOf(lastSequence, 20)).toList()
        val stored = chunks.findSequences(translation).toHashSet()
        val missing = (1..lastSequence).asSequence().filterNot { it in stored }.take(20).toList()
        if (missing.isEmpty()) {
            translation.status = "PROCESSING"
            translation.lastStoredSequence = lastSequence
        }
        return missing
    }
}
