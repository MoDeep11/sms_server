package modeep.backend.speech

import modeep.backend.shared.ChunkSaveResult
import modeep.backend.shared.TranslationStatus
import modeep.backend.shared.missingSequences
import modeep.backend.speech.entity.SpeechAudioChunkEntity
import modeep.backend.speech.entity.SpeechTranslationEntity
import modeep.backend.speech.repository.SpeechAudioChunkRepository
import modeep.backend.speech.repository.SpeechTranslationRepository
import org.springframework.beans.factory.annotation.Value
import org.springframework.stereotype.Service
import org.springframework.transaction.annotation.Transactional
import java.time.LocalDateTime
import java.util.*

@Service
class SpeechAudioService(
    private val translations: SpeechTranslationRepository,
    private val chunks: SpeechAudioChunkRepository,
    @Value("\${translation.storage.retention-hours:24}")
    private val retentionHours: Long,
) {
    /**
     * 청크를 저장한다. 메서드가 끝나면 커밋된 상태이므로 그 뒤에 ACK를 보내면 된다.
     * 이미 저장된 sequence(재전송)면 새로 저장하지 않고 duplicate로 알린다.
     */
    @Transactional
    fun save(chunk: SpeechAudioChunk, audio: ByteArray): ChunkSaveResult {
        val translation = translations.findByRequestId(chunk.requestId)
            ?: translations.save(
                SpeechTranslationEntity(
                    requestId = chunk.requestId,
                    status = TranslationStatus.RECEIVING,
                    expiresAt = LocalDateTime.now().plusHours(retentionHours),
                ),
            )
        val duplicate = chunks.existsBySpeechTranslationAndSequence(translation, chunk.sequence)
        if (!duplicate) {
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
        }
        return ChunkSaveResult(duplicate, lastContiguousSequence(translation))
    }

    /** 1부터 빠짐없이 저장된 마지막 순번. 1이 없으면 0이다. */
    private fun lastContiguousSequence(translation: SpeechTranslationEntity): Int = if (chunks.existsBySpeechTranslationAndSequence(translation, 1)) {
        chunks.findContiguousEnd(translation)
            ?: 0
    } else {
        0
    }

    /**
     * 1..lastSequence 중 저장되지 않은 번호를 최대 20개 돌려준다.
     * 빠진 번호가 없으면 요청을 PROCESSING으로 바꾸고 빈 목록을 돌려준다.
     */
    @Transactional
    fun commit(requestId: UUID, lastSequence: Int): List<Int> {
        val translation = translations.findByRequestId(requestId) ?: return missingSequences(emptySet(), lastSequence)
        val missing = missingSequences(chunks.findSequences(translation).toHashSet(), lastSequence)
        if (missing.isEmpty()) translation.status = TranslationStatus.PROCESSING
        return missing
    }
}
