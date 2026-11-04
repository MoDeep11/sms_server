package modeep.backend.audio

import modeep.backend.audio.entity.SpeechAudioChunkEntity
import modeep.backend.audio.entity.SpeechTranslationEntity
import modeep.backend.audio.repository.SpeechAudioChunkRepository
import modeep.backend.audio.repository.SpeechTranslationRepository
import modeep.backend.translation.TranslationStatus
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
    fun save(chunk: SpeechAudioChunk, audio: ByteArray): SpeechAudioSaveResult {
        val translation = translations.findByRequestId(chunk.requestId)
            ?: translations.save(
                SpeechTranslationEntity(
                    requestId = chunk.requestId,
                    status = TranslationStatus.RECEIVING,
                    expiresAt = LocalDateTime.now().plusHours(retentionHours),
                ),
            )
        val duplicate = chunks.existsBySpeechTranslationAndSequence(translation, chunk.sequence)
        if (!duplicate) chunks.save(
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
        return SpeechAudioSaveResult(duplicate, lastContiguousSequence(translation))
    }

    /** 1부터 빠짐없이 저장된 마지막 순번. 1이 없으면 0이다. */
    private fun lastContiguousSequence(translation: SpeechTranslationEntity): Int =
        if (chunks.existsBySpeechTranslationAndSequence(translation, 1)) chunks.findContiguousEnd(translation)
            ?: 0 else 0

    /**
     * 1..lastSequence 중 저장되지 않은 번호를 최대 20개 돌려준다.
     * 빠진 번호가 없으면 요청을 PROCESSING으로 바꾸고 빈 목록을 돌려준다.
     */
    @Transactional
    fun commit(requestId: UUID, lastSequence: Int): List<Int> {
        val translation = translations.findByRequestId(requestId) ?: return (1..minOf(lastSequence, 20)).toList()
        val stored = chunks.findSequences(translation).toHashSet()
        val missing = (1..lastSequence).asSequence().filterNot { it in stored }.take(20).toList()
        if (missing.isEmpty()) translation.status = TranslationStatus.PROCESSING
        return missing
    }
}
