package modeep.backend.sign

import modeep.backend.shared.ChunkSaveResult
import modeep.backend.shared.TranslationStatus
import modeep.backend.shared.missingSequences
import modeep.backend.sign.entity.SignFrameEntity
import modeep.backend.sign.entity.SignTranslationEntity
import modeep.backend.sign.repository.SignFrameRepository
import modeep.backend.sign.repository.SignTranslationRepository
import org.springframework.beans.factory.annotation.Value
import org.springframework.stereotype.Service
import org.springframework.transaction.annotation.Transactional
import java.time.LocalDateTime
import java.util.*

/** 수어 프레임 묶음 저장. 음성([modeep.backend.speech.SpeechAudioService])과 같은 규칙을 따른다. */
@Service
class SignFrameService(
    private val translations: SignTranslationRepository,
    private val batches: SignFrameRepository,
    @Value("\${translation.storage.retention-hours:24}")
    private val retentionHours: Long,
) {
    /**
     * 프레임 묶음을 저장한다. 메서드가 끝나면 커밋된 상태이므로 그 뒤에 ACK를 보내면 된다.
     * 이미 저장된 sequence(재전송)면 새로 저장하지 않고 duplicate로 알린다.
     */
    @Transactional
    fun save(batch: SignFrameBatch): ChunkSaveResult {
        val translation = translations.findByRequestId(batch.requestId)
            ?: translations.save(
                SignTranslationEntity(
                    requestId = batch.requestId,
                    status = TranslationStatus.RECEIVING,
                    expiresAt = LocalDateTime.now().plusHours(retentionHours),
                ),
            )
        val duplicate = batches.existsBySignTranslationAndSequence(translation, batch.sequence)
        if (!duplicate) {
            batches.save(
                SignFrameEntity(
                    signTranslation = translation,
                    sequence = batch.sequence,
                    encoding = batch.encoding,
                    width = batch.width,
                    height = batch.height,
                    frameData = SignFramePacking.pack(batch.frames),
                ),
            )
        }
        return ChunkSaveResult(duplicate, lastContiguousSequence(translation))
    }

    /** 1부터 빠짐없이 저장된 마지막 순번. 1이 없으면 0이다. */
    private fun lastContiguousSequence(translation: SignTranslationEntity): Int = if (batches.existsBySignTranslationAndSequence(translation, 1)) {
        batches.findContiguousEnd(translation)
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
        val missing = missingSequences(batches.findSequences(translation).toHashSet(), lastSequence)
        if (missing.isEmpty()) translation.status = TranslationStatus.PROCESSING
        return missing
    }
}
