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
import java.time.ZoneId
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
                    fps = batch.fps,
                    sentAt = batch.sentAt,
                    nonManualFeaturesEnabled = batch.nonManualFeaturesEnabled,
                    domainContext = batch.domainContext,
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

    /**
     * [fromSequence] 이상으로 저장된 묶음을 순번 순서로 돌려준다. AI 스트림을 새로 열어 DB의 묶음을 다시 보낼 때 쓴다.
     * 재전송용 값을 저장하기 전에 들어온 행은 받은 시각, [DEFAULT_FPS], 비수지 신호 사용(true)으로 채운다.
     */
    @Transactional(readOnly = true)
    fun storedBatches(requestId: UUID, fromSequence: Int): List<SignFrameBatch> {
        val translation = translations.findByRequestId(requestId) ?: return emptyList()
        return batches.findBySignTranslationAndSequenceGreaterThanEqualOrderBySequence(translation, fromSequence).map {
            SignFrameBatch(
                requestId = requestId,
                sequence = it.sequence,
                encoding = it.encoding,
                width = it.width,
                height = it.height,
                fps = it.fps ?: DEFAULT_FPS,
                frames = SignFramePacking.unpack(it.frameData),
                sentAt = it.sentAt ?: it.receivedAt.atZone(ZoneId.systemDefault()).toInstant(),
                nonManualFeaturesEnabled = it.nonManualFeaturesEnabled ?: true,
                domainContext = it.domainContext,
            )
        }
    }

    private companion object {
        const val DEFAULT_FPS = 15
    }
}
