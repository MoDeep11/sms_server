package modeep.backend.audio.repository

import modeep.backend.audio.entity.SpeechTranslationEntity
import org.springframework.data.jpa.repository.JpaRepository
import java.util.UUID

interface SpeechTranslationRepository : JpaRepository<SpeechTranslationEntity, Long> {
    fun findByRequestId(requestId: UUID): SpeechTranslationEntity?
}
