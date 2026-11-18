package modeep.backend.speech.repository

import modeep.backend.speech.entity.SpeechTranslationEntity
import org.springframework.data.jpa.repository.JpaRepository
import java.util.UUID

interface SpeechTranslationRepository : JpaRepository<SpeechTranslationEntity, Long> {
    fun findByRequestId(requestId: UUID): SpeechTranslationEntity?
}
