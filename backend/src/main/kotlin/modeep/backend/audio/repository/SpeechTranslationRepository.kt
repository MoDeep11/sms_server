package modeep.backend.audio.repository

import modeep.backend.audio.entity.SpeechTranslationEntity
import org.springframework.data.jpa.repository.JpaRepository

interface SpeechTranslationRepository: JpaRepository<SpeechTranslationEntity, Long> {
}