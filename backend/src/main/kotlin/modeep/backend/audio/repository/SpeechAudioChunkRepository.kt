package modeep.backend.audio.repository

import modeep.backend.audio.entity.SpeechAudioChunkEntity
import modeep.backend.audio.entity.SpeechTranslationEntity
import org.springframework.data.jpa.repository.JpaRepository
import org.springframework.data.jpa.repository.Query
import org.springframework.data.repository.query.Param

interface SpeechAudioChunkRepository : JpaRepository<SpeechAudioChunkEntity, Long> {
    fun existsBySpeechTranslationAndSequence(speechTranslation: SpeechTranslationEntity, sequence: Int): Boolean

    @Query("select c.sequence from SpeechAudioChunkEntity c where c.speechTranslation = :translation")
    fun findSequences(@Param("translation") translation: SpeechTranslationEntity): List<Int>
}
