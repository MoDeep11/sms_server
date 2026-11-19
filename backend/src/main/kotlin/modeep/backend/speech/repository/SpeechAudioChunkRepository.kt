package modeep.backend.speech.repository

import modeep.backend.speech.entity.SpeechAudioChunkEntity
import modeep.backend.speech.entity.SpeechTranslationEntity
import org.springframework.data.jpa.repository.JpaRepository
import org.springframework.data.jpa.repository.Query
import org.springframework.data.repository.query.Param

interface SpeechAudioChunkRepository : JpaRepository<SpeechAudioChunkEntity, Long> {
    fun existsBySpeechTranslationAndSequence(speechTranslation: SpeechTranslationEntity, sequence: Int): Boolean

    fun findBySpeechTranslationAndSequenceGreaterThanEqualOrderBySequence(
        speechTranslation: SpeechTranslationEntity,
        sequence: Int,
    ): List<SpeechAudioChunkEntity>

    @Query("select c.sequence from SpeechAudioChunkEntity c where c.speechTranslation = :translation")
    fun findSequences(@Param("translation") translation: SpeechTranslationEntity): List<Int>

    /** 다음 순번이 저장되지 않은 가장 작은 순번. 1이 저장돼 있다면 1부터 빠짐없이 이어진 마지막 순번이다. */
    @Query(
        """
        select min(c.sequence) from SpeechAudioChunkEntity c
        where c.speechTranslation = :translation
          and not exists (
            select n.id from SpeechAudioChunkEntity n
            where n.speechTranslation = :translation and n.sequence = c.sequence + 1
          )
        """,
    )
    fun findContiguousEnd(@Param("translation") translation: SpeechTranslationEntity): Int?
}
