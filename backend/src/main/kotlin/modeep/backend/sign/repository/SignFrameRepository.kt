package modeep.backend.sign.repository

import modeep.backend.sign.entity.SignFrameEntity
import modeep.backend.sign.entity.SignTranslationEntity
import org.springframework.data.jpa.repository.JpaRepository
import org.springframework.data.jpa.repository.Query
import org.springframework.data.repository.query.Param

interface SignFrameRepository : JpaRepository<SignFrameEntity, Long> {
    fun existsBySignTranslationAndSequence(signTranslation: SignTranslationEntity, sequence: Int): Boolean

    fun findBySignTranslationAndSequenceGreaterThanEqualOrderBySequence(
        signTranslation: SignTranslationEntity,
        sequence: Int,
    ): List<SignFrameEntity>

    @Query("select f.sequence from SignFrameEntity f where f.signTranslation = :translation")
    fun findSequences(@Param("translation") translation: SignTranslationEntity): List<Int>

    /** 다음 순번이 저장되지 않은 가장 작은 순번. 1이 저장돼 있다면 1부터 빠짐없이 이어진 마지막 순번이다. */
    @Query(
        """
        select min(f.sequence) from SignFrameEntity f
        where f.signTranslation = :translation
          and not exists (
            select n.id from SignFrameEntity n
            where n.signTranslation = :translation and n.sequence = f.sequence + 1
          )
        """,
    )
    fun findContiguousEnd(@Param("translation") translation: SignTranslationEntity): Int?
}
