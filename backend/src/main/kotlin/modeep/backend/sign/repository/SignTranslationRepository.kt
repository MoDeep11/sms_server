package modeep.backend.sign.repository

import modeep.backend.sign.entity.SignTranslationEntity
import org.springframework.data.jpa.repository.JpaRepository
import java.util.UUID

interface SignTranslationRepository : JpaRepository<SignTranslationEntity, Long> {
    fun findByRequestId(requestId: UUID): SignTranslationEntity?
}
