package modeep.backend.video.repository

import modeep.backend.video.entity.SignEntity
import org.springframework.data.jpa.repository.JpaRepository
import java.util.UUID

interface SignRepository : JpaRepository<SignEntity, Long> {
    fun findByRequestId(requestId: UUID): SignEntity?
}
