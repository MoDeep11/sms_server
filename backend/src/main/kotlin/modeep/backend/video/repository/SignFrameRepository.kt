package modeep.backend.video.repository

import modeep.backend.video.entity.SignEntity
import org.springframework.data.jpa.repository.JpaRepository
import org.springframework.stereotype.Repository

@Repository
interface SignFrameRepository : JpaRepository<SignEntity, Long> {
}