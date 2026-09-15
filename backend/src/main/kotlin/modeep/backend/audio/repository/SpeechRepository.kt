package modeep.backend.audio.repository

import modeep.backend.audio.entity.SpeechAudioChunkEntity
import org.springframework.data.jpa.repository.JpaRepository

interface SpeechRepository : JpaRepository<SpeechAudioChunkEntity, Long>{
}