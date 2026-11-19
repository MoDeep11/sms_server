package modeep.backend.speech.entity

import jakarta.persistence.Column
import jakarta.persistence.Entity
import jakarta.persistence.FetchType
import jakarta.persistence.GeneratedValue
import jakarta.persistence.GenerationType
import jakarta.persistence.Id
import jakarta.persistence.JoinColumn
import jakarta.persistence.ManyToOne
import jakarta.persistence.Table
import jakarta.persistence.UniqueConstraint
import org.hibernate.annotations.OnDelete
import org.hibernate.annotations.OnDeleteAction
import java.time.Instant
import java.time.LocalDateTime

@Entity
@Table(
    name = "speech_audio_chunk",
    uniqueConstraints = [
        UniqueConstraint(
            name = "uk_speech_chunk_translation_sequence",
            columnNames = ["speech_translation_id", "sequence"],
        ),
    ],
)
open class SpeechAudioChunkEntity(
    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    open val id: Long? = null,

    @OnDelete(action = OnDeleteAction.CASCADE)
    @ManyToOne(fetch = FetchType.LAZY, optional = false)
    @JoinColumn(name = "speech_translation_id", nullable = false)
    open val speechTranslation: SpeechTranslationEntity,

    @Column(nullable = false)
    open val sequence: Int,

    @Column(name = "audio_data", nullable = false, columnDefinition = "bytea")
    open val audioData: ByteArray,

    @Column(nullable = false, length = 30)
    open val encoding: String,

    @Column(name = "duration_ms", nullable = false)
    open val durationMs: Int,

    @Column(name = "sample_rate_hz")
    open val sampleRateHz: Int? = null,

    @Column
    open val channels: Int? = null,

    // 아래 값은 재전송 때 AI로 보낼 청크를 DB에서 다시 만들려고 저장한다. 추가 전에 저장된 행은 비어 있다.
    @Column(name = "sent_at")
    open val sentAt: Instant? = null,

    @Column(name = "captured_at")
    open val capturedAt: Instant? = null,

    @Column(length = 35)
    open val locale: String? = null,

    @Column(name = "domain_context", columnDefinition = "text")
    open val domainContext: String? = null,

    @Column(name = "received_at", nullable = false)
    open val receivedAt: LocalDateTime = LocalDateTime.now(),
)
