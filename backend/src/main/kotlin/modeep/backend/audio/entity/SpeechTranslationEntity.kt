package modeep.backend.audio.entity

import jakarta.persistence.Column
import jakarta.persistence.Entity
import jakarta.persistence.GeneratedValue
import jakarta.persistence.GenerationType
import jakarta.persistence.Id
import jakarta.persistence.Table
import java.math.BigDecimal
import java.time.LocalDateTime
import java.util.UUID

@Entity
@Table(name = "speech_translation")
open class SpeechTranslationEntity(
    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    open val id: Long? = null,

    @Column(name = "request_id", nullable = false, unique = true)
    open val requestId: UUID,

    // TODO: translation_status의 값이 정의되면 공통 enum으로 교체한다.
    @Column(nullable = false)
    open var status: String,

    @Column(name = "last_stored_sequence", nullable = false)
    open var lastStoredSequence: Int,

    @Column(name = "result_text", columnDefinition = "text")
    open val resultText: String? = null,

    @Column(precision = 5, scale = 4)
    open val confidence: BigDecimal? = null,

    @Column(name = "created_at", nullable = false)
    open val createdAt: LocalDateTime = LocalDateTime.now(),

    @Column(name = "expires_at", nullable = false)
    open val expiresAt: LocalDateTime,
)
