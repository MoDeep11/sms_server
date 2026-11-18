package modeep.backend.sign.entity

import jakarta.persistence.Column
import jakarta.persistence.Entity
import jakarta.persistence.EnumType
import jakarta.persistence.Enumerated
import jakarta.persistence.GeneratedValue
import jakarta.persistence.GenerationType
import jakarta.persistence.Id
import jakarta.persistence.Table
import modeep.backend.shared.TranslationStatus
import java.math.BigDecimal
import java.time.LocalDateTime
import java.util.*

/** 수어→음성 요청 하나. 프레임 묶음([SignFrameEntity])의 부모다. */
@Entity
@Table(name = "sign_translation")
open class SignTranslationEntity(
    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    open val id: Long? = null,

    @Column(name = "request_id", nullable = false, unique = true)
    open val requestId: UUID,

    // 순서값(ORDINAL)으로 저장하면 enum 순서가 바뀔 때 기존 행의 의미가 바뀌므로 이름으로 저장한다.
    @Enumerated(EnumType.STRING)
    @Column(nullable = false, length = 20)
    open var status: TranslationStatus,

    @Column(name = "result_text", columnDefinition = "text")
    open val resultText: String? = null,

    @Column(name = "result_audio_object_key", length = 500)
    open val resultAudioObjectKey: String? = null,

    @Column(name = "audio_encoding", length = 30)
    open val audioEncoding: String? = null,

    @Column(precision = 5, scale = 4)
    open val confidence: BigDecimal? = null,

    @Column(name = "created_at", nullable = false)
    open val createdAt: LocalDateTime = LocalDateTime.now(),

    // 데이터 자동삭제처리를 위함
    @Column(name = "expires_at", nullable = false)
    open val expiresAt: LocalDateTime,
)
