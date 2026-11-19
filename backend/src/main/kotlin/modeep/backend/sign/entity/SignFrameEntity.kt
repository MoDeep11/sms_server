package modeep.backend.sign.entity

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

/**
 * VIDEO_CHUNK 하나(프레임 묶음)를 한 행으로 저장한다.
 *
 * S3를 붙이기 전까지는 JPEG 프레임들을 [frameData]에 묶어 넣는다 (형식은 [modeep.backend.sign.SignFramePacking]).
 * 한 요청 안에서 sequence는 한 번만 저장된다: (sign_translation_id, sequence) 복합 유일 제약.
 */
@Entity
@Table(
    name = "sign_frame_batch",
    uniqueConstraints = [
        UniqueConstraint(
            name = "uk_sign_frame_batch_translation_sequence",
            columnNames = ["sign_translation_id", "sequence"],
        ),
    ],
)
open class SignFrameEntity(
    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    open val id: Long? = null,

    @OnDelete(action = OnDeleteAction.CASCADE)
    @ManyToOne(fetch = FetchType.LAZY, optional = false)
    @JoinColumn(name = "sign_translation_id", nullable = false)
    open val signTranslation: SignTranslationEntity,

    @Column(nullable = false)
    open val sequence: Int,

//    @Column(name = "first_frame_index", nullable = false)
//    open val firstFrameIndex: Int,
//
//    @Column(name = "last_frame_index", nullable = false)
//    open val lastFrameIndex: Int,

//    @Column(name = "frame_count", nullable = false)
//    open val frameCount: Int,

    @Column(nullable = false, length = 20)
    open val encoding: String,

    @Column(nullable = false)
    open val width: Int,

    @Column(nullable = false)
    open val height: Int,

    @Column(name = "frame_data", nullable = false, columnDefinition = "bytea")
    open val frameData: ByteArray,

    // 아래 값은 재전송 때 AI로 보낼 묶음을 DB에서 다시 만들려고 저장한다. 추가 전에 저장된 행은 비어 있다.
    @Column
    open val fps: Int? = null,

    @Column(name = "sent_at")
    open val sentAt: Instant? = null,

    @Column(name = "non_manual_features_enabled")
    open val nonManualFeaturesEnabled: Boolean? = null,

    @Column(name = "domain_context", columnDefinition = "text")
    open val domainContext: String? = null,

    @Column(name = "received_at", nullable = false)
    open val receivedAt: LocalDateTime = LocalDateTime.now(),
)
