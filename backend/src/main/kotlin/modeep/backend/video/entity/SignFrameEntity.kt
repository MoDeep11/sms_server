package modeep.backend.video.entity

import jakarta.persistence.Column
import jakarta.persistence.Entity
import jakarta.persistence.FetchType
import jakarta.persistence.GeneratedValue
import jakarta.persistence.GenerationType
import jakarta.persistence.Id
import jakarta.persistence.JoinColumn
import jakarta.persistence.ManyToOne
import jakarta.persistence.Table
import lombok.AccessLevel
import lombok.NoArgsConstructor
import java.time.LocalDateTime

@Table(name = "sign_frame_batch")
@NoArgsConstructor(access = AccessLevel.PROTECTED)
@Entity
class SignFrameEntity (
    @Id @GeneratedValue(strategy = GenerationType.IDENTITY)
    val id: Long,

    @ManyToOne(fetch = FetchType.LAZY, optional = false)
    @JoinColumn(name = "sign_translation_id", nullable = false, unique = true)
    val signTranslationId: SignEntity,

    @Column(nullable = false, unique = true)
    val sequence: Int,

    @Column(length = 500)
    val s3ObjectKey: String,

    @Column(nullable = false)
    val frameCount: Int,

    @Column(nullable = false, length = 20)
    val encoding: String,

    @Column(nullable = true, length = 64, columnDefinition = "char(64)")
    val checksumSha256: String? = null,

    @Column(nullable = false)
    val receivedAt: LocalDateTime,
    )
