package modeep.backend.video.entity

import jakarta.persistence.AccessType
import jakarta.persistence.Column
import jakarta.persistence.Entity
import jakarta.persistence.FetchType
import jakarta.persistence.GeneratedValue
import jakarta.persistence.GenerationType
import jakarta.persistence.Id
import jakarta.persistence.JoinColumn
import jakarta.persistence.ManyToOne
import jakarta.persistence.OneToMany
import jakarta.persistence.Table
import lombok.AccessLevel
import lombok.NoArgsConstructor
import java.time.LocalDateTime
import java.util.zip.Checksum

@Table(name = "sign_frame")
@NoArgsConstructor(access = AccessLevel.PROTECTED)
@Entity
class SignFrameEntity (// todo -> 컬럼 null 여부 고민해보기
    @Id @GeneratedValue(strategy = GenerationType.IDENTITY)
    val id: Long,

    @ManyToOne(fetch = FetchType.LAZY)
    @JoinColumn(name = "frame_id")
    val signTranslationId: SignEntity? = null,

    @Column(nullable = false)
    val sequence: Long,

    @Column(nullable = false)
    val s3ObjectKey: String,

    @Column(nullable = false)
    val frameCount: Long,

    @Column(nullable = false)
    val encoding: String,

    @Column(nullable = false)
    val checksumSha256: String,

    @Column(nullable = false)
    val receivedAt: LocalDateTime,
    )
