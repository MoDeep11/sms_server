package modeep.backend.video.entity

import jakarta.persistence.Column
import jakarta.persistence.Entity
import jakarta.persistence.GeneratedValue
import jakarta.persistence.GenerationType
import jakarta.persistence.Id
import jakarta.persistence.Table
import lombok.AccessLevel
import lombok.NoArgsConstructor
import java.time.LocalDateTime
import java.util.UUID

@Entity
@Table(name = "sign")
@NoArgsConstructor(access = AccessLevel.PROTECTED)
class SignEntity ( // todo -> 컬럼 null 여부 고민해보기
    @Id @GeneratedValue(strategy = GenerationType.IDENTITY)
    val id: Long,

    @Column(nullable = false)
    val requestId: UUID,

    @Column(nullable = false)
    val status: String, // 나중에 enum 객체 정의해서 그거로 바꾸기

    @Column(nullable = false)
    val lastStoredSequence: Long,

    @Column(nullable = false)
    val resultAudioObjectKey: String,

    @Column(nullable = false)
    val audioEncoding: String,

    @Column(nullable = false)
    val confidence: Double,

    @Column(nullable = false)
    val createdAt: LocalDateTime = LocalDateTime.now(),

    @Column(nullable = false)
    val expiresAt: LocalDateTime,

    )