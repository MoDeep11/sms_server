package modeep.backend.video.entity

import jakarta.persistence.Column
import jakarta.persistence.Entity
import jakarta.persistence.GeneratedValue
import jakarta.persistence.GenerationType
import jakarta.persistence.Id
import jakarta.persistence.Table
import lombok.AccessLevel
import lombok.NoArgsConstructor
import java.math.BigDecimal
import java.time.LocalDateTime
import java.util.UUID

@Entity
@Table(name = "sign_translation")
@NoArgsConstructor(access = AccessLevel.PROTECTED)
class SignEntity (
    @Id @GeneratedValue(strategy = GenerationType.IDENTITY)
    val id: Long,

    @Column(nullable = false)
    val requestId: UUID,

    @Column(nullable = false)
    val status: String, // 나중에 enum 객체 정의해서 그거로 바꾸기

    @Column(nullable = true)
    val resultText : String?,

    @Column(nullable = false)
    val lastStoredSequence: Int,

    @Column(nullable = true, length = 500)
    val resultAudioObjectKey: String? = null,

    @Column(nullable = true, length = 30)
    val audioEncoding: String? = null,

    @Column(nullable = true, precision = 5, scale = 4)
    val confidence: BigDecimal? = null,

    @Column(nullable = false)
    val createdAt: LocalDateTime = LocalDateTime.now(),

    @Column(nullable = false)
    val expiresAt: LocalDateTime,

    )
