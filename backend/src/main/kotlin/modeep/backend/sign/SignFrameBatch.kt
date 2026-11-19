package modeep.backend.sign

import java.time.Instant
import java.util.UUID

/**
 * sign 모듈에 수어 프레임 묶음(VIDEO_CHUNK 하나)을 저장할 때 넘기는 값. 전송 프로토콜(translation) 타입에 의존하지 않는다.
 *
 * [fps]·[sentAt]·[nonManualFeaturesEnabled]·[domainContext]는 재연결·재시도 때 DB에서 AI로 같은 묶음을 다시 보내려고 함께 저장한다.
 */
data class SignFrameBatch(
    val requestId: UUID,
    val sequence: Int,
    val encoding: String,
    val width: Int,
    val height: Int,
    val fps: Int,
    val frames: List<SignFrame>,
    val sentAt: Instant,
    val nonManualFeaturesEnabled: Boolean,
    val domainContext: String?,
)

/** JPEG 한 장. [frameIndex]는 요청 전체에서 계속 증가한다. */
class SignFrame(
    val frameIndex: Int,
    val capturedAt: Instant,
    val jpeg: ByteArray,
)
