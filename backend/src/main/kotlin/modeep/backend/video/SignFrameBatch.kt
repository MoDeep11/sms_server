package modeep.backend.video

import java.time.Instant
import java.util.UUID

/** video 모듈에 수어 프레임 묶음(VIDEO_CHUNK 하나)을 저장할 때 넘기는 값. 전송 프로토콜(translation) 타입에 의존하지 않는다. */
data class SignFrameBatch(
    val requestId: UUID,
    val sequence: Int,
    val encoding: String,
    val width: Int,
    val height: Int,
    val fps: Int,
    val frames: List<SignFrame>,
)

/** JPEG 한 장. [frameIndex]는 요청 전체에서 계속 증가한다. */
class SignFrame(
    val frameIndex: Int,
    val capturedAt: Instant,
    val jpeg: ByteArray,
)

/**
 * 수어 프레임 묶음 저장 결과.
 *
 * @property duplicate true면 이미 저장돼 있던 sequence라 새 행을 만들지 않았다
 * @property lastStoredSequence 1부터 빠짐없이 저장된 마지막 순번. 1이 없으면 0
 */
data class SignFrameSaveResult(
    val duplicate: Boolean,
    val lastStoredSequence: Int,
)
