package modeep.backend.shared.translation.dto.request

import java.time.Instant
import java.util.UUID

/** 1초 분량(약 15프레임)의 수어 영상 묶음 (VIDEO_CHUNK). */
data class VideoChunk(
    override val requestId: UUID,
    override val timestamp: Instant,
    override val sequence: Int,
    override val input: VideoInput,
) : MediaChunk()

data class VideoInput(
    override val encoding: String,
    val width: Int,
    val height: Int,
    val fps: Int,
    val frames: List<VideoFrame>,
    val nonManualFeaturesEnabled: Boolean = true,
    override val domainContext: String? = null,
) : MediaInput()

/** JPEG 한 장. [frameIndex]는 요청 전체에서 계속 증가한다. */
data class VideoFrame(
    val frameIndex: Int,
    val capturedAt: Instant,
    val contentBase64: String,
)
