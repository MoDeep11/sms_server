package modeep.backend.translation.protocol.request

import io.swagger.v3.oas.annotations.media.Schema
import java.time.Instant
import java.util.*

/** 0.2초 분량(15fps 기준 3프레임)의 수어 영상 묶음 (VIDEO_CHUNK). 묶음 크기는 READY의 mediaPolicy를 따른다. */
data class VideoChunk(
    override val requestId: UUID,
    override val timestamp: Instant,
    override val sequence: Int,
    override val input: VideoInput,
) : MediaChunk()

@Schema(description = "VIDEO_CHUNK의 input. JPEG 프레임 묶음")
data class VideoInput(
    @Schema(description = "프레임 인코딩", allowableValues = ["JPEG"], example = "JPEG")
    override val encoding: String,
    @Schema(description = "프레임 가로(px). 1..4096, 모든 프레임과 일치해야 한다", example = "640", minimum = "1", maximum = "4096")
    val width: Int,
    @Schema(description = "프레임 세로(px). 1..4096, 모든 프레임과 일치해야 한다", example = "480", minimum = "1", maximum = "4096")
    val height: Int,
    @Schema(description = "초당 프레임 수. 1..120", example = "15", minimum = "1", maximum = "120")
    val fps: Int,
    @Schema(description = "프레임 목록. 1..60개, frameIndex가 계속 증가해야 한다")
    val frames: List<VideoFrame>,
    @Schema(description = "표정·입모양 등 비수지 신호 사용 여부. 생략하면 true", defaultValue = "true")
    val nonManualFeaturesEnabled: Boolean = true,
    @Schema(description = "인식 정확도를 높이기 위한 도메인 힌트(선택)", example = "병원", nullable = true)
    override val domainContext: String? = null,
) : MediaInput()

/** JPEG 한 장. [frameIndex]는 요청 전체에서 계속 증가한다. */
@Schema(description = "JPEG 프레임 한 장")
data class VideoFrame(
    @Schema(description = "요청 전체에서 계속 증가하는 프레임 번호", example = "1", minimum = "1")
    val frameIndex: Int,
    @Schema(description = "프레임을 캡처한 시각(UTC)", example = "2026-09-06T12:00:00.000Z")
    val capturedAt: Instant,
    @Schema(description = "Base64로 인코딩한 JPEG 바이트. width x height와 일치해야 한다")
    val contentBase64: String,
)
