package modeep.backend.translation.protocol.response

import io.swagger.v3.oas.annotations.media.Schema
import modeep.backend.shared.TranslationMode

/** 연결 성공 직후 서버가 보내는 READY 본문. [connectionId]는 임시 값이며 DB에 저장하지 않는다. */
@Schema(description = "READY의 data. 연결 정보와 클라이언트가 지켜야 할 미디어 전송 기준")
data class ReadyData(
    @Schema(description = "STOMP 세션 ID. 연결마다 바뀌는 임시 값이며 저장하지 않는다", example = "k3n1x9ab")
    val connectionId: String,
    @Schema(description = "핸드셰이크 query의 mode", example = "SPEECH_TO_TEXT")
    val mode: TranslationMode,
    val mediaPolicy: MediaPolicy = MediaPolicy(),
)

/** 클라이언트가 지켜야 하는 미디어 전송 기준. */
@Schema(description = "클라이언트가 지켜야 하는 미디어 전송 기준")
data class MediaPolicy(
    @Schema(description = "수어 영상 초당 프레임 수", example = "15")
    val videoFps: Int = 15,
    // 3장(0.2초) 묶음: 1장보다 메시지·DB 트랜잭션이 1/3, 15장(1초)보다 프레임→저장 지연이 짧다 (docs/reliability-qna.md Q1)
    @Schema(description = "VIDEO_CHUNK 하나에 담을 프레임 수", example = "3")
    val videoFramesPerChunk: Int = 3,
    @Schema(description = "VIDEO_CHUNK 전송 간격(ms). videoFramesPerChunk / videoFps", example = "200")
    val videoChunkIntervalMs: Int = 200,
    @Schema(description = "AUDIO_CHUNK 전송 간격(ms)", example = "1000")
    val audioChunkIntervalMs: Int = 1000,
    @Schema(description = "STOMP 프레임 최대 크기(byte, 헤더 포함). 넘으면 STOMP ERROR 후 연결 종료", example = "8388608")
    val maxMessageBytes: Int = MAX_MESSAGE_BYTES,
) {
    companion object {
        /** WebSocket 전송 설정의 메시지 크기 제한과 같은 값이다. */
        const val MAX_MESSAGE_BYTES = 8_388_608
    }
}
