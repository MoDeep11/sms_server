package modeep.backend.shared.translation.dto.response

import modeep.backend.shared.translation.dto.TranslationMode

/** 연결 성공 직후 서버가 보내는 READY 본문. [connectionId]는 임시 값이며 DB에 저장하지 않는다. */
data class ReadyData(
    val connectionId: String,
    val mode: TranslationMode,
    val clientType: String,
    val mediaPolicy: MediaPolicy = MediaPolicy(),
)

/** 클라이언트가 지켜야 하는 미디어 전송 기준. */
data class MediaPolicy(
    val videoFps: Int = 15,
    val videoFramesPerChunk: Int = 15,
    val videoChunkIntervalMs: Int = 1000,
    val audioChunkIntervalMs: Int = 1000,
    val maxMessageBytes: Int = 8_388_608,
)
