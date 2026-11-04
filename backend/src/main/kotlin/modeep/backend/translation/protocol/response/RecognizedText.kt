package modeep.backend.translation.protocol.response

import io.swagger.v3.oas.annotations.media.Schema

/** 인식된 텍스트 결과(PARTIAL / FINAL)의 공통 필드. */
sealed class RecognizedText {
    @get:Schema(description = "인식 신뢰도 0.0..1.0", minimum = "0", maximum = "1")
    abstract val confidence: Double
}
