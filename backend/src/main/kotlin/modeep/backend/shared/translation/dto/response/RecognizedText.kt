package modeep.backend.shared.translation.dto.response

/** 인식된 텍스트 결과(PARTIAL / FINAL)의 공통 필드. */
sealed class RecognizedText {
    abstract val confidence: Double
}
