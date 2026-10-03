package modeep.backend.translation.dto

import io.swagger.v3.oas.annotations.media.Schema

@Schema(description = "연결 모드. SPEECH_TO_TEXT: 음성→텍스트, SIGN_TO_SPEECH: 수어→음성")
enum class TranslationMode {
    SPEECH_TO_TEXT,
    SIGN_TO_SPEECH
}