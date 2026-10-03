package modeep.backend.translation.dto.response

import io.swagger.v3.oas.annotations.media.Schema
import modeep.backend.translation.TranslationStatus
import modeep.backend.translation.dto.TranslationMode

/** 변환 결과를 담는 PARTIAL / FINAL / FALLBACK 본문의 공통 필드. */
sealed class TranslationResultData {
    @get:Schema(description = "연결 모드", example = "SPEECH_TO_TEXT")
    abstract val mode: TranslationMode

    @get:Schema(description = "처리 상태", example = "RECEIVING")
    abstract val status: TranslationStatus
}
