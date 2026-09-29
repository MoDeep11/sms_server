package modeep.backend.shared.translation.dto.response

import modeep.backend.shared.translation.dto.TranslationMode
import modeep.backend.shared.translation.dto.TranslationStatus

/** 변환 결과를 담는 PARTIAL / FINAL / FALLBACK 본문의 공통 필드. */
sealed class TranslationResultData {
    abstract val mode: TranslationMode
    abstract val status: TranslationStatus
}
