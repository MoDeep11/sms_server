package modeep.backend.translation.dto

import io.swagger.v3.oas.annotations.media.Schema

/** 변환 요청의 처리 상태 (명세 4.4). */
@Schema(description = "변환 요청의 처리 상태")
enum class TranslationStatus {
    /** 미디어 청크를 수신·저장하면서 AI 서버가 중간 텍스트를 생성하는 중. */
    RECEIVING,

    /** COMMIT 이후 중간 텍스트를 확정하고 최종 결과를 생성하는 중. */
    PROCESSING,

    /** 최종 결과 생성 완료, 또는 낮은 신뢰도로 fallback 결과 확정. */
    COMPLETED,

    /** 복구할 수 없는 처리 실패. */
    FAILED,
}
