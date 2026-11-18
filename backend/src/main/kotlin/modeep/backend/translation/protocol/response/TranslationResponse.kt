package modeep.backend.translation.protocol.response

import com.fasterxml.jackson.annotation.JsonInclude
import io.swagger.v3.oas.annotations.media.Schema
import java.util.*

/**
 * 서버 → 클라이언트 응답 봉투. 영속성 엔티티는 소켓으로 직접 직렬화하지 않는다.
 *
 * [type]은 READY / ACK / PARTIAL / FINAL / FALLBACK / ERROR 중 하나이고,
 * 성공 시 [data], 실패 시 [error]가 채워진다.
 */
data class TranslationResponse(
    val type: String,
    @get:JsonInclude(JsonInclude.Include.NON_NULL)
    val requestId: UUID? = null,
    val success: Boolean = true,
    val data: Any? = null,
    val error: TranslationError? = null,
)

/** 에러 응답 본문 (명세 8). [details]에는 SEQUENCE_GAP의 누락 순번 같은 부가 정보를 담는다. */
@Schema(description = "ERROR의 error. 오류 코드와 재시도 가능 여부")
data class TranslationError(
    @Schema(
        description = "오류 코드. INVALID_MESSAGE(JSON 구조/필드 오류), INVALID_MEDIA(Base64/JPEG/PCM 손상), " +
            "UNSUPPORTED_MEDIA_FORMAT(지원하지 않는 인코딩), MODE_INPUT_MISMATCH(연결 모드와 입력 종류 불일치), " +
            "SEQUENCE_GAP(COMMIT 전 빠진 청크), STORAGE_UNAVAILABLE(저장 실패), MODEL_UNAVAILABLE(AI 서버·모델 장애), " +
            "PROCESSING_TIMEOUT(COMMIT 뒤 처리 제한 시간 초과), INTERNAL_ERROR(서버 내부 오류)",
        allowableValues = [
            "INVALID_MESSAGE", "INVALID_MEDIA", "UNSUPPORTED_MEDIA_FORMAT", "MODE_INPUT_MISMATCH",
            "SEQUENCE_GAP", "STORAGE_UNAVAILABLE", "MODEL_UNAVAILABLE", "PROCESSING_TIMEOUT", "INTERNAL_ERROR",
        ],
        example = "SEQUENCE_GAP",
    )
    val code: String,
    @Schema(description = "사람이 읽는 오류 설명", example = "저장되지 않은 sequence가 있어 최종 처리를 시작할 수 없습니다.")
    val message: String,
    @Schema(description = "true면 같은 요청을 다시 보내 복구할 수 있다", example = "true")
    val retryable: Boolean,
    @Schema(
        description = "부가 정보. SEQUENCE_GAP은 missingSequences(빠진 순번, 최대 20개)를 담는다. 없으면 빈 객체",
        example = "{\"missingSequences\": [2]}",
    )
    val details: Map<String, Any> = emptyMap(),
)
