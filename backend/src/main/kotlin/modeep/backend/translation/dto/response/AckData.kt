package modeep.backend.translation.dto.response

import io.swagger.v3.oas.annotations.media.Schema
import modeep.backend.translation.dto.TranslationStatus

/**
 * 청크가 DB에 커밋됐다는 응답 (명세 4.5).
 *
 * @property acknowledgedSequence 방금 저장을 확인한 청크 순번
 * @property lastStoredSequence 1부터 빠짐없이 저장된 마지막 순번. 중간이 빠졌으면 빠진 번호 직전이다
 * @property nextExpectedSequence 클라이언트가 다음에 보내야 할 순번. 재전송 기준이다
 * @property duplicate true면 이미 저장돼 있던 청크의 재전송이라 새 행을 만들지 않았다
 */
@Schema(description = "ACK의 data. 저장이 끝난 청크를 알려 준다. 클라이언트는 ACK를 받은 청크만 버릴 수 있다")
data class AckData(
    @Schema(description = "RECEIVING: 청크 저장 완료 / PROCESSING: COMMIT 수락, 최종 처리 시작", example = "RECEIVING")
    val status: TranslationStatus,
    @Schema(description = "방금 저장을 확인한 청크 순번. COMMIT의 ACK에서는 lastSequence", example = "1")
    val acknowledgedSequence: Int,
    @Schema(description = "1부터 빠짐없이 저장된 마지막 순번. 중간이 빠졌으면 빠진 번호 직전 값이고, 재전송으로 줄어들지 않는다", example = "1")
    val lastStoredSequence: Int = acknowledgedSequence,
    @Schema(description = "클라이언트가 다음에 보내야 할 순번. 재연결 후 재전송 기준", example = "2")
    val nextExpectedSequence: Int = lastStoredSequence + 1,
    @Schema(description = "true면 이미 저장돼 있던 청크의 재전송이라 새로 저장하지 않았다", example = "false")
    val duplicate: Boolean,
)
