package modeep.backend.shared.translation.dto.response

import modeep.backend.shared.translation.dto.TranslationStatus

/**
 * 청크가 DB에 커밋됐다는 응답 (명세 4.5).
 *
 * @property acknowledgedSequence 방금 저장을 확인한 청크 순번
 * @property lastStoredSequence 서버에 저장된 마지막 순번
 * @property nextExpectedSequence 클라이언트가 다음에 보내야 할 순번. 재전송 기준이다
 * @property duplicate true면 이미 저장돼 있던 청크의 재전송이라 새 행을 만들지 않았다
 */
data class AckData(
    val status: TranslationStatus,
    val acknowledgedSequence: Int,
    val lastStoredSequence: Int = acknowledgedSequence,
    val nextExpectedSequence: Int = lastStoredSequence + 1,
    val duplicate: Boolean,
)
