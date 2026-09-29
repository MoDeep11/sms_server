package modeep.backend.shared.translation.dto.request

import java.time.Instant
import java.util.UUID

/** 클라이언트 → 서버 메시지(VIDEO_CHUNK / AUDIO_CHUNK / COMMIT)의 공통 필드. */
sealed class TranslationCommand {
    /** 한 문장의 변환 요청 전체를 식별하는 UUID. 청크와 COMMIT이 같은 값을 쓴다. */
    abstract val requestId: UUID

    /** 메시지 생성 시각. 추적·순서 확인용이며 TTL 계산에는 서버 시각을 쓴다. */
    abstract val timestamp: Instant
}
