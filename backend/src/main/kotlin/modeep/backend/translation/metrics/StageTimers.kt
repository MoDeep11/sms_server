package modeep.backend.translation.metrics

import io.micrometer.core.instrument.MeterRegistry
import io.micrometer.core.instrument.Timer
import java.util.concurrent.TimeUnit

/** 서버 구간별 소요 시간 타이머 이름. 구간은 `stage` 태그로 나눈다. */
const val STAGE_METRIC = "translation.stage"

/** 구간 이름. 수신 → 저장 → ACK 순서다. */
object Stage {
    /** JSON 파싱과 검증 */
    const val DECODE = "decode"

    /** base64 해제 + DB 트랜잭션 커밋까지 */
    const val DB_SAVE = "db_save"

    /** 응답을 STOMP 아웃바운드 채널에 넘기기까지 (소켓 쓰기는 비동기라 포함되지 않는다) */
    const val ACK_SEND = "ack_send"

    /** 컨트롤러가 메시지를 받은 순간부터 응답을 모두 넘기기까지 */
    const val HANDLE_TOTAL = "handle_total"
}

fun MeterRegistry.stageTimer(stage: String): Timer =
    Timer.builder(STAGE_METRIC)
        .tag("stage", stage)
        .publishPercentiles(0.5, 0.95, 0.99)
        .register(this)

/** [block]이 걸린 시간을 [stage] 타이머에 기록한다. 예외가 나도 기록한다. */
inline fun <T> MeterRegistry.timed(stage: String, block: () -> T): T {
    val startedAt = System.nanoTime()
    try {
        return block()
    } finally {
        stageTimer(stage).record(System.nanoTime() - startedAt, TimeUnit.NANOSECONDS)
    }
}
