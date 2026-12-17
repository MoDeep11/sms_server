package modeep.backend.translation.metrics

import io.micrometer.core.instrument.Counter
import io.micrometer.core.instrument.MeterRegistry
import io.micrometer.core.instrument.Timer
import modeep.backend.shared.TranslationMode
import java.util.concurrent.TimeUnit

/**
 * AI 결과 수. FE에 결과(FINAL / FALLBACK / ERROR)를 보낼 때마다 1 늘어난다.
 * 태그: `mode`, `outcome`([AiOutcome]), `code`(ERROR 코드 · FALLBACK 사유 · 없으면 `none`).
 */
const val AI_RESULTS_METRIC = "translation.ai.results"

/** COMMIT을 AI로 넘긴 순간부터 결과가 나오기까지. 태그: `mode`, `outcome`. COMMIT 전에 끝난 요청은 기록하지 않는다. */
const val AI_DURATION_METRIC = "translation.ai.duration"

/** 결과와 상관없이 AI 스트림을 이어 가지 못한 횟수. 태그: `mode`, `reason`([AiStreamError]). */
const val AI_STREAM_ERRORS_METRIC = "translation.ai.stream.errors"

/** 열려 있는 번역 STOMP 세션 수. 태그: `mode`. */
const val ACTIVE_SESSIONS_METRIC = "translation.sessions.active"

/** [AI_RESULTS_METRIC]의 `outcome` 값. AI가 보낸 결과 종류이며, BE가 결과를 변환하다 실패하면 `conversion_failed`다. */
object AiOutcome {
    const val FINAL = "final"
    const val FALLBACK = "fallback"

    /** AI가 오류 응답을 보냈다 (`AiResult.Error`). */
    const val ERROR = "error"

    /** gRPC 호출 자체가 실패했다 (`AiResult.Failed`). `code`는 gRPC status다. */
    const val FAILED = "failed"

    /** BE 처리 제한 시간이 지났다 (`AiResult.TimedOut`). */
    const val TIMEOUT = "timeout"

    /** AI 결과를 FE 응답으로 바꾸다 실패했다 (합성 음성 저장 실패 등). */
    const val CONVERSION_FAILED = "conversion_failed"
}

/** [AI_STREAM_ERRORS_METRIC]의 `reason` 값. */
object AiStreamError {
    const val OPEN_FAILED = "open_failed"
    const val REPLAY_FAILED = "replay_failed"
    const val SEQUENCE_MISMATCH = "sequence_mismatch"
}

fun MeterRegistry.aiResult(mode: TranslationMode, outcome: String, code: String?) {
    Counter.builder(AI_RESULTS_METRIC)
        .tag("mode", mode.name)
        .tag("outcome", outcome)
        .tag("code", code ?: "none")
        .register(this)
        .increment()
}

fun MeterRegistry.aiDuration(mode: TranslationMode, outcome: String, nanos: Long) {
    Timer.builder(AI_DURATION_METRIC)
        .tag("mode", mode.name)
        .tag("outcome", outcome)
        // Prometheus에서 histogram_quantile로 인스턴스를 합쳐 볼 수 있도록 버킷을 내보낸다.
        .publishPercentileHistogram()
        .register(this)
        .record(nanos, TimeUnit.NANOSECONDS)
}

fun MeterRegistry.aiStreamError(mode: TranslationMode, reason: String) {
    Counter.builder(AI_STREAM_ERRORS_METRIC)
        .tag("mode", mode.name)
        .tag("reason", reason)
        .register(this)
        .increment()
}
