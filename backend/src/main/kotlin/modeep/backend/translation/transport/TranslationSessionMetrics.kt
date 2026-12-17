package modeep.backend.translation.transport

import io.micrometer.core.instrument.Gauge
import io.micrometer.core.instrument.MeterRegistry
import modeep.backend.shared.TranslationMode
import modeep.backend.translation.logging.withTranslationMdc
import modeep.backend.translation.metrics.ACTIVE_SESSIONS_METRIC
import org.slf4j.LoggerFactory
import org.springframework.context.event.EventListener
import org.springframework.messaging.simp.SimpMessageHeaderAccessor
import org.springframework.stereotype.Component
import org.springframework.web.socket.messaging.SessionConnectEvent
import org.springframework.web.socket.messaging.SessionDisconnectEvent
import java.util.concurrent.ConcurrentHashMap

/** 번역 STOMP 세션 수를 [ACTIVE_SESSIONS_METRIC] gauge로 내보내고 연결·종료를 로그로 남긴다. */
@Component
class TranslationSessionMetrics(meters: MeterRegistry) {
    private val log = LoggerFactory.getLogger(javaClass)
    private val sessions = ConcurrentHashMap<String, TranslationMode>()

    init {
        TranslationMode.entries.forEach { mode ->
            Gauge.builder(ACTIVE_SESSIONS_METRIC, sessions) { map -> map.values.count { it == mode }.toDouble() }
                .tag("mode", mode.name)
                .register(meters)
        }
    }

    @EventListener
    fun connected(event: SessionConnectEvent) {
        val accessor = SimpMessageHeaderAccessor.wrap(event.message)
        val sessionId = accessor.sessionId ?: return
        val mode = accessor.sessionAttributes?.get(TranslationHandshakeInterceptor.ATTR_TRANSLATION_MODE) as? TranslationMode ?: return
        sessions[sessionId] = mode
        withTranslationMdc(sessionId = sessionId) { log.info("Translation session connected: mode={}", mode) }
    }

    /** 종료 이벤트는 한 세션에 여러 번 올 수 있어서 처음 한 번만 센다. */
    @EventListener
    fun disconnected(event: SessionDisconnectEvent) {
        val mode = sessions.remove(event.sessionId) ?: return
        withTranslationMdc(sessionId = event.sessionId) {
            log.info("Translation session closed: mode={}, closeStatus={}", mode, event.closeStatus.code)
        }
    }
}
