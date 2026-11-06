package modeep.backend.translation.transport

import modeep.backend.translation.protocol.response.TranslationResponse
import org.springframework.messaging.simp.SimpMessageHeaderAccessor
import org.springframework.messaging.simp.SimpMessageType
import org.springframework.messaging.simp.SimpMessagingTemplate
import org.springframework.stereotype.Component

/**
 * STOMP sessionId로 지정한 연결의 `/user/queue/translations`에만 응답을 보낸다.
 *
 * 요청 처리 중의 ACK뿐 아니라 AI 결과처럼 나중에 다른 스레드에서 오는 응답도 이것으로 보낸다.
 */
@Component
class TranslationSessionSender(
    private val messagingTemplate: SimpMessagingTemplate,
) {
    /** `@SendToUser(broadcast = false)`와 같이 sessionId로 지정한 연결에만 전달한다. */
    fun send(sessionId: String, response: TranslationResponse) {
        val accessor = SimpMessageHeaderAccessor.create(SimpMessageType.MESSAGE)
        accessor.sessionId = sessionId
        accessor.setLeaveMutable(true)
        messagingTemplate.convertAndSendToUser(
            sessionId,
            "/queue/translations",
            response,
            accessor.messageHeaders,
        )
    }
}
