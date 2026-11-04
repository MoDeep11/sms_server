package modeep.backend.translation.transport

import modeep.backend.shared.TranslationMode
import modeep.backend.translation.TranslationService
import modeep.backend.translation.metrics.Stage
import modeep.backend.translation.metrics.timed
import modeep.backend.translation.protocol.TranslationProtocolException
import modeep.backend.translation.protocol.response.ReadyData
import modeep.backend.translation.protocol.response.TranslationError
import modeep.backend.translation.protocol.response.TranslationResponse
import io.micrometer.core.instrument.MeterRegistry
import org.slf4j.LoggerFactory
import org.springframework.messaging.Message
import org.springframework.messaging.handler.annotation.MessageExceptionHandler
import org.springframework.messaging.handler.annotation.MessageMapping
import org.springframework.messaging.simp.SimpMessageHeaderAccessor
import org.springframework.messaging.simp.SimpMessageType
import org.springframework.messaging.simp.SimpMessagingTemplate
import org.springframework.messaging.simp.annotation.SendToUser
import org.springframework.stereotype.Controller

@Controller
class TranslationStompController(
    private val service: TranslationService,
    private val messagingTemplate: SimpMessagingTemplate,
    private val meters: MeterRegistry,
) {
    private val log = LoggerFactory.getLogger(javaClass)

    /**
     * Client SEND: /app/translations/ready
     * Client SUBSCRIBE: /user/queue/translations
     */
    @MessageMapping("/translations/ready")
    @SendToUser("/queue/translations", broadcast = false)
    fun ready(headers: SimpMessageHeaderAccessor): TranslationResponse {
        return TranslationResponse(
            type = "READY",
            data = ReadyData(
                connectionId = sessionId(headers),
                mode = translationMode(headers),
            ),
        )
    }

    /**
     * Client SEND: /app/translations
     *
     * VIDEO_CHUNK, AUDIO_CHUNK, COMMIT을 동일 destination으로 보내고
     * payload의 type 값으로 구분한다.
     *
     * 요청 하나에 ACK와 PARTIAL/FINAL처럼 응답이 여러 개일 수 있어
     * 반환값 대신 요청한 연결에 순서대로 하나씩 보낸다.
     */
    @MessageMapping("/translations")
    fun receive(
        message: Message<ByteArray>,
        headers: SimpMessageHeaderAccessor,
    ) {
        meters.timed(Stage.HANDLE_TOTAL) {
            val sessionId = sessionId(headers)
            service.receive(
                json = message.payload.toString(Charsets.UTF_8),
                mode = translationMode(headers),
            ).forEach { response -> meters.timed(Stage.ACK_SEND) { sendToSession(sessionId, response) } }
        }
    }

    /** `@SendToUser(broadcast = false)`와 같이 sessionId로 지정한 연결에만 전달한다. */
    private fun sendToSession(sessionId: String, response: TranslationResponse) {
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

    /**
     * 잘못된 클라이언트 메시지는 STOMP 연결 자체를 끊지 않고
     * 사용자 전용 queue에 애플리케이션 오류 메시지로 돌려준다.
     */
    @MessageExceptionHandler(TranslationProtocolException::class)
    @SendToUser("/queue/translations", broadcast = false)
    fun handleProtocolException(exception: TranslationProtocolException): TranslationResponse {
        log.debug(
            "Translation request rejected: code={}, requestId={}",
            exception.code,
            exception.requestId,
        )

        return TranslationResponse(
            type = "ERROR",
            requestId = exception.requestId,
            success = false,
            error = TranslationError(
                code = exception.code,
                message = exception.message,
                retryable = exception.retryable,
            ),
        )
    }

    @MessageExceptionHandler(Exception::class)
    @SendToUser("/queue/translations", broadcast = false)
    fun handleException(exception: Exception): TranslationResponse {
        log.warn(
            "Translation STOMP request failed: exceptionType={}",
            exception.javaClass.simpleName,
            exception,
        )

        return TranslationResponse(
            type = "ERROR",
            success = false,
            error = TranslationError(
                code = "INTERNAL_ERROR",
                message = "변환 요청 처리 중 오류가 발생했습니다.",
                retryable = true,
            ),
        )
    }

    private fun sessionId(headers: SimpMessageHeaderAccessor): String =
        headers.sessionId
            ?: throw IllegalStateException("STOMP sessionId가 없습니다.")

    private fun translationMode(headers: SimpMessageHeaderAccessor): TranslationMode =
        headers.sessionAttributes?.get(TranslationHandshakeInterceptor.ATTR_TRANSLATION_MODE) as? TranslationMode
            ?: throw IllegalStateException("translation.mode 세션 정보가 없습니다.")

}
