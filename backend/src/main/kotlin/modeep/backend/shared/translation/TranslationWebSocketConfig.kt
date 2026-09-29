package modeep.backend.shared.translation

import modeep.backend.shared.translation.dto.TranslationMode
import modeep.backend.shared.translation.dto.response.MediaPolicy
import org.slf4j.LoggerFactory
import org.springframework.beans.factory.ObjectProvider
import org.springframework.beans.factory.annotation.Qualifier
import org.springframework.beans.factory.annotation.Value
import org.springframework.context.annotation.Configuration
import org.springframework.http.HttpStatus
import org.springframework.http.server.ServerHttpRequest
import org.springframework.http.server.ServerHttpResponse
import org.springframework.messaging.Message
import org.springframework.messaging.MessageChannel
import org.springframework.messaging.MessageDeliveryException
import org.springframework.messaging.simp.config.ChannelRegistration
import org.springframework.messaging.simp.config.MessageBrokerRegistry
import org.springframework.messaging.simp.stomp.StompCommand
import org.springframework.messaging.simp.stomp.StompHeaderAccessor
import org.springframework.messaging.support.ChannelInterceptor
import org.springframework.messaging.support.MessageBuilder
import org.springframework.messaging.support.MessageHeaderAccessor
import org.springframework.web.socket.WebSocketHandler
import org.springframework.web.socket.config.annotation.EnableWebSocketMessageBroker
import org.springframework.web.socket.config.annotation.StompEndpointRegistry
import org.springframework.web.socket.config.annotation.WebSocketMessageBrokerConfigurer
import org.springframework.web.socket.config.annotation.WebSocketTransportRegistration
import org.springframework.web.socket.server.HandshakeInterceptor
import org.springframework.web.util.UriComponentsBuilder

@Configuration
@EnableWebSocketMessageBroker
class TranslationWebSocketConfig(
    @Qualifier("clientOutboundChannel")
    private val outboundChannel: ObjectProvider<MessageChannel>,

    //허용할 주소
    @Value(
        "\${translation.websocket.allowed-origins:" +
                "http://localhost:5173,http://localhost:3000}",
    )
    private val allowedOrigins: String,
) : WebSocketMessageBrokerConfigurer, HandshakeInterceptor {

    private val log = LoggerFactory.getLogger(javaClass)

    /**
     * WebSocket handshake endpoint
     *
     * ws://localhost:8080/ws/v1/translations
     *      ?mode=SIGN_TO_SPEECH
     *      &clientType=WEB
     *      &clientVersion=1.0.0
     */

    // 엔드포인트 설정
    override fun registerStompEndpoints(registry: StompEndpointRegistry) {
        registry.setPreserveReceiveOrder(true)

        registry
            .addEndpoint(TRANSLATION_ENDPOINT)
            .addInterceptors(this)
            .setAllowedOrigins(*allowedOriginArray())
    }

    /**
     * /app prefix routes to @MessageMapping.
     * /queue prefix routes to the simple broker.
     * /user prefix routes to a session-specific user destination.
     */

    //메세지 브로커 설정
    override fun configureMessageBroker(registry: MessageBrokerRegistry) {
        registry.setApplicationDestinationPrefixes("/app") //서버 요청 들어올때 앞에붙는 prefix
        registry.setUserDestinationPrefix("/user") //subscribe에 전송할때 앞에붙는 prefix

        registry.enableSimpleBroker("/queue")

// PARTIAL -> FINAL 등의 응답 순서를 보장하기 위해 사용
        registry.setPreservePublishOrder(true)
    }

    /**
     * 하나의 STOMP 메시지가 가질 수 있는 최대 크기.
     */
    override fun configureWebSocketTransport(
        registration: WebSocketTransportRegistration,
    ) {
        registration
            .setMessageSizeLimit(MediaPolicy().maxMessageBytes)
            .setTimeToFirstMessage(30_000) // 연결 후 30초동안 아무것도 없으면 꺼짐
    }

    /**
     * 번역 STOMP session에 대해서만 destination을 제한한다.
     *
     * 주의:
     * clientInboundChannel은 애플리케이션의 모든 STOMP 연결이 공유하므로
     * Translation session인지 먼저 확인해야 한다.
     */
    override fun configureClientInboundChannel(
        registration: ChannelRegistration,
    ) {
        registration.interceptors(
            object : ChannelInterceptor {

                override fun preSend(
                    message: Message<*>,
                    channel: MessageChannel,
                ): Message<*>? {

                    val accessor =
                        MessageHeaderAccessor.getAccessor(
                            message,
                            StompHeaderAccessor::class.java,
                        ) ?: return message

                    /*
                     * Translation handshake를 통과한 세션에만
                     * translation destination 정책을 적용한다.
                    */
                    val isTranslationSession =
                        accessor.sessionAttributes
                            ?.containsKey(ATTR_TRANSLATION_MODE)
                            ?: false

                    if (!isTranslationSession) {
                        return message
                    }

                    when (accessor.command) {
                        StompCommand.SEND -> {
                            validateSendDestination(
                                message,
                                accessor.destination,
                            )
                        }

                        StompCommand.SUBSCRIBE -> {
                            validateSubscribeDestination(
                                message,
                                accessor.destination,
                            )
                        }

                        else -> Unit
                    }

                    return message
                }
            },
        )
    }

    private fun validateSendDestination(
        message: Message<*>,
        destination: String?,
    ) {
        if (destination !in ALLOWED_SEND_DESTINATIONS) {
            rejectDestination(
                message,
                StompCommand.SEND,
                destination,
            )
        }
    }

    private fun validateSubscribeDestination(
        message: Message<*>,
        destination: String?,
    ) {
        if (destination != USER_TRANSLATION_QUEUE) {
            rejectDestination(
                message,
                StompCommand.SUBSCRIBE,
                destination,
            )
        }
    }

    private fun rejectDestination(
        message: Message<*>,
        command: StompCommand,
        destination: String?,
    ): Nothing {

        log.debug(
            "Rejected translation STOMP destination: " +
                    "command={}, destination={}",
            command,
            destination,
        )

        val error = StompHeaderAccessor.create(StompCommand.ERROR)
        error.sessionId = MessageHeaderAccessor
            .getAccessor(message, StompHeaderAccessor::class.java)
            ?.sessionId
        error.message = "Unsupported translation STOMP destination"
        outboundChannel.getObject().send(
            MessageBuilder.createMessage(ByteArray(0), error.messageHeaders),
        )

        throw MessageDeliveryException(
            message,
            "Unsupported translation STOMP destination",
        )
    }

    /**
     * HTTP -> WebSocket handshake 단계.
     *
     * query parameter를 검증한 뒤
     * WebSocket session attribute에 저장한다.
     */
    override fun beforeHandshake(
        request: ServerHttpRequest,
        response: ServerHttpResponse,
        wsHandler: WebSocketHandler,
        attributes: MutableMap<String, Any>,
    ): Boolean {

        return try {
            val params =
                UriComponentsBuilder
                    .fromUri(request.uri)
                    .build()
                    .queryParams

            fun requiredSingle(name: String): String =
                params[name]
                    ?.singleOrNull()
                    ?.takeIf { it.isNotBlank() }
                    ?: throw IllegalArgumentException(
                        "Missing query parameter: $name",
                    )

            val mode =
                TranslationMode.valueOf(
                    requiredSingle("mode"),
                )

            val clientType =
                requiredSingle("clientType")

            val clientVersion =
                requiredSingle("clientVersion")

            require(clientType in ALLOWED_CLIENT_TYPES)

            require(clientVersion.length <= 64)

            require(
                clientVersion.matches(SEMVER_REGEX),
            )

            attributes[ATTR_TRANSLATION_MODE] = mode
            attributes[ATTR_CLIENT_TYPE] = clientType
            attributes[ATTR_CLIENT_VERSION] = clientVersion

            true
        } catch (exception: IllegalArgumentException) {

            log.debug(
                "Rejected translation WebSocket handshake: {}",
                exception.message,
            )

            response.setStatusCode(HttpStatus.BAD_REQUEST)

            false
        }
    }

    override fun afterHandshake(
        request: ServerHttpRequest,
        response: ServerHttpResponse,
        wsHandler: WebSocketHandler,
        exception: Exception?,
    ) {
        if (exception != null) {
            log.warn(
                "Translation WebSocket handshake failed: {}",
                exception.javaClass.simpleName,
            )
        }
    }

    private fun allowedOriginArray(): Array<String> =
        allowedOrigins
            .split(',')
            .map(String::trim)
            .filter(String::isNotEmpty)
            .toTypedArray()

    companion object {

        private const val TRANSLATION_ENDPOINT =
            "/ws/v1/translations"

        const val ATTR_TRANSLATION_MODE =
            "translation.mode"

        const val ATTR_CLIENT_TYPE =
            "translation.clientType"

        const val ATTR_CLIENT_VERSION =
            "translation.clientVersion"

        private val ALLOWED_CLIENT_TYPES =
            setOf(
                "WEB",
                "APP",
            )

        private val ALLOWED_SEND_DESTINATIONS =
            setOf(
                "/app/translations",
                "/app/translations/ready",
            )

        private const val USER_TRANSLATION_QUEUE =
            "/user/queue/translations"

        private val SEMVER_REGEX =
            Regex(
                "[0-9]+\\.[0-9]+\\.[0-9]+" +
                        "(?:-[A-Za-z0-9.-]+)?" +
                        "(?:\\+[A-Za-z0-9.-]+)?",
            )
    }
}

