package modeep.backend.translation.transport

import modeep.backend.translation.protocol.response.MediaPolicy
import org.springframework.beans.factory.ObjectProvider
import org.springframework.beans.factory.annotation.Qualifier
import org.springframework.beans.factory.annotation.Value
import org.springframework.context.annotation.Configuration
import org.springframework.messaging.MessageChannel
import org.springframework.messaging.simp.config.ChannelRegistration
import org.springframework.messaging.simp.config.MessageBrokerRegistry
import org.springframework.web.socket.config.annotation.EnableWebSocketMessageBroker
import org.springframework.web.socket.config.annotation.StompEndpointRegistry
import org.springframework.web.socket.config.annotation.WebSocketMessageBrokerConfigurer
import org.springframework.web.socket.config.annotation.WebSocketTransportRegistration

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
) : WebSocketMessageBrokerConfigurer {

    /**
     * WebSocket handshake endpoint
     *
     * ws://localhost:8080/ws/v1/translations
     *      ?mode=SIGN_TO_SPEECH
     */

    // 엔드포인트 설정
    override fun registerStompEndpoints(registry: StompEndpointRegistry) {
        registry.setPreserveReceiveOrder(true)

        registry
            .addEndpoint(TRANSLATION_ENDPOINT)
            .addInterceptors(TranslationHandshakeInterceptor())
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
            .setMessageSizeLimit(MediaPolicy.MAX_MESSAGE_BYTES)
            .setTimeToFirstMessage(30_000) // 연결 후 30초동안 아무것도 없으면 꺼짐
    }

    /** 번역 STOMP session의 destination 제한은 [TranslationDestinationInterceptor]가 맡는다. */
    override fun configureClientInboundChannel(
        registration: ChannelRegistration,
    ) {
        registration.interceptors(TranslationDestinationInterceptor(outboundChannel))
    }

    private fun allowedOriginArray(): Array<String> =
        allowedOrigins
            .split(',')
            .map(String::trim)
            .filter(String::isNotEmpty)
            .toTypedArray()

    private companion object {

        const val TRANSLATION_ENDPOINT =
            "/ws/v1/translations"
    }
}
