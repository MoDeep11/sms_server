package modeep.backend.translation.transport

import modeep.backend.translation.transport.TranslationHandshakeInterceptor.Companion.ATTR_TRANSLATION_MODE
import org.slf4j.LoggerFactory
import org.springframework.beans.factory.ObjectProvider
import org.springframework.messaging.Message
import org.springframework.messaging.MessageChannel
import org.springframework.messaging.MessageDeliveryException
import org.springframework.messaging.simp.stomp.StompCommand
import org.springframework.messaging.simp.stomp.StompHeaderAccessor
import org.springframework.messaging.support.ChannelInterceptor
import org.springframework.messaging.support.MessageBuilder
import org.springframework.messaging.support.MessageHeaderAccessor

/**
 * 번역 STOMP session에 대해서만 destination을 제한한다.
 *
 * 주의:
 * clientInboundChannel은 애플리케이션의 모든 STOMP 연결이 공유하므로
 * Translation session인지 먼저 확인해야 한다.
 */
class TranslationDestinationInterceptor(
    private val outboundChannel: ObjectProvider<MessageChannel>,
) : ChannelInterceptor {

    private val log = LoggerFactory.getLogger(javaClass)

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

    private companion object {

        val ALLOWED_SEND_DESTINATIONS =
            setOf(
                "/app/translations",
                "/app/translations/ready",
            )

        const val USER_TRANSLATION_QUEUE =
            "/user/queue/translations"
    }
}
