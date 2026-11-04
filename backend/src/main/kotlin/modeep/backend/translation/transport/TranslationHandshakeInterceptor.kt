package modeep.backend.translation.transport

import modeep.backend.shared.TranslationMode
import org.slf4j.LoggerFactory
import org.springframework.http.HttpStatus
import org.springframework.http.server.ServerHttpRequest
import org.springframework.http.server.ServerHttpResponse
import org.springframework.web.socket.WebSocketHandler
import org.springframework.web.socket.server.HandshakeInterceptor
import org.springframework.web.util.UriComponentsBuilder

/**
 * HTTP -> WebSocket handshake 단계.
 *
 * query parameter를 검증한 뒤
 * WebSocket session attribute에 저장한다.
 */
class TranslationHandshakeInterceptor : HandshakeInterceptor {

    private val log = LoggerFactory.getLogger(javaClass)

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

            attributes[ATTR_TRANSLATION_MODE] = mode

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

    companion object {
        /** handshake에서 검증한 [TranslationMode]를 담는 session attribute 이름. */
        const val ATTR_TRANSLATION_MODE =
            "translation.mode"
    }
}
