package modeep.backend.translation

import io.micrometer.core.instrument.MeterRegistry
import io.micrometer.core.instrument.simple.SimpleMeterRegistry
import io.mockk.every
import io.mockk.mockk
import modeep.backend.shared.ChunkSaveResult
import modeep.backend.sign.SignFrameService
import modeep.backend.speech.SpeechAudioService
import modeep.backend.translation.protocol.TranslationCommandDecoder
import modeep.backend.translation.transport.TranslationSessionSender
import modeep.backend.translation.transport.TranslationStompController
import modeep.backend.translation.transport.TranslationWebSocketConfig
import org.apache.catalina.startup.Tomcat
import org.apache.tomcat.websocket.server.WsSci
import org.junit.jupiter.api.AfterEach
import org.junit.jupiter.api.BeforeEach
import org.junit.jupiter.api.Tag
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.TestInfo
import org.junit.jupiter.api.io.TempDir
import org.springframework.context.annotation.Bean
import org.springframework.context.annotation.Import
import org.springframework.web.context.support.AnnotationConfigWebApplicationContext
import org.springframework.web.servlet.DispatcherServlet
import org.springframework.web.servlet.config.annotation.EnableWebMvc
import tools.jackson.databind.JsonNode
import tools.jackson.databind.ObjectMapper
import tools.jackson.databind.json.JsonMapper
import tools.jackson.module.kotlin.KotlinModule
import java.io.ByteArrayOutputStream
import java.net.URI
import java.net.http.HttpClient
import java.net.http.WebSocket
import java.net.http.WebSocketHandshakeException
import java.nio.ByteBuffer
import java.nio.file.Path
import java.util.concurrent.CompletableFuture
import java.util.concurrent.CompletionException
import java.util.concurrent.CompletionStage
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** Runs real HTTP Upgrade and WebSocket frames against embedded Tomcat without external services. */
class TranslationWebSocketIntegrationTests {
    private companion object {
        const val MOCK_PROPERTY = "translation.mock.enabled"
    }

    @TempDir lateinit var directory: Path
    private lateinit var tomcat: Tomcat
    private lateinit var client: HttpClient
    private val sockets = mutableListOf<WebSocket>()
    private val mapper = JsonMapper.builder().build()
    private lateinit var endpoint: String

    // @Configuration을 붙이지 않는다: 애플리케이션 전체를 띄우는 테스트의 컴포넌트 스캔에 잡히지 않게 하려는 것.
    // application.register()로 직접 등록하므로 @Bean·@Import·@EnableWebMvc는 그대로 처리된다.
    @EnableWebMvc
    @Import(
        TranslationWebSocketConfig::class,
        TranslationStompController::class,
        TranslationSessionSender::class,
        TranslationService::class,
        TranslationCommandDecoder::class,
        MockTranslationResponder::class,
    )
    class TestConfig {
        @Bean fun objectMapper(): ObjectMapper = JsonMapper.builder().addModule(KotlinModule.Builder().build()).build()

        @Bean fun meterRegistry(): MeterRegistry = SimpleMeterRegistry()

        @Bean fun speechAudioService(): SpeechAudioService = mockk { every { save(any(), any()) } returns ChunkSaveResult(false, 1) }

        @Bean fun signFrameService(): SignFrameService = mockk { every { save(any()) } returns ChunkSaveResult(false, 1) }
    }

    // MockTranslationResponder는 translation.mock.enabled일 때만 등록된다. "mock" 태그 테스트에서만 켠다.
    @BeforeEach
    fun start(info: TestInfo) {
        if ("mock" in info.tags) System.setProperty(MOCK_PROPERTY, "true")
        tomcat = Tomcat()
        tomcat.setBaseDir(directory.toString())
        tomcat.setPort(0)
        tomcat.connector
        val context = tomcat.addContext("", directory.toString())
        context.addServletContainerInitializer(WsSci(), emptySet())
        val application = AnnotationConfigWebApplicationContext()
        application.register(TestConfig::class.java)
        Tomcat.addServlet(context, "dispatcher", DispatcherServlet(application)).loadOnStartup = 1
        context.addServletMappingDecoded("/", "dispatcher")
        tomcat.start()
        endpoint = "ws://localhost:${tomcat.connector.localPort}/ws/v1/translations"
        client = HttpClient.newHttpClient()
    }

    @AfterEach
    fun stop() {
        System.clearProperty(MOCK_PROPERTY)
        sockets.forEach { it.abort() }
        client.close()
        tomcat.stop()
        tomcat.destroy()
    }

    private class Listener : WebSocket.Listener {
        val messages = LinkedBlockingQueue<String>()
        val closes = LinkedBlockingQueue<Int>()
        private val fragments = StringBuilder()
        private val binaryFragments = ByteArrayOutputStream()
        override fun onOpen(webSocket: WebSocket) {
            webSocket.request(1)
        }
        override fun onText(webSocket: WebSocket, data: CharSequence, last: Boolean): CompletionStage<*> {
            fragments.append(data)
            var end = fragments.indexOf("\u0000")
            while (end >= 0) {
                messages.add(fragments.substring(0, end).trimStart('\n', '\r'))
                fragments.delete(0, end + 1)
                end = fragments.indexOf("\u0000")
            }
            webSocket.request(1)
            return CompletableFuture.completedFuture(null)
        }
        override fun onBinary(webSocket: WebSocket, data: ByteBuffer, last: Boolean): CompletionStage<*> {
            val bytes = ByteArray(data.remaining())
            data.get(bytes)
            binaryFragments.write(bytes)
            if (last) {
                val result = onText(webSocket, binaryFragments.toString(Charsets.UTF_8), true)
                binaryFragments.reset()
                return result
            }
            webSocket.request(1)
            return CompletableFuture.completedFuture(null)
        }
        override fun onClose(webSocket: WebSocket, statusCode: Int, reason: String): CompletionStage<*> {
            closes.add(statusCode)
            return CompletableFuture.completedFuture(null)
        }
    }

    private fun connect(listener: Listener, query: String = "mode=SPEECH_TO_TEXT"): WebSocket = client.newWebSocketBuilder().subprotocols("v12.stomp").buildAsync(URI.create("$endpoint?$query"), listener)
        .get(5, TimeUnit.SECONDS).also { socket ->
            sockets.add(socket)
            socket.sendText("CONNECT\naccept-version:1.2\nhost:localhost\nheart-beat:0,0\n\n\u0000", true).join()
            assertTrue(nextFrame(listener).startsWith("CONNECTED\n"))
            socket.sendText("SUBSCRIBE\nid:responses\ndestination:/user/queue/translations\nack:auto\n\n\u0000", true).join()
            send(socket, "{}", "/app/translations/ready")
        }

    private fun nextFrame(listener: Listener): String = assertNotNull(listener.messages.poll(5, TimeUnit.SECONDS))

    private fun next(listener: Listener): JsonNode {
        val frame = nextFrame(listener)
        assertTrue(frame.startsWith("MESSAGE\n"), frame)
        assertTrue(frame.contains("subscription:responses\n"), frame)
        return mapper.readTree(frame.substringAfter("\n\n"))
    }

    private fun frame(json: String, destination: String = "/app/translations"): String = "SEND\ndestination:$destination\ncontent-type:application/json\ncontent-length:${json.toByteArray().size}\n\n$json\u0000"

    private fun send(socket: WebSocket, json: String, destination: String = "/app/translations") {
        socket.sendText(frame(json, destination), true).join()
    }

    @Test
    fun `handshake ready fragmented input error and reconnect work over actual socket`() {
        val listener = Listener()
        val socket = connect(listener)
        val ready = next(listener)
        assertEquals("READY", ready.path("type").asString())
        assertEquals(8_388_608, ready.path("data").path("mediaPolicy").path("maxMessageBytes").intValue())
        val firstConnection = ready.path("data").path("connectionId").asString()
        val json = frame(audioJson().replace("PCM_S16LE", "MP3"))
        socket.sendText(json.take(40), false).join()
        socket.sendText(json.drop(40), true).join()
        val failure = next(listener)
        assertEquals("UNSUPPORTED_MEDIA_FORMAT", failure.path("error").path("code").asString())
        assertEquals(REQUEST_ID, failure.path("requestId").asString())
        send(socket, "")
        assertEquals("INVALID_MESSAGE", next(listener).path("error").path("code").asString())
        send(socket, "{bad")
        assertEquals("INVALID_MESSAGE", next(listener).path("error").path("code").asString())
        socket.sendText("DISCONNECT\nreceipt:bye\n\n\u0000", true).join()
        assertTrue(nextFrame(listener).startsWith("RECEIPT\nreceipt-id:bye"))
        socket.sendClose(1000, "done").join()
        assertEquals(1000, listener.closes.poll(5, TimeUnit.SECONDS))
        val second = Listener()
        connect(second)
        kotlin.test.assertNotEquals(firstConnection, next(second).path("data").path("connectionId").asString())
    }

    @Test
    fun `invalid or duplicate handshake parameters return HTTP 400`() {
        listOf(
            "mode=UNKNOWN",
            "locale=ko",
            "mode=SPEECH_TO_TEXT&mode=SIGN_TO_SPEECH",
        ).forEach { query ->
            val error = assertFailsWith<CompletionException> {
                client.newWebSocketBuilder().buildAsync(URI.create("$endpoint?$query"), Listener()).join()
            }
            assertEquals(400, (error.cause as WebSocketHandshakeException).response.statusCode())
        }
    }

    @Test
    fun `untrusted browser origin is rejected`() {
        val error = assertFailsWith<CompletionException> {
            client.newWebSocketBuilder().header("Origin", "https://untrusted.example")
                .buildAsync(URI.create("$endpoint?mode=SPEECH_TO_TEXT"), Listener()).join()
        }
        assertEquals(403, (error.cause as WebSocketHandshakeException).response.statusCode())
    }

    @Test
    fun `responses stay on the requesting session and stored input is acknowledged`() {
        val first = Listener()
        val firstSocket = connect(first)
        next(first)
        val second = Listener()
        val secondSocket = connect(second, "mode=SIGN_TO_SPEECH")
        next(second)
        send(firstSocket, audioJson())
        send(secondSocket, audioJson())
        assertEquals("MODE_INPUT_MISMATCH", next(second).path("error").path("code").asString())
        val ack = next(first)
        assertEquals("ACK", ack.path("type").asString())
        assertEquals(1, ack.path("data").path("acknowledgedSequence").intValue())
        send(firstSocket, "{bad")
        assertEquals("INVALID_MESSAGE", next(first).path("error").path("code").asString())
        assertNull(first.messages.poll(200, TimeUnit.MILLISECONDS))
        assertNull(second.messages.poll(200, TimeUnit.MILLISECONDS))
    }

    @Test
    fun `direct broker access and other destinations are rejected and closed`() {
        listOf(
            "SEND\ndestination:/queue/translations\n\n{}\u0000",
            "SUBSCRIBE\nid:other\ndestination:/queue/translations-userother\n\n\u0000",
            "SUBSCRIBE\nid:other\ndestination:/user/other/queue/translations\n\n\u0000",
        ).forEach { frame ->
            val listener = Listener()
            val socket = connect(listener)
            next(listener)
            socket.sendText(frame, true).join()
            assertTrue(nextFrame(listener).startsWith("ERROR\n"))
            assertNotNull(listener.closes.poll(5, TimeUnit.SECONDS))
        }
    }

    @Test
    fun `large media STOMP frame is assembled across WebSocket messages`() {
        val listener = Listener()
        val socket = connect(listener)
        next(listener)
        val json = audioJson().replace("AAA=", java.util.Base64.getEncoder().encodeToString(ByteArray(64 * 1024)))
        frame(json).chunked(16 * 1024).forEach { socket.sendText(it, true).join() }
        assertEquals("ACK", next(listener).path("type").asString())
        send(socket, "{bad")
        assertEquals("INVALID_MESSAGE", next(listener).path("error").path("code").asString())
        assertNull(listener.messages.poll(200, TimeUnit.MILLISECONDS))
    }

    @Test
    @Tag("mock")
    fun `mock mode sends ACK PARTIAL then ACK FINAL in order over actual socket`() {
        val listener = Listener()
        val socket = connect(listener)
        next(listener)

        send(socket, audioJson(2))
        assertEquals(listOf("ACK", "PARTIAL"), listOf(next(listener), next(listener)).map { it.path("type").asString() })

        send(socket, commitJson(2))
        val ack = next(listener)
        val final = next(listener)
        assertEquals("ACK", ack.path("type").asString())
        assertEquals("PROCESSING", ack.path("data").path("status").asString())
        assertEquals("FINAL", final.path("type").asString())
        assertEquals(REQUEST_ID, final.path("requestId").asString())
        assertEquals("안녕하세요 오늘 날씨가 정말 좋네요.", final.path("data").path("result").path("text").asString())
        assertNull(listener.messages.poll(200, TimeUnit.MILLISECONDS))
    }

    @Test
    fun `oversized STOMP frame is rejected and closed`() {
        val listener = Listener()
        val socket = connect(listener)
        next(listener)
        // The declared body size alone must exceed the STOMP decoder limit.
        socket.sendText("SEND\ndestination:/app/translations\ncontent-length:8388609\n\n", true).join()
        socket.sendText("x", true).join()
        assertTrue(nextFrame(listener).startsWith("ERROR\n"))
        assertNotNull(listener.closes.poll(5, TimeUnit.SECONDS))
    }
}
