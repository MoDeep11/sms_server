package modeep.backend.support

import modeep.backend.BackendApplication
import org.junit.jupiter.api.AfterAll
import org.junit.jupiter.api.BeforeAll
import org.junit.jupiter.api.TestInstance
import org.junit.jupiter.api.extension.ExtendWith
import org.springframework.boot.builder.SpringApplicationBuilder
import org.springframework.context.ConfigurableApplicationContext
import tools.jackson.databind.JsonNode
import tools.jackson.databind.json.JsonMapper
import java.net.URI
import java.net.http.HttpClient
import java.net.http.WebSocket
import java.nio.file.Files
import java.nio.file.Path
import java.util.Base64
import java.util.UUID
import java.util.concurrent.CompletionStage
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.random.Random

/**
 * 실제 애플리케이션 + 실제 WebSocket + PostgreSQL로 재는 테스트의 공통 부분.
 * 결과는 build/reports/<reportName>.md 에 표로 남긴다.
 *
 * PostgreSQL은 기본으로 Docker(Testcontainers)로 띄운다. TEST_SERVICES=local 이면 로컬 바이너리를 쓴다 ([TestPostgres]).
 */
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
@ExtendWith(RequiresTestServices::class)
abstract class RealServerTest(private val reportName: String, title: String) {
    protected val postgres = TestPostgres.create()
    protected val http: HttpClient = HttpClient.newHttpClient()
    protected val report = StringBuilder("# $title\n\n")
    protected val random = Random(20260927)

    /** 청크 1개 = 음성 1초 (PCM 16kHz mono = 32,000 bytes). 압축 안 되는 난수라 용량은 최악 조건. */
    protected val oneSecondAudio: String = Base64.getEncoder().encodeToString(random.nextBytes(32_000))
    protected val chunksPerRequest = 30

    @BeforeAll
    fun startDatabase() = postgres.start()

    @AfterAll
    fun finish() {
        Files.createDirectories(Path.of("build/reports"))
        Files.writeString(Path.of("build/reports/$reportName.md"), report)
        println(report)
        http.close()
        postgres.close()
    }

    /** 테스트 서버 공통 설정. 저장 경로를 재는 테스트라 mock 응답과 AI 연동을 끈다. */
    protected fun serverArgs(redisPort: Int = 6379) = listOf(
        "--spring.datasource.url=${postgres.jdbcUrl}",
        "--spring.datasource.username=${postgres.username}",
        "--spring.datasource.password=${postgres.password}",
        "--spring.jpa.hibernate.ddl-auto=update",
        "--spring.jpa.show-sql=false",
        "--spring.data.redis.host=127.0.0.1",
        "--spring.data.redis.port=$redisPort",
        "--spring.data.redis.password=",
        "--spring.grpc.server.port=0",
        "--translation.mock.enabled=false",
        // 저장 경로만 재므로 AI 서버로 넘기지 않는다.
        "--translation.ai.enabled=false",
    )

    protected fun startServer(): ConfigurableApplicationContext = SpringApplicationBuilder(BackendApplication::class.java).run(*(listOf("--server.port=0") + serverArgs()).toTypedArray())

    /** 별도 JVM으로 띄운 서버. kill()로 SIGKILL 할 수 있다. 로그는 build/test-app-logs/ 에 남는다. */
    protected fun startServerProcess(name: String, extraArgs: List<String> = emptyList(), redisPort: Int = 6379): AppProcess {
        Files.createDirectories(Path.of("build/test-app-logs"))
        return AppProcess(serverArgs(redisPort) + "--logging.level.root=WARN" + extraArgs, Path.of("build/test-app-logs/$name.log")).start()
    }

    protected val ConfigurableApplicationContext.port: Int
        get() = requireNotNull(environment.getProperty("local.server.port")).toInt()

    protected fun chunk(requestId: UUID, sequence: Int) = """{"type":"AUDIO_CHUNK","requestId":"$requestId","sequence":$sequence,"timestamp":"2026-09-06T12:05:01Z",""" +
        """"input":{"capturedAt":"2026-09-06T12:05:00Z","encoding":"PCM_S16LE","sampleRateHz":16000,"channels":1,""" +
        """"durationMs":1000,"contentBase64":"$oneSecondAudio"}}"""

    protected fun commit(requestId: UUID) = """{"type":"COMMIT","requestId":"$requestId","timestamp":"2026-09-06T12:06:00Z",""" +
        """"input":{"lastSequence":$chunksPerRequest,"reason":"USER_FINISHED"}}"""

    /** 서버가 실제로 저장한 순서대로 (id = INSERT 순서). */
    protected fun storedInOrder(requestId: UUID): List<Int> = query(
        "select c.sequence from speech_audio_chunk c join speech_translation t on t.id = c.speech_translation_id " +
            "where t.request_id = '$requestId' order by c.id",
    )

    protected fun storedSequences(requestId: UUID): Set<Int> = storedInOrder(requestId).toSet()

    protected fun tableBytes(table: String = "speech_audio_chunk"): Long = query("select coalesce(pg_total_relation_size(to_regclass('$table')), 0)::int").single().toLong()

    protected fun query(sql: String): List<Int> = postgres.connect().use { connection ->
        connection.createStatement().executeQuery(sql).use { rs -> buildList { while (rs.next()) add(rs.getInt(1)) } }
    }

    protected fun p(values: List<Double>, percentile: Int) = values.sorted()[(values.size * percentile / 100).coerceAtMost(values.size - 1)]

    protected fun percent(part: Int, whole: Int) = if (whole == 0) "-" else "%.1f%%".format(part * 100.0 / whole)

    /** STOMP 클라이언트 (JDK WebSocket). 기본은 SPEECH_TO_TEXT 모드. */
    protected inner class Client(port: Int, mode: String = "SPEECH_TO_TEXT") {
        private val replies = LinkedBlockingQueue<JsonNode>()
        private val socket: WebSocket

        /** ACK가 도착한 시각(ms). */
        val ackArrivals = CopyOnWriteArrayList<Long>()

        /** RECEIVING ACK의 sequence → 처음 도착한 시각(ms). */
        val ackArrivalBySequence = ConcurrentHashMap<Int, Long>()

        /** 지금까지 소켓에 쓴 바이트 수 (STOMP 프레임 기준). */
        @Volatile var bytesSent = 0L

        /** 연결이 끊긴 것을 클라이언트가 알아챈 시각과 방식. 모르면 null. */
        @Volatile var closedAt: Long? = null

        @Volatile var closedBy: String? = null

        init {
            socket = http.newWebSocketBuilder().subprotocols("v12.stomp")
                .buildAsync(URI.create("ws://localhost:$port/ws/v1/translations?mode=$mode"), Listener())
                .get(5, TimeUnit.SECONDS)
            socket.sendText("CONNECT\naccept-version:1.2\nhost:localhost\n\n\u0000", true).get(5, TimeUnit.SECONDS)
            socket.sendText("SUBSCRIBE\nid:0\ndestination:/user/queue/translations\n\n\u0000", true).get(5, TimeUnit.SECONDS)
            send("{}", "/app/translations/ready")
            check(awaitReply { it.path("type").asString() == "READY" } != null) { "READY 미수신" }
        }

        /** timeoutSeconds 안에 소켓에 다 써지지 않으면 예외. 네트워크가 멈추면 여기서 기다린다. */
        fun send(json: String, destination: String = "/app/translations", timeoutSeconds: Long = 5) {
            val frame = "SEND\ndestination:$destination\ncontent-type:application/json\ncontent-length:${json.length}\n\n$json\u0000"
            frame.chunked(16 * 1024).forEach { socket.sendText(it, true).get(timeoutSeconds, TimeUnit.SECONDS) } // 큰 프레임은 16KB씩
            bytesSent += frame.length
        }

        fun trySend(json: String, timeoutSeconds: Long = 5) = runCatching { send(json, timeoutSeconds = timeoutSeconds) }.isSuccess

        fun awaitReply(timeoutMs: Long = 10_000, match: (JsonNode) -> Boolean): JsonNode? {
            val deadline = System.currentTimeMillis() + timeoutMs
            while (true) {
                val reply = replies.poll(deadline - System.currentTimeMillis(), TimeUnit.MILLISECONDS) ?: return null
                if (match(reply)) return reply
            }
        }

        /** 지금까지 받은 응답을 모두 꺼낸다. */
        fun drainReplies(): List<JsonNode> = buildList { while (true) add(replies.poll() ?: break) }

        /** 지금까지 받은 ACK의 sequence (클라이언트는 이 청크들을 버려도 된다고 믿는다). */
        fun ackedSoFar(): Set<Int> = drainReplies().filter { it.path("type").asString() == "ACK" }
            .map { it.path("data").path("acknowledgedSequence").intValue() }.toSet()

        fun roundTripMs(json: String): Double {
            val started = System.nanoTime()
            send(json)
            checkNotNull(awaitReply { true }) { "응답 없음" }
            return (System.nanoTime() - started) / 1_000_000.0
        }

        fun cut() = socket.abort()

        private inner class Listener : WebSocket.Listener {
            private val buffer = StringBuilder()

            override fun onText(webSocket: WebSocket, data: CharSequence, last: Boolean): CompletionStage<*>? {
                buffer.append(data)
                var end = buffer.indexOf("\u0000")
                while (end >= 0) {
                    val frame = buffer.substring(0, end).trimStart()
                    buffer.delete(0, end + 1)
                    if (frame.startsWith("MESSAGE")) {
                        val body = mapper.readTree(frame.substringAfter("\n\n"))
                        if (body.path("type").asString() == "ACK") {
                            val now = System.currentTimeMillis()
                            ackArrivals += now
                            if (body.path("data").path("status").asString() == "RECEIVING") {
                                ackArrivalBySequence.putIfAbsent(body.path("data").path("acknowledgedSequence").intValue(), now)
                            }
                        }
                        replies.add(body)
                    }
                    end = buffer.indexOf("\u0000")
                }
                webSocket.request(1)
                return null
            }

            override fun onClose(webSocket: WebSocket, statusCode: Int, reason: String): CompletionStage<*>? {
                closedAt = System.currentTimeMillis()
                closedBy = "close $statusCode"
                return null
            }

            override fun onError(webSocket: WebSocket, error: Throwable) {
                closedAt = System.currentTimeMillis()
                closedBy = error.javaClass.simpleName
            }
        }
    }

    private companion object {
        val mapper = JsonMapper.builder().build()
    }
}
