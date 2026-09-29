package modeep.backend.audio

import org.junit.jupiter.api.MethodOrderer
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.TestInstance
import org.junit.jupiter.api.TestMethodOrder
import org.testcontainers.junit.jupiter.Testcontainers
import java.net.ServerSocket
import java.net.Socket
import java.util.UUID
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicInteger
import kotlin.concurrent.thread
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * 질문: 와이파이를 껐다 켜면 어디가 깨지나? 연결만 끊기나, 프레임이 빠지나, 순서가 바뀌나?
 *
 * 클라이언트와 서버 사이에 TCP 프록시(FlakyNetwork)를 두고 두 상황을 만든다.
 *  - pause: 신호만 끊김. 패킷이 안 가지만 양쪽 소켓은 살아 있다 (잠깐 끊겼다 같은 와이파이로 돌아온 경우)
 *  - cut:   연결이 죽음. 양쪽에 RST (다른 IP로 다시 붙었거나 공유기가 연결을 잊은 경우)
 * 서버에 도착한 순서는 DB의 INSERT 순서(id)로 확인한다.
 *
 * Docker가 없으면 skip. 결과: build/reports/network-interruption.md
 */
@Testcontainers(disabledWithoutDocker = true)
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
@TestMethodOrder(MethodOrderer.MethodName::class)
class NetworkInterruptionTests : RealServerTest("network-interruption", "와이파이 끊김 시 무엇이 깨지는가") {
    private var totalReorders = 0
    private var totalHoles = 0
    private var totalServerDuplicates = 0

    @Test
    fun `1 신호만 잠깐 끊기면 연결은 유지되고 청크는 빠짐 중복 순서바뀜 없이 늦게 도착한다`() {
        report.appendLine("## 1. 신호만 끊김 → 복구 (청크 10번을 보낸 직후 끊김, 요청당 ${chunksPerRequest}청크, 100ms 간격)\n")
        report.appendLine("| 끊긴 시간 | 연결 | 서버 저장 | 빠진 번호 | 서버가 두 번 받음 | 순서 바뀜 | ACK가 멈춘 최대 시간 |")
        report.appendLine("| ---: | --- | ---: | --- | ---: | ---: | ---: |")

        val server = startServer()
        try {
            for (seconds in listOf(1, 5, 15)) {
                FlakyNetwork(server.port).use { network ->
                    val requestId = UUID.randomUUID()
                    val client = Client(network.port)
                    val sender = thread {
                        for (sequence in 1..chunksPerRequest) {
                            // 네트워크가 멈춰 있는 동안에는 소켓 쓰기가 기다린다 (최대 60초).
                            if (!client.trySend(chunk(requestId, sequence), timeoutSeconds = 60)) break
                            if (sequence == 10) network.pauseFor(seconds * 1000L)
                            Thread.sleep(100)
                        }
                    }
                    sender.join()
                    val acks = List(chunksPerRequest) { client.awaitReply(30_000) { it.path("type").asString() == "ACK" } }.filterNotNull()
                    val order = storedInOrder(requestId)
                    val missing = (1..chunksPerRequest).filterNot { it in order }
                    val serverDuplicates = acks.count { it.path("data").path("duplicate").booleanValue() }
                    val reorders = order.zipWithNext().count { (previous, next) -> next < previous }
                    val maxAckGapMs = client.ackArrivals.sorted().zipWithNext().maxOfOrNull { (a, b) -> b - a } ?: 0

                    totalReorders += reorders
                    totalHoles += missing.size
                    totalServerDuplicates += serverDuplicates
                    report.appendLine(
                        "| ${seconds}초 | ${client.closedBy?.let { "끊김($it)" } ?: "유지"} | ${order.size}/$chunksPerRequest | " +
                            "${missing.ifEmpty { "없음" }} | $serverDuplicates | $reorders | ${"%,d".format(maxAckGapMs)}ms |",
                    )
                    assertNull(client.closedBy, "${seconds}초 끊김에 연결이 끊어짐")
                    assertEquals((1..chunksPerRequest).toList(), order, "${seconds}초 끊김 후 빠짐/중복/순서 바뀜 발생")
                    client.cut()
                }
            }
        } finally {
            server.close()
        }
        report.appendLine()
        report.appendLine("- 끊긴 동안 클라이언트도 서버도 끊김을 알아채지 못했다 (STOMP heart-beat 0,0). 데이터는 멈춰 있다가 복구 후 몰아서 도착한다.\n")
    }

    @Test
    fun `2 연결이 죽으면 끊긴 시점 뒤쪽만 빠지고 재연결 후 ACK 못 받은 청크를 보내면 복구된다`() {
        report.appendLine("## 2. 신호 끊김 3초 → 연결이 죽음(RST) → 재연결 (5회)\n")
        report.appendLine(
            "| 회차 | 클라이언트가 보냄 | 서버 저장 | 빠진 번호 | 그중 중간 구멍 | ACK 받음 | 재전송 중 이미 저장돼 있던 것 | 끊김 감지 | 재연결 후 순서 바뀜 | 복구 |",
        )
        report.appendLine("| ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: | --- |")

        val server = startServer()
        try {
            repeat(5) { round ->
                FlakyNetwork(server.port).use { network ->
                    val requestId = UUID.randomUUID()
                    val client = Client(network.port)
                    val pauseAfter = random.nextInt(5, 25)
                    val sent = AtomicInteger()
                    val sender = thread {
                        for (sequence in 1..chunksPerRequest) {
                            if (!client.trySend(chunk(requestId, sequence), timeoutSeconds = 30)) break
                            sent.set(sequence) // 소켓에 써졌다 = 클라이언트는 보냈다고 믿는다
                            if (sequence == pauseAfter) network.pauseFor(Long.MAX_VALUE)
                            Thread.sleep(100)
                        }
                    }
                    while (!network.paused) Thread.sleep(10)
                    Thread.sleep(3_000)
                    val cutTime = System.currentTimeMillis()
                    network.cut()
                    sender.join(35_000)
                    Thread.sleep(500)

                    val detected = client.closedAt?.let { "${it - cutTime}ms 후 (${client.closedBy})" } ?: "못 함"
                    val acked = client.ackedSoFar()
                    val storedBeforeReconnect = storedInOrder(requestId)
                    val missing = (1..sent.get()).filterNot { it in storedBeforeReconnect }
                    val holes = missing.count { it < (storedBeforeReconnect.maxOrNull() ?: 0) }

                    // 와이파이 복구: 새 연결로 ACK 못 받은 청크만 순서대로 다시 보낸 뒤 COMMIT
                    val resumed = Client(server.port)
                    (1..chunksPerRequest).filterNot { it in acked }.forEach { resumed.send(chunk(requestId, it)) }
                    resumed.send(commit(requestId))
                    val replies = mutableListOf<tools.jackson.databind.JsonNode>()
                    val done = resumed.awaitReply(15_000) {
                        replies.add(it)
                        it.path("type").asString() == "ERROR" || it.path("data").path("status").asString() == "PROCESSING"
                    }
                    val alreadyStored = replies.count { it.path("type").asString() == "ACK" && it.path("data").path("duplicate").booleanValue() }
                    val finalOrder = storedInOrder(requestId)
                    val reorders = finalOrder.zipWithNext().count { (previous, next) -> next < previous }
                    val recovered = done?.path("data")?.path("status")?.asString() == "PROCESSING"
                    resumed.cut()

                    totalReorders += reorders
                    totalHoles += holes
                    report.appendLine(
                        "| ${round + 1} | ${sent.get()} | ${storedBeforeReconnect.size} | ${missing.ifEmpty { "없음" }} | $holes | ${acked.size} | " +
                            "$alreadyStored | $detected | $reorders | ${if (recovered) "완료" else "실패"} |",
                    )
                    assertTrue(storedBeforeReconnect.containsAll(acked), "ACK한 청크가 저장돼 있지 않음")
                    assertEquals(0, holes, "끊긴 지점 앞쪽에 구멍이 생김")
                    assertTrue(recovered, "재연결 후 요청을 완료하지 못함")
                }
            }
        } finally {
            server.close()
        }

        report.appendLine()
        report.appendLine("## 결론\n")
        report.appendLine("| 궁금한 것 | 결과 |")
        report.appendLine("| --- | --- |")
        report.appendLine("| 연결만 끊기나? | 신호만 잠깐 끊기면 연결은 유지되고 멈췄다가 이어진다. 연결이 죽는 건 재연결 과정에서 소켓이 버려질 때다. |")
        report.appendLine("| 프레임이 빠지나? | 연결이 살아 있으면 0. 연결이 죽으면 죽기 직전 보낸 **뒤쪽 연속 구간**만 빠진다 (중간 구멍 합계 $totalHoles). ACK를 못 받은 것으로 알 수 있다. |")
        report.appendLine("| 순서가 바뀌나? | 한 연결 안에서는 바뀌지 않는다 (순서 바뀜 합계 $totalReorders, 서버가 두 번 받은 청크 $totalServerDuplicates). 재연결 후 순서는 클라이언트가 다시 보내는 순서를 따른다. |")
    }

    /**
     * 와이파이 구간을 흉내 내는 TCP 프록시.
     * pause: 바이트를 전달하지 않는다 (양쪽 소켓은 살아 있어 TCP 버퍼가 차면 보내는 쪽이 기다린다).
     * cut:   양쪽 연결을 RST로 끊는다.
     */
    private class FlakyNetwork(private val serverPort: Int) : AutoCloseable {
        private val listener = ServerSocket(0)
        private val sockets = CopyOnWriteArrayList<Socket>()
        val port: Int get() = listener.localPort

        @Volatile
        var paused = false
            private set

        init {
            thread(isDaemon = true) {
                while (!listener.isClosed) {
                    val client = runCatching { listener.accept() }.getOrNull() ?: break
                    val server = Socket("localhost", serverPort)
                    sockets += client
                    sockets += server
                    pipe(client, server)
                    pipe(server, client)
                }
            }
        }

        fun pauseFor(millis: Long) {
            paused = true
            if (millis != Long.MAX_VALUE) {
                thread(isDaemon = true) {
                    Thread.sleep(millis)
                    paused = false
                }
            }
        }

        fun cut() {
            sockets.forEach { socket ->
                runCatching {
                    socket.setSoLinger(true, 0) // close 시 RST
                    socket.close()
                }
            }
            sockets.clear()
            paused = false
        }

        override fun close() {
            cut()
            listener.close()
        }

        private fun pipe(from: Socket, to: Socket) = thread(isDaemon = true) {
            val buffer = ByteArray(8 * 1024)
            runCatching {
                val input = from.getInputStream()
                val output = to.getOutputStream()
                while (true) {
                    while (paused && !from.isClosed) Thread.sleep(5)
                    val read = input.read(buffer)
                    if (read < 0) break
                    output.write(buffer, 0, read)
                    output.flush()
                }
            }
            runCatching { to.close() }
        }
    }
}
