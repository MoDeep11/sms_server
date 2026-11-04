package modeep.backend.reliability

import modeep.backend.support.RealServerTest
import org.junit.jupiter.api.MethodOrderer
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.TestInstance
import org.junit.jupiter.api.TestMethodOrder
import java.net.ServerSocket
import java.net.Socket
import java.util.UUID
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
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
 *  - 보내는 도중 cut: 청크를 계속 보내는 중 한 프레임을 정해진 바이트까지만 전달하고 RST (업로드 중 와이파이가 끊긴 경우, 재전송 없음)
 * 서버에 도착한 순서는 DB의 INSERT 순서(id)로 확인한다.
 *
 * Docker가 없으면 skip (TEST_SERVICES=local 이면 로컬 바이너리로 실행). 결과: build/reports/network-interruption.md
 */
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
        report.appendLine("## 1~2 결론\n")
        report.appendLine("| 궁금한 것 | 결과 |")
        report.appendLine("| --- | --- |")
        report.appendLine("| 연결만 끊기나? | 신호만 잠깐 끊기면 연결은 유지되고 멈췄다가 이어진다. 연결이 죽는 건 재연결 과정에서 소켓이 버려질 때다. |")
        report.appendLine("| 프레임이 빠지나? | 연결이 살아 있으면 0. 연결이 죽으면 죽기 직전 보낸 **뒤쪽 연속 구간**만 빠진다 (중간 구멍 합계 $totalHoles). ACK를 못 받은 것으로 알 수 있다. |")
        report.appendLine("| 순서가 바뀌나? | 한 연결 안에서는 바뀌지 않는다 (순서 바뀜 합계 $totalReorders, 서버가 두 번 받은 청크 $totalServerDuplicates). 재연결 후 순서는 클라이언트가 다시 보내는 순서를 따른다. |")
    }

    @Test
    fun `3 데이터를 보내는 도중 와이파이가 끊기면 무엇이 유실되는가`() {
        val cutSequence = 5
        report.appendLine("## 3. 데이터를 보내는 도중 와이파이 끊김 (재전송 없음, ${cutSequence}번 청크 프레임을 보내는 도중 RST)\n")
        report.appendLine("- 클라이언트는 1~${chunksPerRequest}번을 100ms 간격으로 보내기만 한다. ACK를 기다리지 않고, 끊긴 뒤 다시 연결하거나 다시 보내지 않는다.")
        report.appendLine("- 끊긴 순간부터 양방향 모두 막힌다 (서버가 처리했더라도 클라이언트는 ACK를 받지 못한다).\n")
        report.appendLine(
            "| 끊긴 위치 (${cutSequence}번 프레임 안) | 클라이언트가 보냄 | 서버 저장 | 유실된 번호 | 그중 중간 구멍 | " +
                "${cutSequence}번 저장됨 | 깨진 청크 | ACK 받음 | 저장됐지만 ACK 못 받음 | 끊김 감지 |",
        )
        report.appendLine("| --- | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: | --- |")

        val original = java.util.Base64.getDecoder().decode(oneSecondAudio)
        // sequence 1~9는 자릿수가 같아 WebSocket 위에서 차지하는 바이트 수도 같다.
        val wireBytes = webSocketWireBytes(chunkFrameBytes(chunk(UUID.randomUUID(), cutSequence)))
        val cutPoints = listOf(
            "STOMP 헤더 중간" to 28L,
            "첫 WS 메시지 끝 (STOMP 프레임 미완성)" to WS_PIECE + 8L,
            "본문 중간" to wireBytes / 2,
            "마지막 1바이트(NULL 종료문자) 전" to wireBytes - 1,
            "프레임 전부 전달 직후" to wireBytes,
        )
        var lostTotal = 0
        var partialStored = 0
        var corruptedTotal = 0

        val server = startServer()
        try {
            for ((label, offset) in cutPoints) {
                FlakyNetwork(server.port).use { network ->
                    val requestId = UUID.randomUUID()
                    val client = Client(network.port)
                    Thread.sleep(100) // READY까지의 바이트가 프록시를 다 지나가도록

                    // 1~(cutSequence-1)번 프레임을 지나 cutSequence번 프레임의 offset 바이트째에서 끊는다.
                    network.cutUpstreamAfter((cutSequence - 1) * wireBytes + offset)
                    var sent = 0
                    for (sequence in 1..chunksPerRequest) {
                        if (!client.trySend(chunk(requestId, sequence), timeoutSeconds = 10)) break
                        sent = sequence // 소켓에 써졌다 = 클라이언트는 보냈다고 믿는다
                        Thread.sleep(100)
                    }
                    check(network.awaitCut(15_000)) { "끊김이 일어나지 않음" }
                    Thread.sleep(500) // 서버가 받은 만큼 처리할 시간

                    val acked = client.ackArrivalBySequence.keys.toSet()
                    val stored = storedInOrder(requestId)
                    val lost = (1..sent).filterNot { it in stored }
                    val holes = lost.count { it < (stored.maxOrNull() ?: 0) }
                    val cutChunkStored = cutSequence in stored
                    val corrupted = stored.size - countStoredEqualTo(requestId, original)
                    val storedButNotAcked = stored.count { it !in acked }
                    val detected = client.closedAt?.let { "${it - network.cutAt}ms 후 (${client.closedBy})" } ?: "못 함"

                    lostTotal += lost.size
                    if (cutChunkStored && offset < wireBytes) partialStored++
                    corruptedTotal += corrupted
                    report.appendLine(
                        "| $label (${"%,d".format(offset)} / ${"%,d".format(wireBytes)}B) | $sent | ${stored.size} | " +
                            "${lost.ifEmpty { "없음" }} | $holes | ${if (cutChunkStored) "예" else "아니오"} | $corrupted | " +
                            "${acked.size} | $storedButNotAcked | $detected |",
                    )

                    assertTrue(stored.containsAll(acked), "[$label] ACK한 청크가 저장돼 있지 않음")
                    assertEquals((1..stored.size).toList(), stored, "[$label] 저장된 청크에 구멍이 있거나 순서가 바뀜")
                    if (offset < wireBytes) assertTrue(!cutChunkStored, "[$label] 덜 받은 프레임이 저장됨")
                    assertEquals(0, corrupted, "[$label] 내용이 깨진 청크가 저장됨")
                    client.cut()
                }
            }
        } finally {
            server.close()
        }

        report.appendLine()
        report.appendLine("- 유실 합계 $lostTotal 청크, 덜 받은 프레임이 저장된 경우 $partialStored, 내용이 깨진 청크 $corruptedTotal.")
        report.appendLine(
            "- 재전송이 없으면 끊긴 프레임과 그 뒤에 보낸 청크는 그대로 유실된다. " +
                "서버에는 1번부터 끊기기 직전까지의 온전한 청크만 남고, 반쯤 받은 프레임은 저장되지 않는다.\n",
        )
    }

    /** Client.send가 만드는 STOMP SEND 프레임의 바이트 수 (ASCII라 글자 수 = 바이트 수). */
    private fun chunkFrameBytes(json: String) =
        "SEND\ndestination:/app/translations\ncontent-type:application/json\ncontent-length:${json.length}\n\n$json\u0000".length.toLong()

    /** Client.send는 16KB씩 잘라 WebSocket 메시지로 보낸다. 클라이언트 프레임 헤더 = 2 + 확장 길이 + 마스크 4바이트. */
    private fun webSocketWireBytes(stompBytes: Long): Long {
        var total = 0L
        var left = stompBytes
        while (left > 0) {
            val piece = minOf(left, WS_PIECE)
            total += piece + 2 + 4 + when {
                piece < 126 -> 0
                piece < 65_536 -> 2
                else -> 8
            }
            left -= piece
        }
        return total
    }

    /** 저장된 청크 중 내용이 원본과 똑같은 것의 개수. */
    private fun countStoredEqualTo(requestId: UUID, audio: ByteArray): Int =
        postgres.connect().use { connection ->
            connection.prepareStatement(
                "select count(*) from speech_audio_chunk c join speech_translation t on t.id = c.speech_translation_id " +
                    "where t.request_id = '$requestId' and c.audio_data = ?",
            ).use { statement ->
                statement.setBytes(1, audio)
                statement.executeQuery().use { rs -> rs.next(); rs.getInt(1) }
            }
        }

    /**
     * 와이파이 구간을 흉내 내는 TCP 프록시.
     * pause: 바이트를 전달하지 않는다 (양쪽 소켓은 살아 있어 TCP 버퍼가 차면 보내는 쪽이 기다린다).
     * cut:   양쪽 연결을 RST로 끊는다.
     * cutUpstreamAfter: 클라이언트→서버로 정확히 N바이트를 더 보낸 지점에서 끊는다 (요청을 보내는 도중 끊김).
     */
    private class FlakyNetwork(private val serverPort: Int) : AutoCloseable {
        private val listener = ServerSocket(0)
        private val sockets = CopyOnWriteArrayList<Socket>()
        val port: Int get() = listener.localPort

        /** 클라이언트→서버로 전달한 바이트 수 (HTTP 업그레이드 포함). */
        val upstreamBytes = AtomicLong()

        @Volatile
        private var upstreamCutAt = Long.MAX_VALUE

        /** 끊는 지점에 도달한 뒤에는 서버→클라이언트 바이트를 버린다. */
        @Volatile
        private var downstreamBlocked = false
        private val cutDone = CountDownLatch(1)

        /** 끊은 시각(ms). */
        @Volatile
        var cutAt = 0L
            private set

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
                    pipe(client, server, upstream = true)
                    pipe(server, client, upstream = false)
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

        /** 지금부터 클라이언트→서버로 [bytes]바이트를 더 전달한 뒤 양쪽을 RST로 끊는다. */
        fun cutUpstreamAfter(bytes: Long) {
            upstreamCutAt = upstreamBytes.get() + bytes
        }

        fun awaitCut(timeoutMs: Long) = cutDone.await(timeoutMs, TimeUnit.MILLISECONDS)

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

        private fun pipe(from: Socket, to: Socket, upstream: Boolean) = thread(isDaemon = true) {
            val buffer = ByteArray(8 * 1024)
            runCatching {
                val input = from.getInputStream()
                val output = to.getOutputStream()
                while (true) {
                    while (paused && !from.isClosed) Thread.sleep(5)
                    val read = input.read(buffer)
                    if (read < 0) break
                    if (!upstream) {
                        if (!downstreamBlocked) {
                            output.write(buffer, 0, read)
                            output.flush()
                        }
                        continue
                    }
                    val allowed = (upstreamCutAt - upstreamBytes.get()).coerceIn(0, read.toLong()).toInt()
                    val reachesCut = upstreamBytes.get() + read >= upstreamCutAt
                    if (reachesCut) downstreamBlocked = true
                    if (allowed > 0) {
                        output.write(buffer, 0, allowed)
                        output.flush()
                        upstreamBytes.addAndGet(allowed.toLong())
                    }
                    if (reachesCut) {
                        // RST로 닫으면 커널 송신 버퍼에 남은 바이트는 버려진다. 서버가 다 받을 때까지 잠깐 기다린 뒤 끊는다.
                        Thread.sleep(300)
                        cutAt = System.currentTimeMillis()
                        cut()
                        cutDone.countDown()
                        break
                    }
                }
            }
            runCatching { to.close() }
        }
    }

    private companion object {
        const val WS_PIECE = 16L * 1024
    }
}
