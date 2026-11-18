package modeep.backend.reliability

import modeep.backend.support.RealServerTest
import modeep.backend.support.ThrottledNetwork
import org.junit.jupiter.api.MethodOrderer
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.TestMethodOrder
import java.awt.Color
import java.awt.image.BufferedImage
import java.io.ByteArrayOutputStream
import java.time.Instant
import java.util.Base64
import java.util.UUID
import javax.imageio.ImageIO
import kotlin.concurrent.thread
import kotlin.test.assertEquals

/**
 * 질문: 수어 프레임을 왜 3장(0.2초)씩 묶어 보내고 저장하나? 1장씩이나 1초(15장)씩이면 안 되나?
 *
 * 15fps 카메라 프레임을 청크당 1·3·5·15장으로 묶어 같은 네트워크(업로드 대역폭 제한 + 지연)로 보낸다.
 *  1) 지연: 프레임이 찍힌 순간부터 서버 DB에 저장되고 ACK가 오기까지
 *  2) 비용: 메시지 수, 메시지 크기, DB 행 수와 용량
 *  3) 끊김: 전송 중 연결이 RST로 끊기면 클라이언트가 다시 보내야 하는 프레임 수
 *
 * Docker가 없으면 skip (TEST_SERVICES=local 이면 로컬 바이너리로 실행). 결과: build/reports/sign-chunk-size.md
 */
@TestMethodOrder(MethodOrderer.MethodName::class)
class SignChunkSizeTests : RealServerTest("sign-chunk-size", "수어 프레임을 몇 장씩 묶어 보낼까") {
    private val fps = 15
    private val framesPerChunkOptions = listOf(1, 3, 5, 15)
    private val width = 640
    private val height = 480
    private val uplinkBitsPerSecond = 10_000_000L // 10 Mbps
    private val oneWayDelayMs = 30L // RTT 60ms

    /** 서로 다른 640x480 JPEG 15장 (카메라 프레임 대용). */
    private val jpegs: List<String> = List(fps) { index ->
        val image = BufferedImage(width, height, BufferedImage.TYPE_INT_RGB)
        val graphics = image.createGraphics()
        for (y in 0 until height step 8) {
            graphics.color = Color((y * 255 / height + index * 10) % 256, 120, 200 - y * 150 / height)
            graphics.fillRect(0, y, width, 8)
        }
        repeat(40) {
            graphics.color = Color(random.nextInt(256), random.nextInt(256), random.nextInt(256))
            graphics.fillOval(random.nextInt(width), random.nextInt(height), 20 + random.nextInt(120), 20 + random.nextInt(120))
        }
        for (i in 0 until 6_000) image.setRGB(random.nextInt(width), random.nextInt(height), random.nextInt(0xFFFFFF)) // 센서 노이즈
        graphics.dispose()
        Base64.getEncoder().encodeToString(ByteArrayOutputStream().also { ImageIO.write(image, "jpeg", it) }.toByteArray())
    }
    private val averageJpegBytes = jpegs.map { Base64.getDecoder().decode(it).size }.average()

    private fun frameDelayMs(frameIndex: Int) = (frameIndex - 1) * 1000L / fps

    private fun videoChunk(requestId: UUID, sequence: Int, frameIndexes: List<Int>, startedAt: Long) = """{"type":"VIDEO_CHUNK","requestId":"$requestId","sequence":$sequence,"timestamp":"${Instant.now()}",""" +
        """"input":{"encoding":"JPEG","width":$width,"height":$height,"fps":$fps,"frames":[""" +
        frameIndexes.joinToString(",") { index ->
            """{"frameIndex":$index,"capturedAt":"${Instant.ofEpochMilli(startedAt + frameDelayMs(index))}","contentBase64":"${jpegs[(index - 1) % fps]}"}"""
        } + "]}}"

    /** 요청 하나의 저장된 (sequence → frameCount). */
    private fun storedBatches(requestId: UUID): Map<Int, Int> {
        val rows = query(
            "select b.sequence * 1000 + b.frame_count from sign_frame_batch b join sign_translation t on t.id = b.sign_translation_id " +
                "where t.request_id = '$requestId'",
        )
        return rows.associate { it / 1000 to it % 1000 }
    }

    /** 실시간으로 프레임을 찍어 framesPerChunk장 모일 때마다 보낸다. 보낸 청크의 (sequence → 프레임 번호들)을 돌려준다. */
    private fun stream(client: Client, requestId: UUID, framesPerChunk: Int, totalFrames: Int, startedAt: Long): Map<Int, List<Int>> {
        val sent = linkedMapOf<Int, List<Int>>()
        var sequence = 0
        for (first in 1..totalFrames step framesPerChunk) {
            val frames = (first until minOf(first + framesPerChunk, totalFrames + 1)).toList()
            val readyAt = startedAt + frameDelayMs(frames.last()) // 마지막 프레임이 찍혀야 보낼 수 있다
            Thread.sleep(maxOf(0, readyAt - System.currentTimeMillis()))
            sequence++
            if (!client.trySend(videoChunk(requestId, sequence, frames, startedAt), timeoutSeconds = 10)) break
            sent[sequence] = frames
        }
        return sent
    }

    @Test
    fun `1 청크당 프레임 수에 따른 지연과 비용`() {
        val seconds = 20
        val totalFrames = seconds * fps
        val server = startServer()
        report.appendLine("> 환경: 15fps, 프레임 $width×$height JPEG 평균 ${"%,.0f".format(averageJpegBytes)} bytes, 업로드 10 Mbps · 왕복 지연 60ms (TCP 프록시로 재현), ${postgres.description}.\n")
        report.appendLine("## 1. 정상 전송 (${seconds}초 = ${totalFrames}프레임)\n")
        report.appendLine("| 청크당 프레임 | 청크 길이 | 초당 메시지 | 메시지 크기 | 프레임→저장 ACK 평균 | p95 | 첫 프레임 ACK | 청크 ACK 왕복 p50 | 1분당 DB 행 | 1분당 DB 용량 |")
        report.appendLine("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        try {
            // 워밍업: JIT·커넥션 풀·첫 INSERT 비용이 첫 측정에만 섞이지 않게 3초 분량을 먼저 보내고 버린다
            Client(server.port, mode = "SIGN_TO_SPEECH").also {
                stream(it, UUID.randomUUID(), 3, 3 * fps, System.currentTimeMillis())
                Thread.sleep(500)
                it.cut()
            }
            for (framesPerChunk in framesPerChunkOptions) {
                ThrottledNetwork(server.port, uplinkBitsPerSecond, oneWayDelayMs).use { network ->
                    val client = Client(network.port, mode = "SIGN_TO_SPEECH")
                    val requestId = UUID.randomUUID()
                    val bytesBefore = tableBytes("sign_frame_batch")
                    val sendTimes = mutableMapOf<Int, Long>()
                    val startedAt = System.currentTimeMillis()
                    val sent = stream(client, requestId, framesPerChunk, totalFrames, startedAt)
                    sent.keys.forEach { sendTimes[it] = startedAt + frameDelayMs(sent.getValue(it).last()) }
                    val deadline = System.currentTimeMillis() + 15_000
                    while (client.ackArrivalBySequence.size < sent.size && System.currentTimeMillis() < deadline) Thread.sleep(50)
                    client.cut()

                    val frameLatencies = sent.flatMap { (sequence, frames) ->
                        val ack = client.ackArrivalBySequence[sequence] ?: return@flatMap emptyList()
                        frames.map { (ack - (startedAt + frameDelayMs(it))).toDouble() }
                    }
                    val chunkRoundTrips = sent.keys.mapNotNull { sequence -> client.ackArrivalBySequence[sequence]?.let { (it - sendTimes.getValue(sequence)).toDouble() } }
                    val storedFrames = storedBatches(requestId).values.sum()
                    val bytesPerMinute = (tableBytes("sign_frame_batch") - bytesBefore) * 60.0 / seconds
                    report.appendLine(
                        "| $framesPerChunk | ${"%.2f".format(framesPerChunk.toDouble() / fps)}초 | ${"%.0f".format(fps.toDouble() / framesPerChunk)} | " +
                            "${"%,.0f".format(client.bytesSent.toDouble() / sent.size / 1024)} KB | " +
                            "${"%,.0f".format(frameLatencies.average())}ms | ${"%,.0f".format(p(frameLatencies, 95))}ms | " +
                            "${"%,.0f".format(frameLatencies.first())}ms | ${"%,.0f".format(p(chunkRoundTrips, 50))}ms | " +
                            "${"%,d".format(60 * fps / framesPerChunk)} | ${"%.1f".format(bytesPerMinute / 1_048_576)} MiB |",
                    )
                    assertEquals(totalFrames, storedFrames, "${framesPerChunk}장씩: 저장된 프레임 수가 다름")
                    assertEquals(sent.size, chunkRoundTrips.size, "${framesPerChunk}장씩: ACK를 못 받은 청크가 있음")
                }
            }
        } finally {
            server.close()
        }
        report.appendLine()
        report.appendLine("- 프레임→저장 ACK = 카메라가 프레임을 찍은 순간부터 서버가 DB에 커밋하고 보낸 ACK가 도착하기까지. 묶음이 다 찰 때까지 기다리는 시간이 포함된다.")
        report.appendLine("- 1분당 DB 용량은 PostgreSQL이 TOAST 압축·행 헤더를 포함해 실제로 늘어난 크기다.\n")
    }

    @Test
    fun `2 전송 중 연결이 끊기면 다시 보내야 하는 프레임`() {
        val rounds = 8
        val server = startServer()
        report.appendLine("## 2. 전송 중 연결이 끊김(RST) (묶음 크기마다 ${rounds}회, 시작 후 2~6초 사이 무작위 시점)\n")
        report.appendLine("| 청크당 프레임 | 끊길 때까지 찍은 프레임 | ACK 받은 프레임 | 다시 보내야 하는 프레임 (평균) | 최대 | 그중 아직 안 보낸(묶는 중) 프레임 | 서버엔 저장됐지만 ACK 못 받은 프레임 | ACK 받았는데 저장 안 됨 |")
        report.appendLine("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        try {
            for (framesPerChunk in framesPerChunkOptions) {
                var captured = 0
                var acked = 0
                var unsent = 0
                var storedNotAcked = 0
                var ackedNotStored = 0
                val resend = mutableListOf<Int>()
                repeat(rounds) {
                    ThrottledNetwork(server.port, uplinkBitsPerSecond, oneWayDelayMs).use { network ->
                        val client = Client(network.port, mode = "SIGN_TO_SPEECH")
                        val requestId = UUID.randomUUID()
                        val cutAfterMs = random.nextLong(2_000, 6_000)
                        val startedAt = System.currentTimeMillis()
                        var cutAt = Long.MAX_VALUE
                        val cutter = thread {
                            Thread.sleep(cutAfterMs)
                            cutAt = System.currentTimeMillis()
                            network.cut()
                        }
                        val sent = stream(client, requestId, framesPerChunk, 10 * fps, startedAt)
                        cutter.join()
                        Thread.sleep(500)
                        val capturedFrames = (1..10 * fps).count { startedAt + frameDelayMs(it) <= cutAt }
                        val ackedSequences = client.ackArrivalBySequence.filterValues { it <= cutAt }.keys
                        val ackedFrames = ackedSequences.sumOf { sent[it]?.size ?: 0 }
                        val sentFrames = sent.values.flatten().count { startedAt + frameDelayMs(it) <= cutAt }
                        val stored = storedBatches(requestId)

                        captured += capturedFrames
                        acked += ackedFrames
                        resend += capturedFrames - ackedFrames
                        unsent += capturedFrames - minOf(capturedFrames, sentFrames)
                        storedNotAcked += stored.filterKeys { it !in ackedSequences }.values.sum()
                        ackedNotStored += ackedSequences.count { it !in stored }
                    }
                }
                report.appendLine(
                    "| $framesPerChunk | ${captured / rounds} | ${acked / rounds} | ${"%.1f".format(resend.average())} (${"%.2f".format(resend.average() / fps)}초) | " +
                        "${resend.max()} | ${"%.1f".format(unsent.toDouble() / rounds)} | ${"%.1f".format(storedNotAcked.toDouble() / rounds)} | $ackedNotStored |",
                )
                assertEquals(0, ackedNotStored, "${framesPerChunk}장씩: ACK했는데 저장 안 된 묶음이 있음")
            }
        } finally {
            server.close()
        }
        report.appendLine()
        report.appendLine("- 다시 보내야 하는 프레임 = 끊기기 전에 찍었지만 ACK를 못 받은 프레임. 클라이언트는 이만큼을 메모리에 들고 있다가 재연결 후 다시 보낸다.")
        report.appendLine("- 서버엔 저장됐지만 ACK 못 받은 프레임은 재전송 시 duplicate로 걸러진다 (새 행을 만들지 않음).\n")
    }

    @Test
    fun `3 같은 서버가 1초 안에 ACK하며 버티는 동시 사용자 수`() {
        val userCounts = listOf(2, 4, 6, 8, 10)
        val seconds = 8
        val server = startServer()
        report.appendLine("## 3. 동시 사용자를 늘릴 때 프레임→저장 ACK p95 (사용자마다 ${seconds}초, 네트워크 제한 없음)\n")
        report.appendLine("> 앱·DB·부하 클라이언트가 같은 ${Runtime.getRuntime().availableProcessors()}코어 머신에서 돈다. 절댓값보다 묶음 크기끼리의 비교로 읽는다.\n")
        report.appendLine("| 청크당 프레임 | " + userCounts.joinToString(" | ") { "${it}명" } + " | p95 1초 이내 최대 인원 |")
        report.appendLine("| ---: | " + userCounts.joinToString(" | ") { "---:" } + " | ---: |")
        try {
            Client(server.port, mode = "SIGN_TO_SPEECH").also {
                stream(it, UUID.randomUUID(), 3, 3 * fps, System.currentTimeMillis())
                Thread.sleep(500)
                it.cut()
            }
            for (framesPerChunk in framesPerChunkOptions) {
                val p95s = userCounts.map { users -> loadP95(server.port, users, seconds, framesPerChunk) }
                val capacity = userCounts.zip(p95s).filter { it.second < 1_000 }.maxOfOrNull { it.first }?.let { "${it}명" } ?: "2명 미만"
                report.appendLine(
                    "| $framesPerChunk | " + p95s.joinToString(" | ") { if (it.isInfinite()) "ACK 누락" else "${"%,.0f".format(it)}ms" } + " | $capacity |",
                )
            }
        } finally {
            server.close()
        }
        report.appendLine()
        report.appendLine("- 청크 하나 = 메시지 하나 = DB 트랜잭션 하나(부모 조회, 중복 확인, INSERT, 연속 구간 조회, 커밋). 1장씩이면 같은 영상에 메시지·트랜잭션이 3배다.\n")
    }

    /** users명이 동시에 실시간 전송했을 때 프레임→저장 ACK p95(ms). ACK를 못 받은 청크가 있으면 Infinity. */
    private fun loadP95(port: Int, users: Int, seconds: Int, framesPerChunk: Int): Double {
        val clients = List(users) { Client(port, mode = "SIGN_TO_SPEECH") }
        val startedAt = System.currentTimeMillis() + 200
        // 사용자마다 시작 시점을 0~66ms 흩뜨린다 (모두 같은 순간에 프레임을 찍지 않는다)
        val runs = clients.map { client ->
            val userStart = startedAt + random.nextLong(0, 1000L / fps)
            val result = java.util.concurrent.CompletableFuture<Map<Int, List<Int>>>()
            thread { result.complete(stream(client, UUID.randomUUID(), framesPerChunk, seconds * fps, userStart)) }
            Triple(client, result, userStart)
        }
        val latencies = mutableListOf<Double>()
        var missing = 0
        runs.forEach { (client, future, userStart) ->
            val sent = future.get()
            val deadline = System.currentTimeMillis() + 20_000
            while (client.ackArrivalBySequence.size < sent.size && System.currentTimeMillis() < deadline) Thread.sleep(50)
            missing += sent.size - client.ackArrivalBySequence.size
            sent.forEach { (sequence, frames) ->
                val ack = client.ackArrivalBySequence[sequence] ?: return@forEach
                frames.forEach { latencies += (ack - (userStart + frameDelayMs(it))).toDouble() }
            }
            client.cut()
        }
        Thread.sleep(1_000) // 다음 측정 전에 밀린 처리를 비운다
        return if (missing > 0) Double.POSITIVE_INFINITY else p(latencies, 95)
    }
}
