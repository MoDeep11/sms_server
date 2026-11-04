package modeep.backend.reliability

import io.micrometer.core.instrument.MeterRegistry
import modeep.backend.support.RealServerTest
import modeep.backend.support.ThrottledNetwork
import modeep.backend.translation.metrics.STAGE_METRIC
import modeep.backend.translation.metrics.Stage
import org.junit.jupiter.api.MethodOrderer
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.TestMethodOrder
import java.awt.Color
import java.awt.image.BufferedImage
import java.io.ByteArrayOutputStream
import java.time.Instant
import java.util.Base64
import java.util.UUID
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong
import javax.imageio.ImageIO
import kotlin.concurrent.thread
import kotlin.test.assertEquals

/**
 * 질문: 통역 한 번이 3초 안에 나가야 한다면, 우리 서버 구간이 그중 얼마를 쓰는가? ("문제의 크기" 한 줄을 쓰기 위한 측정)
 *
 *  1) 프레임 수신 → 디코딩 → DB 저장(커밋) → ACK 전송: 서버 안에서 구간별로 (Micrometer `translation.stage` 타이머)
 *  2) DB 저장 → gRPC 전송: AI 서버 자리에 가짜 gRPC 서버를 두고, 저장된 청크를 보내기 시작해서 AI 서버가 받을 때까지
 *
 * AI 서버 없이 돌린다. 앱·DB·부하 클라이언트가 한 머신이라 절댓값보다 구간끼리의 비율로 읽는다.
 * Docker가 없으면 skip (TEST_SERVICES=local 이면 로컬 바이너리). 결과: build/reports/segment-latency.md
 */
@TestMethodOrder(MethodOrderer.MethodName::class)
class SegmentLatencyTests : RealServerTest("segment-latency", "서버 구간별 소요 시간 (수신 → DB 저장 → ACK, DB 저장 → gRPC 전송)") {
    private val fps = 15
    private val framesPerChunk = 3 // MediaPolicy 기본값
    private val chunkIntervalMs = 200L
    private val width = 640
    private val height = 480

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

    /** 1번 테스트가 잰 "수신 → ACK" 서버 합계 p95(ms). 2번 테스트의 합산 줄에 쓴다. */
    private var serverHandleP95Ms: Double? = null

    /** 마지막 [runUsers]에서 보냈는데 ACK가 오지 않은 청크 수와 받은 ERROR 응답 수 (측정을 멈추지 않고 표에 남긴다). */
    private var lostAcks = 0
    private var errorReplies = 0

    private fun videoChunk(requestId: UUID, sequence: Int): String {
        val first = (sequence - 1) * framesPerChunk + 1
        val now = System.currentTimeMillis()
        return """{"type":"VIDEO_CHUNK","requestId":"$requestId","sequence":$sequence,"timestamp":"${Instant.now()}",""" +
            """"input":{"encoding":"JPEG","width":$width,"height":$height,"fps":$fps,"frames":[""" +
            (first until first + framesPerChunk).joinToString(",") { index ->
                """{"frameIndex":$index,"capturedAt":"${Instant.ofEpochMilli(now)}","contentBase64":"${jpegs[(index - 1) % fps]}"}"""
            } + "]}}"
    }

    private fun fmt(value: Double) = "%,.1f".format(value)

    private fun timerRow(registry: MeterRegistry, label: String, stage: String): String {
        val timer = registry.find(STAGE_METRIC).tag("stage", stage).timer() ?: return "| $label | 0 | - | - | - | - |"
        val percentiles = timer.takeSnapshot().percentileValues()
        fun at(q: Double) = percentiles.first { it.percentile() == q }.value(TimeUnit.MILLISECONDS)
        return "| $label | ${timer.count()} | ${fmt(timer.mean(TimeUnit.MILLISECONDS))} | ${fmt(at(0.5))} | ${fmt(at(0.95))} | ${fmt(at(0.99))} |"
    }

    private fun p95Of(registry: MeterRegistry, stage: String): Double =
        registry.find(STAGE_METRIC).tag("stage", stage).timer()!!
            .takeSnapshot().percentileValues().first { it.percentile() == 0.95 }.value(TimeUnit.MILLISECONDS)

    @Test
    fun `1 프레임 수신부터 ACK 전송까지 서버 구간별 시간`() {
        val userCounts = listOf(1, 10)
        val seconds = 10
        val server = startServer()
        val registry = server.getBean(MeterRegistry::class.java)
        report.appendLine("> 환경: 수어 ${fps}fps, ${framesPerChunk}장(${chunkIntervalMs}ms)씩 한 청크, 프레임 $width×$height JPEG 평균 ${"%,.0f".format(averageJpegBytes)} bytes, 청크 평균 ${"%,.0f".format(averageJpegBytes * framesPerChunk / 1024)} KB, ${postgres.description}. 네트워크 제한 없음(서버 시간만 보려고).\n")
        report.appendLine("## 1. 서버 안 구간별 시간: 수신 → 디코딩 → DB 저장 → ACK 전송\n")
        try {
            // 워밍업: JIT·커넥션 풀·첫 INSERT 비용이 측정에 섞이지 않게 3초 분량을 보내고 버린다
            runUsers(server.port, 1, 3)
            for (users in userCounts) {
                registry.find(STAGE_METRIC).timers().forEach { registry.remove(it) } // 워밍업/이전 측정 지우기
                val rtts = runUsers(server.port, users, seconds)
                report.appendLine("### 동시 ${users}명 (사용자마다 ${seconds}초, 초당 ${1000 / chunkIntervalMs}청크)\n")
                report.appendLine("보낸 ${users * seconds * 1000 / chunkIntervalMs.toInt()}청크 중 ACK 못 받음 ${lostAcks}개, ERROR 응답 ${errorReplies}개\n")
                report.appendLine("| 구간 | 횟수 | 평균(ms) | p50 | p95 | p99 |")
                report.appendLine("| --- | ---: | ---: | ---: | ---: | ---: |")
                report.appendLine(timerRow(registry, "디코딩 (JSON 파싱·검증)", Stage.DECODE))
                report.appendLine(timerRow(registry, "DB 저장 (base64 해제 + 커밋)", Stage.DB_SAVE))
                report.appendLine(timerRow(registry, "ACK 전송 (아웃바운드 채널에 넘기기)", Stage.ACK_SEND))
                report.appendLine(timerRow(registry, "**서버 합계 (수신 → ACK 넘김)**", Stage.HANDLE_TOTAL))
                report.appendLine(
                    "| 클라이언트가 본 청크 왕복 (보냄 → ACK 도착) | ${rtts.size} | ${fmt(rtts.average())} | ${fmt(p(rtts, 50))} | ${fmt(p(rtts, 95))} | ${fmt(p(rtts, 99))} |\n",
                )
                if (users == userCounts.first()) serverHandleP95Ms = p95Of(registry, Stage.HANDLE_TOTAL)
            }
        } finally {
            server.close()
        }
        report.appendLine("- 서버 합계 = 컨트롤러가 메시지를 받은 순간부터 응답을 모두 STOMP 아웃바운드 채널에 넘기기까지. 소켓에 실제로 쓰는 시간은 비동기라 클라이언트 왕복 쪽에 들어간다.")
        report.appendLine("- 클라이언트 왕복과 서버 합계의 차이 = 웹소켓 수신·프레임 조립·소켓 쓰기·부하 클라이언트 쪽 처리 (같은 머신이라 네트워크는 거의 0).\n")
    }

    /** users명이 동시에 ${seconds}초 실시간으로 보낸다. 청크마다 (보냄 → ACK 도착) ms를 돌려준다. */
    private fun runUsers(port: Int, users: Int, seconds: Int): List<Double> {
        val chunks = seconds * 1000 / chunkIntervalMs.toInt()
        val clients = List(users) { Client(port, mode = "SIGN_TO_SPEECH") }
        val startedAt = System.currentTimeMillis() + 200
        val results = clients.map { client ->
            val requestId = UUID.randomUUID()
            val sendAt = HashMap<Int, Long>()
            val userStart = startedAt + random.nextLong(0, chunkIntervalMs) // 사용자마다 시작을 흩뜨린다
            val worker = thread {
                for (sequence in 1..chunks) {
                    Thread.sleep(maxOf(0, userStart + sequence * chunkIntervalMs - System.currentTimeMillis()))
                    val json = videoChunk(requestId, sequence)
                    sendAt[sequence] = System.currentTimeMillis()
                    if (!client.trySend(json, timeoutSeconds = 10)) break
                }
            }
            Triple(client, worker, sendAt)
        }
        val rtts = mutableListOf<Double>()
        lostAcks = 0
        errorReplies = 0
        results.forEach { (client, worker, sendAt) ->
            worker.join()
            val deadline = System.currentTimeMillis() + 15_000
            while (client.ackArrivalBySequence.size < sendAt.size && System.currentTimeMillis() < deadline) Thread.sleep(50)
            lostAcks += sendAt.size - client.ackArrivalBySequence.size
            errorReplies += client.drainReplies().count { it.path("type").asString() == "ERROR" }
            sendAt.forEach { (sequence, sent) -> client.ackArrivalBySequence[sequence]?.let { rtts += (it - sent).toDouble() } }
            client.cut()
        }
        Thread.sleep(500) // 다음 측정 전에 밀린 처리를 비운다
        return rtts
    }

    @Test
    fun `2 DB 저장 뒤 gRPC로 AI 서버에 보내기까지`() {
        val mock = AiGrpcMock()
        val filler = random.nextBytes(2_000_000)
        val warmup = 50
        val calls = 200
        val ids = AtomicLong()
        val payloads = listOf(
            "음성 1초" to 32_000,
            "수어 ${framesPerChunk}장 (현재 청크)" to (averageJpegBytes * framesPerChunk).toInt(),
            "수어 15장 (1초치)" to (averageJpegBytes * fps).toInt(),
        )
        // 두 번째 링크: 서버와 AI 서버가 다른 호스트에 있을 때를 가정한 한 방향 지연 (왕복 = 2배)
        val links = listOf("같은 머신 (loopback)" to 0L, "서버↔AI 왕복 10ms 가정" to 5L, "서버↔AI 왕복 40ms 가정" to 20L)

        report.appendLine("## 2. DB 저장 → gRPC 전송 (AI 서버 자리는 가짜 gRPC 서버, 처리 지연 0)\n")
        report.appendLine("> 실제 AI proto 계약이 아직 없어 바이트 덩어리를 보내는 unary 호출로 잰다. protobuf 직렬화 시간은 빠져 있다. 청크 하나당 호출 ${calls}회(워밍업 ${warmup}회 제외).\n")
        report.appendLine("| 링크 | 보낼 데이터 | 크기 | 전송 p50 (보냄 → AI가 받음) | 전송 p95 | 왕복 p50 (응답까지) | 왕복 p95 |")
        report.appendLine("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
        try {
            for ((linkName, oneWayDelayMs) in links) {
                val proxy = if (oneWayDelayMs > 0) ThrottledNetwork(mock.port, 1_000_000_000L, oneWayDelayMs) else null
                val channel = mock.channel(proxy?.port ?: mock.port)
                try {
                    for ((payloadName, size) in payloads) {
                        val oneWay = mutableListOf<Double>()
                        val roundTrip = mutableListOf<Double>()
                        repeat(warmup + calls) { n ->
                            val id = ids.incrementAndGet()
                            val payload = AiGrpcMock.payload(id, size, filler)
                            val startedAt = System.nanoTime()
                            mock.send(channel, payload)
                            val finishedAt = System.nanoTime()
                            if (n >= warmup) {
                                oneWay += (mock.receivedAtNanos.getValue(id) - startedAt) / 1_000_000.0
                                roundTrip += (finishedAt - startedAt) / 1_000_000.0
                            }
                        }
                        report.appendLine(
                            "| $linkName | $payloadName | ${"%,.0f".format(size / 1024.0)} KB | ${fmt(p(oneWay, 50))}ms | ${fmt(p(oneWay, 95))}ms | ${fmt(p(roundTrip, 50))}ms | ${fmt(p(roundTrip, 95))}ms |",
                        )
                    }
                } finally {
                    channel.shutdownNow()
                    proxy?.close()
                }
            }

            // 동시에 여러 사용자가 AI 서버로 보낼 때 (현재 청크 크기, loopback)
            val size = payloads[1].second
            val concurrent = 10
            val oneWay = java.util.Collections.synchronizedList(mutableListOf<Double>())
            val channel = mock.channel()
            try {
                repeat(10) { mock.send(channel, AiGrpcMock.payload(ids.incrementAndGet(), size, filler)) }
                List(concurrent) {
                    thread {
                        repeat(calls) {
                            val id = ids.incrementAndGet()
                            val startedAt = System.nanoTime()
                            mock.send(channel, AiGrpcMock.payload(id, size, filler))
                            oneWay += (mock.receivedAtNanos.getValue(id) - startedAt) / 1_000_000.0
                        }
                    }
                }.forEach { it.join() }
            } finally {
                channel.shutdownNow()
            }
            report.appendLine("\n동시 ${concurrent}명이 수어 ${framesPerChunk}장을 한 채널로 보낼 때(loopback) 전송 p50 ${fmt(p(oneWay, 50))}ms, p95 ${fmt(p(oneWay, 95))}ms.\n")
            assertEquals(concurrent * calls, oneWay.size)

            serverHandleP95Ms?.let { handle ->
                val grpc = fmt(p(oneWay, 95))
                report.appendLine("## 3. 합산: 우리 서버가 쓰는 시간 (사용자 1명, p95 기준)\n")
                report.appendLine("- 수신 → ACK 넘김: ${fmt(handle)}ms (1번 표)")
                report.appendLine("- DB 저장 → AI 서버가 받음: 같은 머신 ${grpc}ms (동시 ${concurrent}명 기준), 서버와 AI 서버가 떨어져 있으면 위 표의 링크별 값")
                report.appendLine("- 이 합은 AI 추론 시간과 응답 되돌리기를 뺀, 우리 서버만의 몫이다. 3초 목표에서 이 값을 빼면 AI 서버와 네트워크에 쓸 수 있는 시간이 남는다.\n")
            }
        } finally {
            mock.close()
        }
    }
}
