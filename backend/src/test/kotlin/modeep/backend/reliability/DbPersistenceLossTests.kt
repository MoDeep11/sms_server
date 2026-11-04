package modeep.backend.reliability

import modeep.backend.support.RealServerTest
import org.junit.jupiter.api.MethodOrderer
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.TestInstance
import org.junit.jupiter.api.TestMethodOrder
import java.util.UUID
import kotlin.concurrent.thread
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * 질문: 번역 입력을 DB에 저장할 가치가 있나?
 *  1) 전달 과정에서 실제로 얼마나 유실되나
 *  2) 서버가 재시작되면 DB가 얼마나 지켜주나 (= 이익)
 *  3) 그 대가로 지연과 용량이 얼마나 드나 (= 비용)
 *
 * Docker가 없으면 skip (TEST_SERVICES=local 이면 로컬 바이너리로 실행). 결과: build/reports/db-persistence-loss.md
 */
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
@TestMethodOrder(MethodOrderer.MethodName::class)
class DbPersistenceLossTests : RealServerTest("db-persistence-loss", "DB 저장 효과 측정") {

    @Test
    fun `1 전달 과정 유실 - 연결이 갑자기 끊기면 ACK 전 청크만 유실된다`() {
        val server = startServer()
        var sent = 0
        var stored = 0
        var acked = 0
        var ackedButNotStored = 0
        try {
            repeat(30) {
                val requestId = UUID.randomUUID()
                val cutAt = random.nextInt(1, chunksPerRequest + 1) // 이 청크까지 보내고 연결을 끊는다
                val client = Client(server.port)
                for (sequence in 1..cutAt) client.send(chunk(requestId, sequence))
                // 바로 끊으면 ACK가 하나도 도착하지 않아 검증이 무의미해진다. 0~150ms 뒤 끊어 일부만 ACK된 상태를 만든다.
                Thread.sleep(random.nextLong(0, 150))
                val ackedSequences = client.ackedSoFar()
                client.cut()

                Thread.sleep(500)
                val saved = storedSequences(requestId)
                sent += cutAt
                stored += saved.size
                acked += ackedSequences.size
                ackedButNotStored += ackedSequences.count { it !in saved }
            }
        } finally {
            server.close()
        }

        report.appendLine("## 1. 전달 과정 유실 (30회, 전송 도중 연결을 갑자기 끊음)\n")
        report.appendLine("| 보낸 청크 | DB에 도착 | 전달 중 유실 | ACK 받은 청크 | ACK 받았는데 없는 청크 |")
        report.appendLine("| ---: | ---: | ---: | ---: | ---: |")
        report.appendLine("| $sent | $stored | ${sent - stored} (${percent(sent - stored, sent)}) | $acked | $ackedButNotStored |\n")
        assertEquals(0, ackedButNotStored, "ACK를 보냈는데 저장되지 않은 청크가 있음")
    }

    @Test
    fun `2 서버 재시작 - ACK한 청크는 모두 DB에 남고 이어서 완료할 수 있다`() {
        var acked = 0
        var ackedAndKept = 0
        var requests = 0
        var recovered = 0

        repeat(5) {
            // 10명이 동시에 말하는 도중 서버를 내린다.
            val server = startServer()
            val requestIds = List(10) { UUID.randomUUID() }
            val ackedByRequest = requestIds.associateWith { mutableSetOf<Int>() }
            val senders = requestIds.map { requestId ->
                val client = Client(server.port)
                thread {
                    for (sequence in 1..chunksPerRequest) {
                        if (!client.trySend(chunk(requestId, sequence))) break
                        Thread.sleep(20) // 실제 1초 간격을 압축
                    }
                    Thread.sleep(300)
                    ackedByRequest.getValue(requestId) += client.ackedSoFar()
                    client.cut()
                }
            }
            Thread.sleep(random.nextLong(100, 600))
            server.close()
            senders.forEach { it.join() }

            // 재시작 후: DB에 남은 것 확인, ACK 못 받은 청크만 다시 보내고 COMMIT
            val restarted = startServer()
            try {
                for (requestId in requestIds) {
                    val ackedSequences = ackedByRequest.getValue(requestId)
                    val kept = storedSequences(requestId)
                    acked += ackedSequences.size
                    ackedAndKept += ackedSequences.count { it in kept }

                    val client = Client(restarted.port)
                    for (sequence in (1..chunksPerRequest).filterNot { it in ackedSequences }) client.send(chunk(requestId, sequence))
                    client.send(commit(requestId))
                    val done = client.awaitReply { it.path("type").asString() == "ERROR" || it.path("data").path("status").asString() == "PROCESSING" }
                    if (done?.path("data")?.path("status")?.asString() == "PROCESSING") recovered++
                    requests++
                    client.cut()
                }
            } finally {
                restarted.close()
            }
        }

        report.appendLine("## 2. 서버 재시작 (5회 × 동시 10명, 요청당 ${chunksPerRequest}초 분량)\n")
        report.appendLine("| | DB에 저장 | 메모리에만 보관했다면 |")
        report.appendLine("| --- | ---: | ---: |")
        report.appendLine("| ACK 받은 청크 중 남은 것 | $ackedAndKept / $acked | 0 / $acked (프로세스와 함께 사라짐) |")
        report.appendLine("| 사용자가 다시 말해야 하는 시간 | ${acked - ackedAndKept}초 | ${acked}초 (요청당 평균 ${"%.1f".format(acked.toDouble() / requests)}초) |")
        report.appendLine("| 재시작 후 요청 완료 | $recovered / $requests | 0 / $requests (처음부터 다시) |\n")
        assertEquals(acked, ackedAndKept, "ACK한 청크가 재시작 후 사라짐")
        assertEquals(requests, recovered, "재시작 후 요청을 완료하지 못함")
    }

    @Test
    fun `3 비용 - DB 저장으로 늘어나는 지연과 용량`() {
        val server = startServer()
        val withDb = mutableListOf<Double>()
        val withoutDb = mutableListOf<Double>()
        val sizeBefore = tableBytes()
        try {
            repeat(10) {
                val requestId = UUID.randomUUID()
                val client = Client(server.port)
                for (sequence in 1..chunksPerRequest) {
                    // 같은 크기 메시지를 DB 저장 경로(ACK)와 저장 없이 바로 거절되는 경로(ERROR)로 번갈아 보낸다.
                    withDb += client.roundTripMs(chunk(requestId, sequence))
                    withoutDb += client.roundTripMs(chunk(requestId, sequence).replace("PCM_S16LE", "MP3"))
                }
                client.cut()
            }
        } finally {
            server.close()
        }
        val bytesPerSecond = (tableBytes() - sizeBefore) / (10 * chunksPerRequest)
        val extraMs = p(withDb, 50) - p(withoutDb, 50)

        report.appendLine("## 3. 비용 (300청크, 청크마다 응답을 기다림)\n")
        report.appendLine("| | p50 | p95 |")
        report.appendLine("| --- | ---: | ---: |")
        report.appendLine("| 저장 없이 응답 | ${"%.1f".format(p(withoutDb, 50))}ms | ${"%.1f".format(p(withoutDb, 95))}ms |")
        report.appendLine("| DB 저장 후 ACK | ${"%.1f".format(p(withDb, 50))}ms | ${"%.1f".format(p(withDb, 95))}ms |\n")
        report.appendLine("- 청크(음성 1초)당 추가 지연: 약 ${"%.1f".format(extraMs)}ms (응답 제한 1,000ms 대비)")
        report.appendLine("- 저장 용량: 음성 1초당 ${"%,d".format(bytesPerSecond)} bytes ≈ 1분당 ${"%.1f".format(bytesPerSecond * 60 / 1_048_576.0)} MiB (보존 24시간 후 삭제 대상)\n")
        report.appendLine("## 결론\n")
        report.appendLine("- 이익: 서버가 재시작돼도 ACK한 음성을 잃지 않는다 (2번 표). DB가 없으면 진행 중이던 사용자가 그만큼 다시 말해야 한다.")
        report.appendLine("- 비용: 청크당 약 ${"%.1f".format(extraMs)}ms, 음성 1분당 약 ${"%.1f".format(bytesPerSecond * 60 / 1_048_576.0)} MiB.")
        assertTrue(p(withDb, 95) < 1_000, "DB 저장 후 ACK p95가 1초를 넘음")
    }

    @Test
    fun `4 누락과 순서 역전 - ACK의 lastStoredSequence는 빠짐없이 저장된 마지막 순번이고 후퇴하지 않는다`() {
        val server = startServer()
        val requestId = UUID.randomUUID()
        val acks = try {
            val client = Client(server.port)
            // TC-06: 1, 2, 4, 3, 4 / TC-04: 이미 저장된 1 재전송
            listOf(1, 2, 4, 3, 4, 1).map { sequence ->
                client.send(chunk(requestId, sequence))
                val ack = checkNotNull(client.awaitReply { it.path("type").asString() == "ACK" }) { "ACK 미수신: $sequence" }
                ack.path("data").let { Triple(it.path("lastStoredSequence").intValue(), it.path("nextExpectedSequence").intValue(), it.path("duplicate").booleanValue()) }
            }.also { client.cut() }
        } finally {
            server.close()
        }

        assertEquals(
            listOf(Triple(1, 2, false), Triple(2, 3, false), Triple(2, 3, false), Triple(4, 5, false), Triple(4, 5, true), Triple(4, 5, true)),
            acks,
        )
        assertEquals(listOf(1, 2, 4, 3), storedInOrder(requestId), "중복 청크가 새 행을 만듦")
    }
}
