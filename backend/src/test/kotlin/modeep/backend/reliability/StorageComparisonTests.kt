package modeep.backend.reliability

import modeep.backend.support.AppProcess
import modeep.backend.support.RealServerTest
import modeep.backend.support.TestRedis
import org.junit.jupiter.api.MethodOrderer
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.TestMethodOrder
import tools.jackson.databind.JsonNode
import java.util.UUID
import kotlin.concurrent.thread
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * 질문: DB에 저장하면 느리지 않나? 메모리나 Redis 같은 다른 선택지 말고 왜 PostgreSQL인가?
 *
 * 같은 애플리케이션·같은 프로토콜(ACK는 저장소가 받아들인 뒤에만)에서 저장소만 바꿔 같은 장애를 주입한다.
 *  - 메모리: 애플리케이션 JVM 힙 (ConcurrentHashMap)
 *  - Redis: 영속성 끔 / AOF everysec / AOF always
 *  - PostgreSQL: 현재 구현
 * 장애: 애플리케이션 kill -9, 저장소 kill -9, Redis 메모리 한도(LRU 축출).
 * 애플리케이션은 별도 JVM으로 띄우고 SIGKILL 하므로 graceful shutdown 없이 메모리가 그대로 사라진다.
 *
 * "ACK했는데 사라짐"은 복구 후 ACK받은 청크를 다시 보내 duplicate=false(= 저장소에 없었음)가 오는지로 확인한다.
 * Docker가 없으면 skip (TEST_SERVICES=local 이면 로컬 바이너리로 실행). 결과: build/reports/storage-comparison.md
 */
@TestMethodOrder(MethodOrderer.MethodName::class)
class StorageComparisonTests : RealServerTest("storage-comparison", "어디에 저장할까: 메모리 vs Redis vs PostgreSQL") {

    private class Strategy(val key: String, val label: String, val storageType: String?, val redisArgs: List<String>?)

    private val strategies = listOf(
        Strategy("memory", "메모리 (JVM 힙)", "memory", null),
        Strategy("redis-none", "Redis 영속성 끔", "redis", listOf("--appendonly", "no", "--save", "")),
        Strategy("redis-everysec", "Redis AOF everysec", "redis", listOf("--appendonly", "yes", "--appendfsync", "everysec", "--save", "")),
        Strategy("redis-always", "Redis AOF always", "redis", listOf("--appendonly", "yes", "--appendfsync", "always", "--save", "")),
        Strategy("postgres", "PostgreSQL (현재)", null, null),
    )

    private val users = 10
    private val rounds = 3

    /** 한 번의 장애 주입 결과. */
    private class Round(val acked: Int, val ackedLost: Int, val completed: Int)

    private class Result(val strategy: Strategy) {
        val latencies = mutableListOf<Double>()
        val appCrash = mutableListOf<Round>()
        val storeCrash = mutableListOf<Round>()
        var bytesPerChunk: Long = 0
    }

    private fun extraArgs(strategy: Strategy) = listOfNotNull(strategy.storageType?.let { "--translation.storage.type=$it" }) +
        // 저장소가 죽었을 때 요청 스레드가 기본 30초씩 멈추지 않도록 Redis(1초)와 같은 1초로 맞춘다
        "--spring.datasource.hikari.connection-timeout=1000"

    @Test
    fun `1 저장소별 ACK 지연과 장애 시 ACK한 청크 유실`() {
        val results = strategies.map { strategy ->
            val result = Result(strategy)
            val redis = strategy.redisArgs?.let { TestRedis(it).apply { start() } }
            var restarts = 0
            fun startApp() = startServerProcess("${strategy.key}-${restarts++}", extraArgs(strategy), redis?.port ?: 6379)
            var app = startApp()
            try {
                // 1) 지연: 한 명이 300청크를 하나씩 보내고 ACK를 기다린다 (앞 30개는 워밍업)
                val before = redis?.usedMemory() ?: tableBytes()
                Client(app.port).also { client ->
                    val requestId = UUID.randomUUID()
                    for (sequence in 1..330) {
                        val ms = client.roundTripMs(chunk(requestId, sequence))
                        if (sequence > 30) result.latencies += ms
                    }
                    client.cut()
                }
                result.bytesPerChunk = ((redis?.usedMemory() ?: tableBytes()) - before) / 330

                // 2) 애플리케이션 kill -9 → 새 프로세스로 재시작
                repeat(rounds) {
                    val crashed = app
                    result.appCrash += crashRound(crashed, crash = { crashed.kill() }, recover = { startApp().also { app = it } })
                }

                // 3) 저장소 kill -9 → 같은 데이터 디렉터리로 재시작 (메모리는 저장소 = 애플리케이션이라 2와 같다)
                if (strategy.key != "memory") {
                    repeat(rounds) {
                        result.storeCrash += crashRound(
                            app,
                            crash = { if (redis != null) redis.kill() else postgres.kill() },
                            recover = {
                                if (redis != null) redis.start() else postgres.start()
                                app
                            },
                        )
                    }
                }
            } finally {
                app.close()
                redis?.close()
            }
            result
        }

        report.appendLine("> 환경: ${postgres.description}, Redis 7, 애플리케이션은 별도 JVM. 음성 청크 1개 = 1초 = 32,000 bytes.\n")
        report.appendLine("## 1. ACK 지연 (1명이 300청크를 하나씩 보내고 ACK를 기다림, 로컬 네트워크)\n")
        report.appendLine("| 저장소 | p50 | p95 | p99 | 청크(음성 1초)당 사용량 |")
        report.appendLine("| --- | ---: | ---: | ---: | ---: |")
        results.forEach { r ->
            val unit = if (r.strategy.redisArgs != null) {
                "RAM"
            } else if (r.strategy.key == "postgres") {
                "디스크"
            } else {
                "JVM 힙(측정 안 함)"
            }
            val usage = if (r.strategy.key == "memory") "≈ 32,000 bytes (힙)" else "${"%,d".format(r.bytesPerChunk)} bytes ($unit)"
            report.appendLine(
                "| ${r.strategy.label} | ${"%.1f".format(p(r.latencies, 50))}ms | ${"%.1f".format(p(r.latencies, 95))}ms | " +
                    "${"%.1f".format(p(r.latencies, 99))}ms | $usage |",
            )
        }

        fun table(title: String, pick: (Result) -> List<Round>) {
            report.appendLine("\n## $title\n")
            report.appendLine("| 저장소 | ACK 받은 청크 | 그중 사라진 청크 | 유실률 | 재시작 후 요청 완료 |")
            report.appendLine("| --- | ---: | ---: | ---: | ---: |")
            results.filter { pick(it).isNotEmpty() }.forEach { r ->
                val rs = pick(r)
                val acked = rs.sumOf { it.acked }
                val lost = rs.sumOf { it.ackedLost }
                report.appendLine(
                    "| ${r.strategy.label} | $acked | $lost | ${percent(lost, acked)} | ${rs.sumOf { it.completed }} / ${rs.size * users} |",
                )
            }
        }
        table("2. 애플리케이션 kill -9 (${rounds}회 × 동시 ${users}명, 요청당 ${chunksPerRequest}청크)", { it.appCrash })
        table("3. 저장소 kill -9 (${rounds}회 × 동시 ${users}명, 애플리케이션은 계속 실행)", { it.storeCrash })
        report.appendLine()
        report.appendLine("- 사라진 청크 = 클라이언트가 ACK를 받고 버렸는데 복구 후 저장소에 없는 청크. 클라이언트는 다시 보낼 수 없으므로 그 요청은 처음부터 다시 해야 한다.")
        report.appendLine("- kill -9는 프로세스만 죽인다. OS가 이미 받은 쓰기(페이지 캐시)는 남으므로, 정전·커널 패닉 때의 손실은 이 표보다 클 수 있다 (AOF everysec는 최대 1초).\n")

        val postgresResult = results.single { it.strategy.key == "postgres" }
        assertEquals(0, postgresResult.appCrash.sumOf { it.ackedLost } + postgresResult.storeCrash.sumOf { it.ackedLost }, "PostgreSQL에서 ACK한 청크가 사라짐")
        assertTrue(postgresResult.appCrash.all { it.completed == users } && postgresResult.storeCrash.all { it.completed == users }, "PostgreSQL 복구 후 요청을 완료하지 못함")
    }

    @Test
    fun `2 Redis를 캐시처럼 메모리 한도와 LRU로 쓰면 ACK한 청크가 밀려난다`() {
        val redis = TestRedis(listOf("--appendonly", "yes", "--maxmemory", "8mb", "--maxmemory-policy", "allkeys-lru", "--save", ""))
        redis.start()
        val outcomes = listOf(
            "Redis (maxmemory 8MB, allkeys-lru)" to startServerProcess("redis-lru", extraArgs(strategies[2]), redis.port),
            "PostgreSQL (현재)" to startServerProcess("postgres-lru", extraArgs(strategies.last())),
        ).map { (label, app) ->
            try {
                // 동시 10명이 30초씩 말한 분량 (약 9.6MB)을 모두 ACK 받은 뒤 COMMIT
                val ids = List(users) { UUID.randomUUID() }
                val acked = ids.associateWith { id ->
                    val client = Client(app.port)
                    (1..chunksPerRequest).filter { sequence -> sendAndAwait(client, chunk(id, sequence)).isAck() }.toSet().also { client.cut() }
                }
                val (completed, lost) = verify(app, acked)
                Triple(label, acked.values.sumOf { it.size }, completed to lost)
            } finally {
                app.close()
            }
        }
        redis.close()

        report.appendLine("## 4. Redis를 캐시처럼 쓸 때 (maxmemory + LRU, 동시 ${users}명 × ${chunksPerRequest}초)\n")
        report.appendLine("| 저장소 | ACK 받은 청크 | 그중 사라진 청크 | 요청 완료 |")
        report.appendLine("| --- | ---: | ---: | ---: |")
        outcomes.forEach { (label, acked, result) ->
            report.appendLine("| $label | $acked | ${result.second} (${percent(result.second, acked)}) | ${result.first} / $users |")
        }
        report.appendLine("\n- 장애가 없어도 메모리가 차면 Redis가 오래된 키를 지운다. 오류 없이 ACK까지 보낸 데이터가 조용히 사라진다.\n")
        assertEquals(0, outcomes.last().third.second, "PostgreSQL에서 ACK한 청크가 사라짐")
    }

    /**
     * 동시 [users]명이 보내는 도중 [crash]를 주입하고 [recover] 뒤 결과를 잰다.
     * 복구 후 클라이언트는 ACK 못 받은 청크만 다시 보내고 COMMIT 한다 (ACK 받은 청크는 이미 버렸다).
     */
    private fun crashRound(app: AppProcess, crash: () -> Unit, recover: () -> AppProcess): Round {
        val ids = List(users) { UUID.randomUUID() }
        val clients = ids.map { Client(app.port) }
        val senders = ids.mapIndexed { index, id ->
            thread {
                for (sequence in 1..chunksPerRequest) {
                    if (!clients[index].trySend(chunk(id, sequence), timeoutSeconds = 3)) break
                    Thread.sleep(20) // 실제 1초 간격을 압축
                }
            }
        }
        Thread.sleep(random.nextLong(100, 500))
        crash()
        senders.forEach { it.join() }
        Thread.sleep(1_500) // 장애 중이던 요청의 응답(타임아웃 1초)을 마저 받는다
        val acked = ids.zip(clients).associate { (id, client) ->
            val replies = client.drainReplies()
            client.cut()
            id to replies.filter { it.isAck() }.map { it.path("data").path("acknowledgedSequence").intValue() }.toSet()
        }
        val recovered = recover()
        val (completed, lost) = verify(recovered, acked)
        return Round(acked.values.sumOf { it.size }, lost, completed)
    }

    /** ACK 못 받은 청크만 다시 보내고 COMMIT. 그다음 ACK 받았던 청크를 보내 저장소에 남아 있었는지(duplicate) 확인한다. */
    private fun verify(app: AppProcess, acked: Map<UUID, Set<Int>>): Pair<Int, Int> {
        var completed = 0
        var lost = 0
        acked.forEach { (id, ackedSequences) ->
            val client = Client(app.port)
            (1..chunksPerRequest).filterNot { it in ackedSequences }.forEach { sendUntilAck(client, chunk(id, it)) }
            if (sendUntilAck(client, commit(id), commit = true).path("data").path("status").asString() == "PROCESSING") completed++
            lost += ackedSequences.count { !sendUntilAck(client, chunk(id, it)).path("data").path("duplicate").booleanValue() }
            client.cut()
        }
        return completed to lost
    }

    private fun JsonNode.isAck() = path("type").asString() == "ACK"

    private fun sendAndAwait(client: Client, json: String): JsonNode {
        client.send(json)
        return checkNotNull(client.awaitReply(15_000) { true }) { "응답 없음" }
    }

    /** 저장소가 막 재시작돼 STORAGE_UNAVAILABLE이면 최대 30초 동안 다시 보낸다. COMMIT의 SEQUENCE_GAP은 그대로 돌려준다. */
    private fun sendUntilAck(client: Client, json: String, commit: Boolean = false): JsonNode {
        val deadline = System.currentTimeMillis() + 30_000
        while (true) {
            val reply = sendAndAwait(client, json)
            val retry = reply.path("error").path("code").asString() == "STORAGE_UNAVAILABLE"
            if (!retry || System.currentTimeMillis() > deadline) return reply.also { if (!commit) check(it.isAck()) { "ACK 아님: $it" } }
            Thread.sleep(300)
        }
    }
}
