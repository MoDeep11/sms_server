package modeep.backend.support

import com.github.dockerjava.api.model.ExposedPort
import com.github.dockerjava.api.model.PortBinding
import com.github.dockerjava.api.model.Ports
import org.testcontainers.containers.GenericContainer
import org.testcontainers.postgresql.PostgreSQLContainer
import java.io.File
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.nio.file.Files
import java.nio.file.Path
import java.sql.DriverManager
import java.util.concurrent.TimeUnit

/*
 * 테스트가 띄우고, 강제 종료(kill -9)하고, 다시 띄우는 프로세스들.
 *
 * 기본은 Docker(Testcontainers)다. 재시작해도 같은 포트로 붙도록 호스트 포트를 고정한다.
 * 환경 변수 TEST_SERVICES=local 이면 Docker 없이 PATH의 postgres·redis-server를 직접 띄운다 (Linux 전용).
 */

private val useLocalBinaries = System.getenv("TEST_SERVICES") == "local"

fun freePort(): Int = ServerSocket(0).use { it.localPort }

private fun waitUntil(timeoutMs: Long, what: String, ready: () -> Boolean) {
    val deadline = System.currentTimeMillis() + timeoutMs
    while (System.currentTimeMillis() < deadline) {
        if (runCatching(ready).getOrDefault(false)) return
        Thread.sleep(100)
    }
    error("$what 준비 안 됨 (${timeoutMs}ms)")
}

private fun portOpen(port: Int) = runCatching { Socket().use { it.connect(InetSocketAddress("127.0.0.1", port), 200) } }.isSuccess

/** 강제 종료하고 다시 띄울 수 있는 저장소 프로세스. */
abstract class KillableService : AutoCloseable {
    val port: Int = freePort()

    /** 처음 띄우거나, [kill] 뒤에 같은 데이터·같은 포트로 다시 띄운다. */
    abstract fun start()

    /** SIGKILL. 정리할 기회를 주지 않는다 (정전·OOM kill과 같은 프로세스 입장). */
    abstract fun kill()

    protected fun waitClosed() = waitUntil(10_000, "포트 닫힘") { !portOpen(port) }
}

/** Docker 컨테이너를 고정 포트로 띄우고 docker kill(SIGKILL) / docker start 한다. */
private class DockerService<T : GenericContainer<*>>(
    val container: T,
    innerPort: Int,
    private val ready: () -> Boolean,
) : KillableService() {
    private var created = false

    init {
        container.withCreateContainerCmdModifier { cmd ->
            cmd.hostConfig!!.withPortBindings(PortBinding(Ports.Binding.bindIpAndPort("127.0.0.1", port), ExposedPort(innerPort)))
        }
    }

    override fun start() {
        if (!created) {
            container.start()
            created = true
        } else {
            container.dockerClient.startContainerCmd(container.containerId).exec()
        }
        waitUntil(60_000, container.dockerImageName, ready)
    }

    override fun kill() {
        container.dockerClient.killContainerCmd(container.containerId).withSignal("SIGKILL").exec()
        waitClosed()
    }

    override fun close() = container.stop()
}

/** PATH(또는 지정 경로)의 바이너리를 새 세션(setsid)으로 띄우고, 세션 전체를 kill -9 한다. */
private class LocalProcessService(
    private val command: () -> List<String>,
    private val logFile: File,
    private val ready: () -> Boolean,
) : KillableService() {
    private var process: Process? = null

    override fun start() {
        process = ProcessBuilder(listOf("setsid") + command())
            .redirectErrorStream(true)
            .redirectOutput(ProcessBuilder.Redirect.appendTo(logFile))
            .start()
        waitUntil(60_000, logFile.name) { process!!.isAlive && ready() }
    }

    override fun kill() {
        val pid = process?.pid() ?: return
        ProcessBuilder("kill", "-9", "--", "-$pid").start().waitFor()
        process!!.waitFor(10, TimeUnit.SECONDS)
        waitClosed()
    }

    override fun close() = runCatching { kill() }.let { }
}

/** 테스트용 PostgreSQL. 사용자/비밀번호는 test/test. */
class TestPostgres private constructor(private val delegate: (TestPostgres) -> KillableService) : AutoCloseable {
    val username = "test"
    val password = "test"
    private val service = delegate(this)
    val port get() = service.port
    val jdbcUrl get() = "jdbc:postgresql://127.0.0.1:$port/test"
    val description = if (useLocalBinaries) "로컬 PostgreSQL 16" else "Docker postgres:15"

    fun start() = service.start()
    fun kill() = service.kill()
    override fun close() = service.close()

    fun connect() = DriverManager.getConnection(jdbcUrl, username, password)

    companion object {
        fun create(): TestPostgres = TestPostgres { pg ->
            val ready = { pg.connect().use { it.isValid(1) } }
            if (useLocalBinaries) localPostgres(ready) else DockerService(PostgreSQLContainer("postgres:15"), 5432, ready)
        }

        private fun localPostgres(ready: () -> Boolean): KillableService {
            val bin = File("/usr/lib/postgresql").listFiles()!!.maxBy { it.name }.resolve("bin")
            val dir = Files.createTempDirectory("pg").toFile()
            val log = File(dir.parentFile, "${dir.name}.log")
            ProcessBuilder("chown", "postgres", dir.path).start().waitFor()
            val asPostgres = listOf("runuser", "-u", "postgres", "--")
            val init = ProcessBuilder(asPostgres + listOf("${bin}/initdb", "-D", dir.path, "-U", "test", "--auth=trust"))
                .redirectErrorStream(true).redirectOutput(ProcessBuilder.Redirect.appendTo(log)).start()
            check(init.waitFor() == 0) { "initdb 실패: $log" }
            File(dir, "postgresql.auto.conf").appendText("listen_addresses='127.0.0.1'\nunix_socket_directories='${dir.path}'\n")
            lateinit var service: LocalProcessService
            service = LocalProcessService({
                asPostgres + listOf("${bin}/postgres", "-D", dir.path, "-p", service.port.toString())
            }, log) {
                // 기본 DB 이름을 test로 맞춘다 (처음 한 번)
                DriverManager.getConnection("jdbc:postgresql://127.0.0.1:${service.port}/postgres", "test", "").use { c ->
                    val exists = c.createStatement().executeQuery("select 1 from pg_database where datname='test'").next()
                    if (!exists) c.createStatement().execute("create database test")
                }
                ready()
            }
            return service
        }
    }
}

/**
 * 테스트용 Redis. [args]는 redis-server 옵션 (예: "--appendonly", "yes").
 * 영속성 옵션을 바꿔 가며 같은 장애를 주입하려고 쓴다.
 */
class TestRedis(val args: List<String>) : AutoCloseable {
    private val service: KillableService = if (useLocalBinaries) {
        val dir = Files.createTempDirectory("redis").toFile()
        lateinit var local: LocalProcessService
        local = LocalProcessService({
            listOf("redis-server", "--port", local.port.toString(), "--bind", "127.0.0.1", "--dir", dir.path) + args
        }, File(dir.parentFile, "${dir.name}.log")) { ping() }
        local
    } else {
        DockerService(GenericContainer("redis:7-alpine").withCommand(*(listOf("redis-server") + args).toTypedArray()).withExposedPorts(6379), 6379) { ping() }
    }

    val port get() = service.port
    fun start() = service.start()
    fun kill() = service.kill()
    override fun close() = service.close()

    /** RESP로 명령 하나를 보내고 응답 전체(여러 줄일 수 있음)를 문자열로 돌려준다. */
    fun command(vararg parts: String): String = Socket("127.0.0.1", port).use { socket ->
        socket.soTimeout = 3_000
        val request = buildString {
            append("*${parts.size}\r\n")
            parts.forEach { append("$${it.toByteArray().size}\r\n$it\r\n") }
        }
        socket.getOutputStream().write(request.toByteArray())
        val input = socket.getInputStream()
        val first = generateSequence { input.read().takeIf { it >= 0 } }.takeWhile { it != '\n'.code }.map { it.toChar() }.joinToString("").trimEnd()
        if (first.startsWith("$")) {
            val length = first.drop(1).toInt()
            if (length < 0) "" else String(input.readNBytes(length + 2)).dropLast(2)
        } else {
            first
        }
    }

    private fun ping() = command("PING") == "+PONG"

    /** INFO memory의 used_memory (bytes). */
    fun usedMemory(): Long = command("INFO", "memory").lineSequence().first { it.startsWith("used_memory:") }.substringAfter(':').trim().toLong()
}

/**
 * 애플리케이션을 별도 JVM 프로세스로 띄운다. [kill]은 SIGKILL(Windows는 TerminateProcess)이라
 * graceful shutdown 없이 메모리에 있던 것이 그대로 사라진다 = 실제 서버 장애와 같다.
 */
class AppProcess(private val args: List<String>, private val logFile: Path) : AutoCloseable {
    val port: Int = freePort()
    private var process: Process? = null

    fun start(): AppProcess {
        val java = Path.of(System.getProperty("java.home"), "bin", "java").toString()
        process = ProcessBuilder(
            listOf(java, "-Xmx512m", "-cp", System.getProperty("java.class.path"), "modeep.backend.BackendApplicationKt", "--server.port=$port") + args,
        ).redirectErrorStream(true).redirectOutput(ProcessBuilder.Redirect.appendTo(logFile.toFile())).start()
        waitUntil(120_000, "애플리케이션($logFile)") {
            check(process!!.isAlive) { "애플리케이션이 죽음: $logFile" }
            portOpen(port)
        }
        return this
    }

    fun kill() {
        process?.destroyForcibly()?.waitFor(10, TimeUnit.SECONDS)
        waitUntil(10_000, "애플리케이션 포트 닫힘") { !portOpen(port) }
    }

    override fun close() {
        process?.destroyForcibly()?.waitFor(10, TimeUnit.SECONDS)
    }
}

/**
 * Docker가 없으면 실제 서버 테스트를 건너뛴다. TEST_SERVICES=local 이면 Docker 없이 실행한다.
 * ([RealServerTest]에 붙어 있어 하위 클래스 모두에 적용된다.)
 */
class RequiresTestServices : org.junit.jupiter.api.extension.ExecutionCondition {
    override fun evaluateExecutionCondition(context: org.junit.jupiter.api.extension.ExtensionContext) = when {
        useLocalBinaries -> org.junit.jupiter.api.extension.ConditionEvaluationResult.enabled("TEST_SERVICES=local")
        org.testcontainers.DockerClientFactory.instance().isDockerAvailable ->
            org.junit.jupiter.api.extension.ConditionEvaluationResult.enabled("Docker 사용 가능")
        else -> org.junit.jupiter.api.extension.ConditionEvaluationResult.disabled("Docker 없음 (TEST_SERVICES=local 로 로컬 바이너리 사용 가능)")
    }
}
