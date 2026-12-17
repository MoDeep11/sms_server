package modeep.loadtest

import io.gatling.javaapi.core.ChainBuilder
import io.gatling.javaapi.core.CoreDsl.atOnceUsers
import io.gatling.javaapi.core.CoreDsl.details
import io.gatling.javaapi.core.CoreDsl.exec
import io.gatling.javaapi.core.CoreDsl.global
import io.gatling.javaapi.core.CoreDsl.incrementConcurrentUsers
import io.gatling.javaapi.core.CoreDsl.pace
import io.gatling.javaapi.core.CoreDsl.rampUsers
import io.gatling.javaapi.core.CoreDsl.regex
import io.gatling.javaapi.core.CoreDsl.scenario
import io.gatling.javaapi.core.PopulationBuilder
import io.gatling.javaapi.core.ScenarioBuilder
import io.gatling.javaapi.core.Session
import io.gatling.javaapi.core.Simulation
import io.gatling.javaapi.http.HttpDsl.http
import io.gatling.javaapi.http.HttpDsl.ws
import io.gatling.javaapi.http.WsFrameCheck
import java.time.Duration
import java.time.Instant
import java.util.*

/**
 * 번역 STOMP WebSocket(`/ws/v1/translations`) 부하 테스트.
 *
 * 가상 사용자 하나 = 실제 클라이언트 하나의 번역 요청 하나:
 * WebSocket 연결 → STOMP CONNECT → SUBSCRIBE → READY → 청크를 실제 간격으로 전송(청크마다 ACK 대기) → COMMIT → (결과) → DISCONNECT.
 *
 * 주요 지표는 `<mode> chunk ACK`의 응답 시간이다. 서버는 DB 커밋이 끝난 뒤 ACK를 보내므로(mock 모드 제외)
 * 이 값이 "청크 전송 → 영구 저장 확인" 지연이다. 청크 간격은 [pace]로 맞춘다. ACK가 간격보다 늦으면
 * 다음 청크가 밀리므로, ACK p95가 간격을 넘으면 서버가 실시간 입력을 따라가지 못한다는 뜻이다.
 *
 * 설정은 모두 `-Plt.<이름>=값`으로 바꾼다 (README 참고).
 */
class TranslationSimulation : Simulation() {
    private val baseUrl = prop("baseUrl", "http://localhost:8080")
    private val scenarios = prop("scenario", "both")
    private val profile = prop("profile", "ramp")
    private val users = prop("users", "10").toInt()
    private val rampSeconds = prop("rampSeconds", "10").toLong()
    private val speechChunks = prop("speechChunks", "30").toInt()
    private val signChunks = prop("signChunks", "150").toInt()
    private val framesPerChunk = prop("framesPerChunk", "3").toInt()
    private val fps = prop("fps", "15").toInt()
    private val ackTimeout = Duration.ofMillis(prop("ackTimeoutMs", "5000").toLong())
    private val resultTimeout = Duration.ofMillis(prop("resultTimeoutMs", "15000").toLong())

    /** COMMIT 뒤 기다릴 응답. NONE: ACK만(AI 끔), FINAL: mock 또는 AI 정상, ANY: FINAL·FALLBACK·ERROR 중 하나. */
    private val expectedResult = prop("result", "NONE").uppercase()
    private val p95Ms = prop("p95Ms", "1000").toInt()

    /** COMMIT → 결과(FINAL 등) p95 한도. AI mock 지연(기본 3초 ± 0.5초)을 감안한 값이다. */
    private val resultP95Ms = prop("resultP95Ms", "5000").toInt()
    private val maxFailedPercent = prop("maxFailedPercent", "1").toDouble()

    // stairs 프로필: 동시 사용자를 startUsers부터 stepUsers씩 levels번 늘린다.
    private val startUsers = prop("startUsers", "2").toInt()
    private val stepUsers = prop("stepUsers", "2").toInt()
    private val levels = prop("levels", "5").toInt()
    private val levelSeconds = prop("levelSeconds", "60").toLong()

    private val payloads = Payloads(
        width = prop("width", "640").toInt(),
        height = prop("height", "480").toInt(),
        jpegQuality = prop("jpegQuality", "0.75").toFloat(),
    )

    private val httpProtocol = http
        .baseUrl(baseUrl)
        .wsBaseUrl(baseUrl.replaceFirst("http", "ws"))
        .wsMaxReconnects(0)

    private val speech = translationScenario(
        mode = "SPEECH_TO_TEXT",
        chunkName = "speech chunk ACK",
        chunks = speechChunks,
        interval = Duration.ofMillis(Payloads.AUDIO_CHUNK_MS.toLong()),
    ) { session, sequence -> payloads.audioChunk(session.getString("requestId")!!, sequence, session.get("startedAt")!!) }

    private val sign = translationScenario(
        mode = "SIGN_TO_SPEECH",
        chunkName = "sign chunk ACK",
        chunks = signChunks,
        interval = Duration.ofMillis(1000L * framesPerChunk / fps),
    ) { session, sequence -> payloads.videoChunk(session.getString("requestId")!!, sequence, framesPerChunk, fps, session.get("startedAt")!!) }

    init {
        println(
            "[load-test] baseUrl=$baseUrl scenario=$scenarios profile=$profile users=$users result=$expectedResult " +
                "speech=${speechChunks}x1s sign=${signChunks}x${framesPerChunk}frames(${payloads.averageJpegBytes} B/JPEG)",
        )

        val selected = when (scenarios) {
            "speech" -> listOf(speech)
            "sign" -> listOf(sign)
            "both" -> listOf(speech, sign)
            else -> error("lt.scenario must be speech, sign or both: $scenarios")
        }
        val assertions = buildList {
            add(global().failedRequests().percent().lte(maxFailedPercent))
            if (scenarios != "sign") add(details("speech chunk ACK").responseTime().percentile(95.0).lt(p95Ms))
            if (scenarios != "speech") add(details("sign chunk ACK").responseTime().percentile(95.0).lt(p95Ms))
            if (expectedResult != "NONE") add(details("result").responseTime().percentile(95.0).lt(resultP95Ms))
        }

        setUp(selected.map(::inject))
            .protocols(httpProtocol)
            .assertions(assertions)
            .maxDuration(Duration.ofMinutes(prop("maxMinutes", "30").toLong()))
    }

    private fun inject(scenario: ScenarioBuilder): PopulationBuilder = when (profile) {
        // 열린 모델: users명이 rampSeconds 동안 차례로 들어와 요청 하나씩 끝내고 나간다.
        "ramp" -> scenario.injectOpen(if (rampSeconds == 0L) atOnceUsers(users) else rampUsers(users).during(rampSeconds))

        // 닫힌 모델: 동시 사용자 수를 계단식으로 올린다. 끝난 사용자 자리는 새 사용자가 채운다. 한계 인원 찾기용.
        "stairs" -> scenario.injectClosed(
            incrementConcurrentUsers(stepUsers)
                .times(levels)
                .eachLevelLasting(levelSeconds)
                .separatedByRampsLasting(rampSeconds)
                .startingFrom(startUsers),
        )

        else -> error("lt.profile must be ramp or stairs: $profile")
    }

    private fun translationScenario(
        mode: String,
        chunkName: String,
        chunks: Int,
        interval: Duration,
        chunkJson: (Session, Int) -> String,
    ): ScenarioBuilder {
        val sendChunks = exec { it.set("seq", it.getInt("i") + 1) }
            .exec(
                stompSend(chunkName, ackTimeout, ack(chunkName, "RECEIVING")) { session ->
                    Stomp.send(Stomp.TRANSLATION_DESTINATION, chunkJson(session, session.getInt("seq")))
                },
            )
            .exitHereIfFailed()

        // 결과까지 기다릴 때는 ACK 시간 제한이 아니라 결과 시간 제한을 쓴다(AI 처리 시간 + 대기열).
        val commitTimeout = if (expectedResult == "NONE") ackTimeout else resultTimeout
        val commit = exec { it.set("seq", chunks) }.exec(
            stompSend("commit ACK", commitTimeout, *commitChecks()) { session ->
                Stomp.send(Stomp.TRANSLATION_DESTINATION, payloads.commit(session.getString("requestId")!!, chunks))
            },
        )

        return scenario(mode)
            .exec { it.set("requestId", UUID.randomUUID().toString()).set("startedAt", Instant.now()) }
            .exec(ws("open").connect("/ws/v1/translations?mode=$mode").subprotocol("v12.stomp"))
            .exec(
                ws("STOMP CONNECT").sendText(Stomp.connect).await(ackTimeout).on(
                    ws.checkTextMessage("CONNECTED").check(regex("\\A(CONNECTED)")),
                ),
            )
            .exec(
                ws("SUBSCRIBE").sendText(Stomp.subscribe).await(ackTimeout).on(
                    ws.checkTextMessage("RECEIPT").check(regex("(?s)\\ARECEIPT\\n.*receipt-id:(subscribed)")),
                ),
            )
            .exec(
                ws("READY").sendText(Stomp.send(Stomp.READY_DESTINATION, "{}")).await(ackTimeout).on(
                    ws.checkTextMessage("READY")
                        .matching(regex(responseOrError("(?=.*\"type\":\"READY\")")))
                        .check(regex("\"type\":\"(READY)\"")),
                ),
            )
            .exitHereIfFailed()
            .repeat(chunks, "i").on(pace(interval).exec(sendChunks))
            .exec(commit)
            .exec(ws("DISCONNECT").sendText(Stomp.disconnect))
            .exec(ws("close").close())
    }

    private fun commitChecks(): Array<WsFrameCheck> {
        val ack = ack("commit ACK", "PROCESSING")
        val result = when (expectedResult) {
            "NONE" -> return arrayOf(ack)
            "FINAL" -> "FINAL"
            "ANY" -> "FINAL|FALLBACK|ERROR"
            else -> error("lt.result must be NONE, FINAL or ANY: $expectedResult")
        }
        // ACK를 받은 뒤 이어서 결과 메시지를 기다린다. 결과 지연은 COMMIT 전송부터 잰다.
        val final = ws.checkTextMessage("result")
            .matching(regex(responseOrError("(?=.*\"type\":\"(?:FINAL|FALLBACK|ERROR)\")")))
            .check(regex("\"type\":\"($result)\""))
        return arrayOf(ack, final)
    }

    /**
     * 현재 `seq` 청크(또는 COMMIT)의 ACK. 같은 연결의 ERROR가 먼저 오면 그 메시지로 바로 실패시킨다.
     * mock 모드의 PARTIAL처럼 조건에 맞지 않는 메시지는 건너뛴다.
     */
    private fun ack(name: String, status: String): WsFrameCheck = ws.checkTextMessage(name)
        .matching(
            regex { session ->
                responseOrError("(?=.*\"acknowledgedSequence\":${session.getInt("seq")}[,}])(?=.*\"status\":\"$status\")")
            },
        )
        .check(regex("\"type\":\"(ACK)\""), regex("\"duplicate\":(false)"))

    /** STOMP ERROR 프레임, 애플리케이션 ERROR 응답, 또는 [lookaheads]를 모두 만족하는 메시지에 맞는 정규식. */
    private fun responseOrError(lookaheads: String) = "(?s)\\A(?:ERROR\\n|(?=.*\"type\":\"ERROR\").|$lookaheads.)"

    /**
     * STOMP 프레임을 16KiB 조각으로 나눠 보낸다. 마지막 조각을 보낸 시각부터 [checks]를 기다리므로,
     * 응답 시간에는 앞 조각을 보내는 시간이 빠진다(로컬·LAN에서는 무시할 수준).
     */
    private fun stompSend(name: String, timeout: Duration, vararg checks: WsFrameCheck, frame: (Session) -> String): ChainBuilder = exec { session ->
        val parts = Stomp.split(frame(session))
        session.set("headParts", parts.dropLast(1)).set("lastPart", parts.last())
    }
        .foreach("#{headParts}", "part").on(exec(ws("$name (part)").sendText("#{part}")))
        .exec(ws(name).sendText("#{lastPart}").await(timeout).on(*checks))

    private fun prop(name: String, default: String): String = System.getProperty("lt.$name") ?: default
}
