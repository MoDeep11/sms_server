package modeep.backend.translation.ai

import com.google.protobuf.ByteString
import io.grpc.ManagedChannel
import io.grpc.Server
import io.grpc.Status
import io.grpc.inprocess.InProcessChannelBuilder
import io.grpc.inprocess.InProcessServerBuilder
import io.grpc.stub.ServerCallStreamObserver
import io.grpc.stub.StreamObserver
import modeep.backend.shared.TranslationMode
import modeep.backend.translation.protocol.request.AudioChunk
import modeep.backend.translation.protocol.request.AudioInput
import modeep.backend.translation.protocol.request.CommitCommand
import modeep.backend.translation.protocol.request.CommitInput
import modeep.backend.translation.protocol.request.VideoChunk
import modeep.backend.translation.protocol.request.VideoFrame
import modeep.backend.translation.protocol.request.VideoInput
import modeep.contracts.ai.v1.AIServiceGrpc
import modeep.contracts.ai.v1.AudioEncoding
import modeep.contracts.ai.v1.CommitReason
import modeep.contracts.ai.v1.FinalResult
import modeep.contracts.ai.v1.SpeechEncoding
import modeep.contracts.ai.v1.SpeechOutput
import modeep.contracts.ai.v1.StreamRequest
import modeep.contracts.ai.v1.StreamResponse
import modeep.contracts.ai.v1.TranslationError
import org.junit.jupiter.api.AfterEach
import org.junit.jupiter.api.Test
import java.time.Duration
import java.time.Instant
import java.util.*
import java.util.concurrent.CountDownLatch
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertTrue
import modeep.contracts.ai.v1.TranslationMode as GrpcTranslationMode

class AiTranslationClientTests {
    private val requestId = UUID.fromString("550e8400-e29b-41d4-a716-446655440000")
    private val results = LinkedBlockingQueue<AiResult>()
    private val ai = FakeAiServer()
    private val serverName = InProcessServerBuilder.generateName()
    private val server: Server = InProcessServerBuilder.forName(serverName).directExecutor().addService(ai).build().start()
    private val channel: ManagedChannel = InProcessChannelBuilder.forName(serverName).directExecutor().build()

    private fun client(timeout: Duration = Duration.ofSeconds(5)) = AiTranslationClient(AIServiceGrpc.newStub(channel), timeout)

    @AfterEach
    fun tearDown() {
        channel.shutdownNow()
        server.shutdownNow()
    }

    @Test
    fun `음성 요청은 start, 청크, commit 순서로 보내고 half-close 뒤 최종 결과를 받는다`() {
        ai.respond = { _, halfClosed -> if (halfClosed) final(text = "안녕하세요", confidence = 0.95f) else null }
        val client = client()

        assertTrue(client.open("session-1", requestId, TranslationMode.SPEECH_TO_TEXT) { results.add(it) })
        assertTrue(client.send(audio(1)))
        assertTrue(client.send(audio(2)))
        assertTrue(client.commit(commit(2)))

        val result = assertIs<AiResult.Final>(results.poll(2, TimeUnit.SECONDS))
        assertEquals("안녕하세요", result.text)
        assertEquals(0.95, result.confidence)
        assertNull(result.speech)
        assertFalse(client.isOpen(requestId))

        val sent = ai.received
        assertEquals(listOf("START_REQUEST", "AUDIO_CHUNK", "AUDIO_CHUNK", "COMMIT"), sent.map { it.payloadCase.name })
        assertTrue(sent.all { it.sessionId == "session-1" && it.requestId == requestId.toString() })
        assertEquals(GrpcTranslationMode.TRANSLATION_MODE_SPEECH_TO_TEXT, sent[0].startRequest.mode)
        sent[1].audioChunk.let {
            assertEquals(1, it.sequence)
            assertEquals(AudioEncoding.AUDIO_ENCODING_PCM_S16LE, it.encoding)
            assertEquals(ByteString.copyFrom(byteArrayOf(0, 0)), it.audioData)
            assertEquals("2026-09-06T12:05:01Z", it.timestamp)
            assertEquals("ko-KR", it.locale)
            assertEquals("", it.domainContext)
        }
        assertEquals(2, sent[3].commit.lastSequence)
        assertEquals(CommitReason.COMMIT_REASON_USER_FINISHED, sent[3].commit.reason)
    }

    @Test
    fun `수어 요청은 JPEG 프레임을 보내고 합성 음성이 담긴 결과를 받는다`() {
        ai.respond = { _, halfClosed ->
            if (halfClosed) {
                final(text = "병원에 가고 싶습니다", confidence = null) {
                    speech = SpeechOutput.newBuilder()
                        .setEncoding(SpeechEncoding.SPEECH_ENCODING_WAV)
                        .setAudioData(ByteString.copyFromUtf8("RIFF"))
                        .setDurationMs(1200)
                        .build()
                }
            } else {
                null
            }
        }
        val client = client()

        client.open("session-1", requestId, TranslationMode.SIGN_TO_SPEECH) { results.add(it) }
        client.send(video(1, frameIndexes = listOf(1, 2, 3)))
        client.commit(commit(1))

        val result = assertIs<AiResult.Final>(results.poll(2, TimeUnit.SECONDS))
        assertNull(result.confidence)
        assertEquals("RIFF", result.speech!!.wav.decodeToString())
        assertEquals(1200, result.speech.durationMs)

        ai.received[1].videoChunk.let {
            assertEquals(listOf(1L, 2L, 3L), it.framesList.map { frame -> frame.frameIndex })
            assertEquals(ByteString.copyFrom(byteArrayOf(-1, -40)), it.framesList[0].jpegData)
            assertEquals(15, it.fps)
            assertTrue(it.nonManualFeaturesEnabled)
            assertEquals("병원", it.domainContext)
        }
    }

    @Test
    fun `AI가 commit 전에 오류로 끝내면 오류를 전달하고 더 보내지 않는다`() {
        ai.respond = { received, _ ->
            if (received.last().hasAudioChunk()) error("MODE_INPUT_MISMATCH", retryable = false) else null
        }
        val client = client()

        client.open("session-1", requestId, TranslationMode.SIGN_TO_SPEECH) { results.add(it) }
        client.send(audio(1))

        val result = assertIs<AiResult.Error>(results.poll(2, TimeUnit.SECONDS))
        assertEquals("MODE_INPUT_MISMATCH", result.code)
        assertFalse(result.retryable)
        assertFalse(client.send(audio(2)))
        assertFalse(client.commit(commit(2)))
    }

    @Test
    fun `commit 뒤 제한 시간 안에 응답이 없으면 RPC를 cancel하고 시간 초과를 전달한다`() {
        val client = client(timeout = Duration.ofMillis(100))

        client.open("session-1", requestId, TranslationMode.SPEECH_TO_TEXT) { results.add(it) }
        client.send(audio(1))
        client.commit(commit(1))

        assertIs<AiResult.TimedOut>(results.poll(2, TimeUnit.SECONDS))
        assertTrue(ai.cancelled.await(2, TimeUnit.SECONDS))
        assertNull(results.poll(200, TimeUnit.MILLISECONDS))
    }

    @Test
    fun `cancel하면 AI 호출을 취소하고 결과를 전달하지 않는다`() {
        val client = client()

        client.open("session-1", requestId, TranslationMode.SPEECH_TO_TEXT) { results.add(it) }
        client.send(audio(1))

        assertTrue(client.cancel(requestId))
        assertTrue(ai.cancelled.await(2, TimeUnit.SECONDS))
        assertFalse(client.send(audio(2)))
        assertNull(results.poll(200, TimeUnit.MILLISECONDS))
    }

    @Test
    fun `응답 없이 status 오류로 끝나면 status를 전달한다`() {
        ai.fail = Status.RESOURCE_EXHAUSTED
        val client = client()

        client.open("session-1", requestId, TranslationMode.SPEECH_TO_TEXT) { results.add(it) }

        val result = assertIs<AiResult.Failed>(results.poll(2, TimeUnit.SECONDS))
        assertEquals(Status.Code.RESOURCE_EXHAUSTED, result.status)
        assertTrue(result.retryable)
    }

    @Test
    fun `같은 requestId로 스트림을 두 번 열지 않는다`() {
        val client = client()

        assertTrue(client.open("session-1", requestId, TranslationMode.SPEECH_TO_TEXT) { results.add(it) })
        assertFalse(client.open("session-1", requestId, TranslationMode.SPEECH_TO_TEXT) { results.add(it) })
        assertEquals(1, ai.received.count { it.hasStartRequest() })
    }

    private fun audio(sequence: Int) = AudioChunk(
        requestId = requestId,
        timestamp = Instant.parse("2026-09-06T12:05:01.000Z"),
        sequence = sequence,
        input = AudioInput(
            capturedAt = Instant.parse("2026-09-06T12:05:00.000Z"),
            encoding = "PCM_S16LE",
            sampleRateHz = 16000,
            channels = 1,
            durationMs = 1000,
            contentBase64 = "AAA=",
        ),
    )

    private fun video(sequence: Int, frameIndexes: List<Int>) = VideoChunk(
        requestId = requestId,
        timestamp = Instant.parse("2026-09-06T12:00:00.200Z"),
        sequence = sequence,
        input = VideoInput(
            encoding = "JPEG",
            width = 640,
            height = 480,
            fps = 15,
            frames = frameIndexes.map { VideoFrame(it, Instant.parse("2026-09-06T12:00:00.000Z"), "/9g=") },
            domainContext = "병원",
        ),
    )

    private fun commit(lastSequence: Int) = CommitCommand(
        requestId = requestId,
        timestamp = Instant.parse("2026-09-06T12:05:03.200Z"),
        input = CommitInput(lastSequence = lastSequence, reason = "USER_FINISHED"),
    )

    private fun final(text: String, confidence: Float?, block: FinalResult.Builder.() -> Unit = {}): StreamResponse {
        val result = FinalResult.newBuilder().setText(text).setProcessingLatencyMs(120)
        confidence?.let { result.setConfidence(it) }
        result.block()
        return response().setFinalResult(result).build()
    }

    private fun error(code: String, retryable: Boolean): StreamResponse = response().setError(TranslationError.newBuilder().setCode(code).setMessage(code).setRetryable(retryable)).build()

    private fun response() = StreamResponse.newBuilder().setSessionId("session-1").setRequestId(requestId.toString())

    /**
     * `ai/src/app/orchestrator.py`처럼 요청을 받다가 응답 하나를 보내고 RPC를 끝내는 가짜 AI 서버.
     * [respond]는 (지금까지 받은 메시지, half-close 여부)를 보고 보낼 응답을 정하며, null이면 계속 받는다.
     */
    private class FakeAiServer : AIServiceGrpc.AIServiceImplBase() {
        val received = Collections.synchronizedList(mutableListOf<StreamRequest>())
        val cancelled = CountDownLatch(1)

        @Volatile var respond: (List<StreamRequest>, Boolean) -> StreamResponse? = { _, _ -> null }

        @Volatile var fail: Status? = null

        override fun translateStream(responseObserver: StreamObserver<StreamResponse>): StreamObserver<StreamRequest> {
            (responseObserver as ServerCallStreamObserver<StreamResponse>).setOnCancelHandler { cancelled.countDown() }
            var done = false

            fun reply(response: StreamResponse?) {
                if (done || response == null) return
                done = true
                responseObserver.onNext(response)
                responseObserver.onCompleted()
            }

            return object : StreamObserver<StreamRequest> {
                override fun onNext(request: StreamRequest) {
                    if (done) return
                    received.add(request)
                    fail?.let {
                        done = true
                        responseObserver.onError(it.asRuntimeException())
                        return
                    }
                    reply(respond(received.toList(), false))
                }

                override fun onError(t: Throwable) = Unit

                override fun onCompleted() = reply(respond(received.toList(), true))
            }
        }
    }
}
