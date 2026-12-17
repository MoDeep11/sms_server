package modeep.backend.translation

import io.grpc.Status
import io.micrometer.core.instrument.simple.SimpleMeterRegistry
import io.mockk.every
import io.mockk.mockk
import io.mockk.verify
import io.mockk.verifyOrder
import modeep.backend.shared.TranslationMode
import modeep.backend.shared.TranslationStatus
import modeep.backend.translation.ai.AiResult
import modeep.backend.translation.ai.AiTranslationClient
import modeep.backend.translation.metrics.AI_DURATION_METRIC
import modeep.backend.translation.metrics.AI_RESULTS_METRIC
import modeep.backend.translation.metrics.AI_STREAM_ERRORS_METRIC
import modeep.backend.translation.protocol.request.AudioChunk
import modeep.backend.translation.protocol.request.AudioInput
import modeep.backend.translation.protocol.request.CommitCommand
import modeep.backend.translation.protocol.request.CommitInput
import modeep.backend.translation.protocol.request.MediaChunk
import modeep.backend.translation.protocol.response.AckData
import modeep.backend.translation.protocol.response.FallbackData
import modeep.backend.translation.protocol.response.FinalData
import modeep.backend.translation.protocol.response.TranslationResponse
import modeep.backend.translation.transport.TranslationSessionSender
import org.junit.jupiter.api.Test
import org.springframework.dao.DataAccessResourceFailureException
import org.springframework.data.redis.RedisConnectionFailureException
import org.springframework.messaging.support.MessageBuilder
import org.springframework.web.socket.CloseStatus
import org.springframework.web.socket.messaging.SessionDisconnectEvent
import java.time.Instant
import java.util.*
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue

class TranslationAiBridgeTests {
    private val requestId = UUID.fromString(REQUEST_ID)
    private val callbacks = mutableListOf<(AiResult) -> Unit>()
    private val sentChunks = mutableListOf<Int>()
    private val pushed = mutableListOf<Pair<String, TranslationResponse>>()
    private val client = mockk<AiTranslationClient>(relaxed = true) {
        every { open(any(), any(), any(), any()) } answers {
            callbacks += arg<(AiResult) -> Unit>(3)
            true
        }
        every { send(any()) } answers {
            sentChunks += firstArg<MediaChunk>().sequence
            true
        }
        every { commit(any()) } returns true
    }
    private val sender = mockk<TranslationSessionSender> { every { send(any(), any()) } answers { pushed += firstArg<String>() to secondArg<TranslationResponse>() } }
    private val stored = mutableMapOf<UUID, ByteArray>()
    private val speech = mockk<SynthesizedSpeechStore> {
        every { save(any(), any()) } answers {
            stored[firstArg()] = secondArg()
            "https://api.example.com/api/v1/translations/${firstArg<UUID>()}/speech"
        }
    }

    /** DB에 저장된 청크. [store]가 저장한 뒤 브리지에 알린다(TranslationService와 같은 순서). */
    private val db = sortedMapOf<Int, MediaChunk>()
    private val storedChunks = mockk<StoredChunkReader> {
        every { read(any(), any(), any()) } answers { db.tailMap(thirdArg<Int>()).values.toList() }
    }
    private val meters = SimpleMeterRegistry()
    private val bridge = TranslationAiBridge(client, sender, speech, storedChunks, meters)
    private val ack = TranslationResponse("ACK", requestId, data = AckData(TranslationStatus.PROCESSING, 3, duplicate = false))

    @Test
    fun `첫 청크에서 스트림을 열고 순서가 어긋나 저장된 청크는 앞 번호가 채워진 뒤 순서대로 넘긴다`() {
        store(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, audio(1))
        store(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, audio(3))
        store(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, audio(2))
        store(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, audio(2))

        verify(exactly = 1) { client.open(SESSION_ID, requestId, TranslationMode.SPEECH_TO_TEXT, any()) }
        assertEquals(listOf(1, 2, 3), sentChunks)
    }

    @Test
    fun `COMMIT은 ACK를 먼저 보낸 뒤 AI에 넘긴다`() {
        (1..3).forEach { store(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, audio(it)) }

        assertNull(bridge.committed(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, commit(3), ack))

        verifyOrder {
            sender.send(SESSION_ID, ack)
            client.commit(match { it.input.lastSequence == 3 })
        }
        assertSame(ack, bridge.committed(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, commit(3), ack))
        verify(exactly = 1) { client.commit(any()) }
    }

    @Test
    fun `AI로 보낸 청크가 저장된 청크와 맞지 않으면 commit 대신 오류를 돌려준다`() {
        store(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, audio(1))

        assertEquals("MODEL_UNAVAILABLE", bridge.committed(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, commit(3), ack)?.error?.code)
        assertEquals("MODEL_UNAVAILABLE", bridge.committed(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, commit(3).copy(requestId = UUID.randomUUID()), ack)?.error?.code)
        verify(exactly = 0) { client.commit(any()) }
        // 열어 둔 스트림이 AI 동시 스트림 자리를 차지하지 않도록 닫는다.
        verify { client.cancel(requestId) }
    }

    @Test
    fun `최종 결과는 FINAL로 보내고 합성 음성은 임시 URL로 바꾼다`() {
        store(SESSION_ID, TranslationMode.SIGN_TO_SPEECH, audio(1))

        callbacks.last()(AiResult.Final(requestId, "안녕하세요", null, AiResult.Speech(byteArrayOf(1, 2), 900), 120))

        val final = pushed.single().second
        assertEquals("FINAL", final.type)
        val data = assertIs<FinalData>(final.data)
        assertEquals(TranslationMode.SIGN_TO_SPEECH, data.mode)
        assertNull(data.result.confidence)
        assertEquals("https://api.example.com/api/v1/translations/$requestId/speech", data.result.speech!!.audioUrl)
        assertEquals("WAV", data.result.speech.encoding)
        assertTrue(stored[requestId]!!.contentEquals(byteArrayOf(1, 2)))
    }

    @Test
    fun `합성 음성을 저장하지 못하면 재시도 가능한 저장 오류를 보낸다`() {
        every { speech.save(any(), any()) } throws RedisConnectionFailureException("redis down")
        store(SESSION_ID, TranslationMode.SIGN_TO_SPEECH, audio(1))

        callbacks.last()(AiResult.Final(requestId, "안녕하세요", 0.9, AiResult.Speech(byteArrayOf(1), 900), 120))

        val error = pushed.single().second
        assertEquals("STORAGE_UNAVAILABLE", error.error?.code)
        assertTrue(error.error!!.retryable)
    }

    @Test
    fun `fallback과 AI 오류를 FE 응답으로 바꾼다`() {
        fun pushedFor(result: AiResult): TranslationResponse {
            pushed.clear()
            val bridge = TranslationAiBridge(client, sender, speech, storedChunks)
            store(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, audio(1))
            callbacks.last()(result)
            return pushed.single().second
        }

        val fallback = pushedFor(AiResult.Fallback(requestId, "POOR_INPUT_QUALITY", null, "다시 시도해 주세요.", true))
        assertEquals("FALLBACK", fallback.type)
        assertEquals("POOR_INPUT_QUALITY", assertIs<FallbackData>(fallback.data).result.reason)

        assertEquals("MODE_INPUT_MISMATCH", pushedFor(AiResult.Error(requestId, "MODE_INPUT_MISMATCH", "x", false)).error?.code)
        assertEquals("INTERNAL_ERROR", pushedFor(AiResult.Error(requestId, "INVALID_MESSAGE", "x", true)).error?.code)
        assertEquals("MODEL_UNAVAILABLE", pushedFor(AiResult.Failed(requestId, Status.Code.UNAVAILABLE, null)).error?.code)
        assertEquals("PROCESSING_TIMEOUT", pushedFor(AiResult.TimedOut(requestId)).error?.code)
    }

    @Test
    fun `재시도할 수 없는 오류가 나온 요청은 더 넘기지 않고 COMMIT에 그 오류를 다시 돌려준다`() {
        store(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, audio(1))
        callbacks.last()(AiResult.Error(requestId, "INVALID_MEDIA", "x", false))

        store(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, audio(2))

        assertEquals(listOf(1), sentChunks)
        verify(exactly = 1) { client.open(any(), any(), any(), any()) }
        val error = bridge.committed(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, commit(2), ack)
        assertEquals("INVALID_MEDIA", error?.error?.code)
        verify(exactly = 0) { client.commit(any()) }
    }

    @Test
    fun `재연결 뒤 같은 requestId로 이어 보내면 새 스트림에 DB의 청크부터 다시 보내고 commit한다`() {
        (1..2).forEach { store(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, audio(it)) }
        disconnect(SESSION_ID)
        verify { client.cancel(requestId) }

        store(OTHER_SESSION_ID, TranslationMode.SPEECH_TO_TEXT, audio(3))

        verify(exactly = 1) { client.open(OTHER_SESSION_ID, requestId, TranslationMode.SPEECH_TO_TEXT, any()) }
        assertEquals(listOf(1, 2, 1, 2, 3), sentChunks)
        assertNull(bridge.committed(OTHER_SESSION_ID, TranslationMode.SPEECH_TO_TEXT, commit(3), ack))
        verify(exactly = 1) { client.commit(any()) }

        callbacks.last()(AiResult.Final(requestId, "안녕하세요", 0.9, null, 120))
        assertEquals(listOf(OTHER_SESSION_ID to "ACK", OTHER_SESSION_ID to "FINAL"), pushed.map { it.first to it.second.type })
    }

    @Test
    fun `재연결 뒤 모든 청크가 ACK된 상태에서 COMMIT만 보내도 DB의 청크로 처리한다`() {
        (1..3).forEach { store(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, audio(it)) }
        disconnect(SESSION_ID)

        assertNull(bridge.committed(OTHER_SESSION_ID, TranslationMode.SPEECH_TO_TEXT, commit(3), ack))

        assertEquals(listOf(1, 2, 3, 1, 2, 3), sentChunks)
        verifyOrder {
            client.open(OTHER_SESSION_ID, requestId, TranslationMode.SPEECH_TO_TEXT, any())
            sender.send(OTHER_SESSION_ID, ack)
            client.commit(match { it.input.lastSequence == 3 })
        }
    }

    @Test
    fun `끊긴 세션의 종료 이벤트보다 재연결이 먼저 와도 앞 스트림을 닫고 새 세션으로 처리한다`() {
        (1..2).forEach { store(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, audio(it)) }
        val stale = callbacks.last()

        store(OTHER_SESSION_ID, TranslationMode.SPEECH_TO_TEXT, audio(3))
        disconnect(SESSION_ID)
        stale(AiResult.TimedOut(requestId))

        verify(exactly = 1) { client.cancel(requestId) }
        assertNull(bridge.committed(OTHER_SESSION_ID, TranslationMode.SPEECH_TO_TEXT, commit(3), ack))
        assertEquals(listOf(OTHER_SESSION_ID to "ACK"), pushed.map { it.first to it.second.type })
    }

    @Test
    fun `재시도할 수 있는 오류 뒤 같은 requestId로 COMMIT하면 새 스트림으로 다시 처리한다`() {
        (1..3).forEach { store(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, audio(it)) }
        assertNull(bridge.committed(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, commit(3), ack))
        val first = callbacks.last()
        first(AiResult.Failed(requestId, Status.Code.UNAVAILABLE, "ai down"))
        assertEquals("MODEL_UNAVAILABLE", pushed.last().second.error?.code)

        assertNull(bridge.committed(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, commit(3), ack))

        verify(exactly = 2) { client.open(SESSION_ID, requestId, TranslationMode.SPEECH_TO_TEXT, any()) }
        verify(exactly = 2) { client.commit(any()) }
        assertEquals(listOf(1, 2, 3, 1, 2, 3), sentChunks)

        first(AiResult.Final(requestId, "늦은 결과", 0.9, null, 120))
        callbacks.last()(AiResult.Final(requestId, "안녕하세요", 0.9, null, 120))
        assertEquals(listOf("ACK", "ERROR", "ACK", "FINAL"), pushed.map { it.second.type })
        assertEquals("안녕하세요", assertIs<FinalData>(pushed.last().second.data).result.text)
    }

    @Test
    fun `FINAL이나 FALLBACK이 나간 요청의 COMMIT에는 ACK만 돌려주고 다시 처리하지 않는다`() {
        (1..3).forEach { store(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, audio(it)) }
        assertNull(bridge.committed(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, commit(3), ack))
        callbacks.last()(AiResult.Fallback(requestId, "POOR_INPUT_QUALITY", null, "다시 시도해 주세요.", true))

        assertSame(ack, bridge.committed(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, commit(3), ack))

        verify(exactly = 1) { client.open(any(), any(), any(), any()) }
        verify(exactly = 1) { client.commit(any()) }
    }

    @Test
    fun `COMMIT 때 저장된 청크를 읽지 못하면 스트림을 닫고 재시도 가능한 저장 오류를 돌려준다`() {
        (1..3).forEach { db[it] = audio(it) }
        every { storedChunks.read(any(), any(), any()) } throws DataAccessResourceFailureException("db down")

        assertEquals("STORAGE_UNAVAILABLE", bridge.committed(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, commit(3), ack)?.error?.code)

        verify { client.cancel(requestId) }
        verify(exactly = 0) { client.commit(any()) }
    }

    @Test
    fun `스트림을 여는 중 예외가 나면 오류 결과로 알린다`() {
        every { client.open(any(), any(), any(), any()) } throws IllegalStateException("channel shutdown")

        store(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, audio(1))

        assertEquals("MODEL_UNAVAILABLE", pushed.single().second.error?.code)
        assertEquals(emptyList(), sentChunks)
    }

    @Test
    fun `세션이 끊기면 진행 중인 AI 호출을 취소한다`() {
        store(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, audio(1))

        disconnect(SESSION_ID)

        verify { client.cancel(requestId) }
    }

    @Test
    fun `COMMIT 뒤 나온 결과는 결과 수와 처리 시간을 기록한다`() {
        (1..3).forEach { store(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, audio(it)) }
        bridge.committed(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, commit(3), ack)

        callbacks.last()(AiResult.Final(requestId, "안녕하세요", 0.9, null, 120))

        val results = meters.get(AI_RESULTS_METRIC).tags("mode", "SPEECH_TO_TEXT", "outcome", "final", "code", "none").counter()
        assertEquals(1.0, results.count())
        assertEquals(1L, meters.get(AI_DURATION_METRIC).tags("mode", "SPEECH_TO_TEXT", "outcome", "final").timer().count())
    }

    @Test
    fun `COMMIT 전에 끝난 결과는 처리 시간 없이 원래 코드로 결과 수만 기록한다`() {
        store(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, audio(1))

        callbacks.last()(AiResult.Failed(requestId, Status.Code.UNAVAILABLE, "ai down"))

        assertEquals(1.0, meters.get(AI_RESULTS_METRIC).tags("outcome", "failed", "code", "UNAVAILABLE").counter().count())
        assertNull(meters.find(AI_DURATION_METRIC).timer())
    }

    @Test
    fun `AI 오류와 fallback은 FE용 코드가 아니라 AI가 보낸 코드로 기록한다`() {
        store(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, audio(1))
        callbacks.last()(AiResult.Error(requestId, "INVALID_MESSAGE", "x", true))
        bridge.committed(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, commit(1), ack)
        callbacks.last()(AiResult.Fallback(requestId, "LOW_CONFIDENCE", 0.2, "다시 시도해 주세요.", true))

        assertEquals(1.0, meters.get(AI_RESULTS_METRIC).tags("outcome", "error", "code", "INVALID_MESSAGE").counter().count())
        assertEquals(1.0, meters.get(AI_RESULTS_METRIC).tags("outcome", "fallback", "code", "LOW_CONFIDENCE").counter().count())
    }

    @Test
    fun `스트림을 열지 못하거나 저장된 청크와 맞지 않으면 스트림 오류를 기록한다`() {
        store(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, audio(1))
        bridge.committed(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, commit(3), ack)
        every { client.open(any(), any(), any(), any()) } returns false
        bridge.committed(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, commit(3), ack)

        assertEquals(1.0, meters.get(AI_STREAM_ERRORS_METRIC).tags("reason", "sequence_mismatch").counter().count())
        assertEquals(1.0, meters.get(AI_STREAM_ERRORS_METRIC).tags("reason", "open_failed").counter().count())
    }

    private fun store(sessionId: String, mode: TranslationMode, chunk: MediaChunk) {
        val duplicate = db.putIfAbsent(chunk.sequence, chunk) != null
        if (!duplicate) bridge.chunkStored(sessionId, mode, chunk)
    }

    private fun disconnect(sessionId: String) = bridge.sessionClosed(SessionDisconnectEvent(this, MessageBuilder.withPayload(ByteArray(0)).build(), sessionId, CloseStatus.NORMAL))

    private fun audio(sequence: Int) = AudioChunk(
        requestId = requestId,
        timestamp = Instant.parse("2026-09-06T12:05:01.000Z"),
        sequence = sequence,
        input = AudioInput(Instant.parse("2026-09-06T12:05:00.000Z"), "PCM_S16LE", 16000, 1, 1000, "AAA="),
    )

    private fun commit(lastSequence: Int) = CommitCommand(requestId, Instant.parse("2026-09-06T12:05:03.200Z"), CommitInput(lastSequence, "USER_FINISHED"))

    private companion object {
        const val OTHER_SESSION_ID = "reconnected-session"
    }
}
