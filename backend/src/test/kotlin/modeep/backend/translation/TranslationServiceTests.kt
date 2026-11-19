package modeep.backend.translation

import io.mockk.every
import io.mockk.mockk
import io.mockk.verify
import modeep.backend.shared.ChunkSaveResult
import modeep.backend.shared.TranslationMode
import modeep.backend.shared.TranslationStatus
import modeep.backend.sign.SignFrameService
import modeep.backend.speech.SpeechAudioService
import modeep.backend.translation.protocol.TranslationCommandDecoder
import modeep.backend.translation.protocol.TranslationProtocolException
import modeep.backend.translation.protocol.request.AudioChunk
import modeep.backend.translation.protocol.request.CommitCommand
import modeep.backend.translation.protocol.request.VideoChunk
import modeep.backend.translation.protocol.response.AckData
import modeep.backend.translation.protocol.response.FinalData
import modeep.backend.translation.protocol.response.PartialData
import org.junit.jupiter.api.Test
import org.springframework.dao.QueryTimeoutException
import tools.jackson.databind.json.JsonMapper
import java.awt.image.BufferedImage
import java.io.ByteArrayOutputStream
import java.util.*
import javax.imageio.ImageIO
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertNull

class TranslationServiceTests {
    private val speechAudio = mockk<SpeechAudioService>()
    private val decoder = TranslationCommandDecoder(JsonMapper.builder().build())
    private val signFrames = mockk<SignFrameService>()
    private val parser = TranslationService(decoder, speechAudio, signFrames)
    private val requestId = UUID.fromString(REQUEST_ID)

    private fun speech(json: String) = parser.receive(json, TranslationMode.SPEECH_TO_TEXT, SESSION_ID).single()

    @Test
    fun `저장에 성공하면 ACK, 이미 있던 청크면 duplicate ACK를 보낸다`() {
        every { speechAudio.save(any(), any()) } returnsMany listOf(
            ChunkSaveResult(false, 1),
            ChunkSaveResult(true, 1),
        )

        val first = speech(audioJson(1))
        val resent = speech(audioJson(1))

        assertEquals("ACK", first.type)
        assertEquals(AckData(TranslationStatus.RECEIVING, 1, duplicate = false), first.data)
        assertEquals(AckData(TranslationStatus.RECEIVING, 1, duplicate = true), resent.data)
    }

    @Test
    fun `ACK의 lastStoredSequence는 받은 순번이 아니라 빠짐없이 저장된 마지막 순번이다`() {
        every { speechAudio.save(any(), any()) } returns ChunkSaveResult(false, 1)

        val ack = assertIs<AckData>(speech(audioJson(3)).data)

        assertEquals(3, ack.acknowledgedSequence)
        assertEquals(1, ack.lastStoredSequence)
        assertEquals(2, ack.nextExpectedSequence)
    }

    @Test
    fun `저장에 실패하면 ACK 대신 재시도 가능한 오류를 보낸다`() {
        every { speechAudio.save(any(), any()) } throws QueryTimeoutException("db timeout")

        val response = speech(audioJson(1))

        assertEquals("STORAGE_UNAVAILABLE", response.error?.code)
        assertEquals(true, response.error?.retryable)
    }

    @Test
    fun `빠진 sequence가 있으면 COMMIT을 거절하고 없으면 처리 상태로 넘어간다`() {
        every { speechAudio.commit(requestId, 3) } returnsMany listOf(listOf(2), emptyList())

        assertEquals("SEQUENCE_GAP", speech(commitJson(3)).error?.code)
        assertEquals(AckData(TranslationStatus.PROCESSING, 3, duplicate = false), speech(commitJson(3)).data)
    }

    @Test
    fun `AI가 붙어 있으면 새로 저장된 청크만 넘기고 COMMIT 응답은 AI 연결이 정한다`() {
        val ai = mockk<TranslationAiBridge>(relaxed = true)
        val connected = TranslationService(decoder, speechAudio, signFrames, ai = ai)
        every { speechAudio.save(any(), any()) } returnsMany listOf(ChunkSaveResult(false, 1), ChunkSaveResult(true, 1))
        every { speechAudio.commit(requestId, 1) } returns emptyList()
        every { ai.committed(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, any(), any()) } returns null

        connected.receive(audioJson(1), TranslationMode.SPEECH_TO_TEXT, SESSION_ID)
        connected.receive(audioJson(1), TranslationMode.SPEECH_TO_TEXT, SESSION_ID)
        val commit = connected.receive(commitJson(1), TranslationMode.SPEECH_TO_TEXT, SESSION_ID)

        verify(exactly = 1) { ai.chunkStored(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, any()) }
        verify { ai.committed(SESSION_ID, TranslationMode.SPEECH_TO_TEXT, match { it.input.lastSequence == 1 }, match { it.type == "ACK" }) }
        assertEquals(emptyList(), commit)
    }

    @Test
    fun `저장에 실패한 청크와 누락이 있는 COMMIT은 AI로 넘기지 않는다`() {
        val ai = mockk<TranslationAiBridge>(relaxed = true)
        val connected = TranslationService(decoder, speechAudio, signFrames, ai = ai)
        every { speechAudio.save(any(), any()) } throws QueryTimeoutException("db timeout")
        every { speechAudio.commit(requestId, 2) } returns listOf(2)

        connected.receive(audioJson(1), TranslationMode.SPEECH_TO_TEXT, SESSION_ID)
        val gap = connected.receive(commitJson(2), TranslationMode.SPEECH_TO_TEXT, SESSION_ID).single()

        assertEquals("SEQUENCE_GAP", gap.error?.code)
        verify(exactly = 0) { ai.chunkStored(any(), any(), any()) }
        verify(exactly = 0) { ai.committed(any(), any(), any(), any()) }
    }

    @Test
    fun `수어 모드의 COMMIT은 수어 저장소만 확인한다`() {
        every { signFrames.commit(requestId, 1) } returns emptyList()

        val ack = parser.receive(commitJson(), TranslationMode.SIGN_TO_SPEECH, SESSION_ID).single()

        assertEquals(AckData(TranslationStatus.PROCESSING, 1, duplicate = false), ack.data)
        verify(exactly = 0) { speechAudio.commit(any(), any()) }
    }

    @Test
    fun `수어 프레임 묶음은 저장에 성공한 뒤 ACK, 실패하면 재시도 가능한 오류를 보낸다`() {
        every { signFrames.save(any()) } returns ChunkSaveResult(
            false,
            1,
        ) andThenThrows QueryTimeoutException("db timeout")

        val ack = parser.receive(videoJson(), TranslationMode.SIGN_TO_SPEECH, SESSION_ID).single()
        val failed = parser.receive(videoJson(), TranslationMode.SIGN_TO_SPEECH, SESSION_ID).single()

        assertEquals(AckData(TranslationStatus.RECEIVING, 1, duplicate = false), ack.data)
        assertEquals("STORAGE_UNAVAILABLE", failed.error?.code)
        verify { signFrames.save(match { it.frames.single().frameIndex == 1 && it.frames.single().jpeg.isNotEmpty() }) }
    }

    private fun videoJson(): String {
        val jpeg =
            ByteArrayOutputStream().also { ImageIO.write(BufferedImage(2, 2, BufferedImage.TYPE_INT_RGB), "jpeg", it) }
        val base64 = Base64.getEncoder().encodeToString(jpeg.toByteArray())
        return """{"type":"VIDEO_CHUNK","requestId":"$REQUEST_ID","sequence":1,
          "timestamp":"2026-09-06T12:00:01Z","input":{"encoding":"JPEG","width":2,
          "height":2,"fps":15,"frames":[{"frameIndex":1,"capturedAt":"2026-09-06T12:00:00Z",
          "contentBase64":"$base64"}]}}"""
    }

    @Test
    fun `invalid input returns error with request id`() {
        val error = parser.receive(audioJson(), TranslationMode.SIGN_TO_SPEECH, SESSION_ID).single()
        assertEquals("MODE_INPUT_MISMATCH", error.error?.code)
        assertEquals(REQUEST_ID, error.requestId.toString())
    }

    @Test
    fun `mock이 켜져 있으면 저장 없이 ACK와 PARTIAL, COMMIT 후 ACK와 FINAL을 보낸다`() {
        val mocked = TranslationService(decoder, speechAudio, signFrames, MockTranslationResponder())
        val mode = TranslationMode.SPEECH_TO_TEXT

        val chunk = mocked.receive(audioJson(2), mode, SESSION_ID)
        assertEquals(listOf("ACK", "PARTIAL"), chunk.map { it.type })
        assertEquals(AckData(TranslationStatus.RECEIVING, 2, duplicate = false), chunk[0].data)
        val partial = assertIs<PartialData>(chunk[1].data)
        assertEquals(2, partial.processedSequence)
        assertEquals("안녕하세요 오늘", partial.result.partialText)

        val commit = mocked.receive(commitJson(2), mode, SESSION_ID)
        assertEquals(listOf("ACK", "FINAL"), commit.map { it.type })
        assertEquals(AckData(TranslationStatus.PROCESSING, 2, duplicate = false), commit[0].data)
        val final = assertIs<FinalData>(commit[1].data)
        assertEquals("안녕하세요 오늘 날씨가 정말 좋네요.", final.result.text)
        assertNull(final.result.speech)
        assertEquals(setOf(REQUEST_ID), (chunk + commit).map { it.requestId.toString() }.toSet())

        verify(exactly = 0) { speechAudio.save(any(), any()) }
        verify(exactly = 0) { speechAudio.commit(any(), any()) }
    }

    @Test
    fun `mock은 순번이 문장 길이를 넘어도 전체 문장까지만 보내고, 수어 COMMIT에는 음성을 붙인다`() {
        val mocked = TranslationService(decoder, speechAudio, signFrames, MockTranslationResponder())

        val partial = assertIs<PartialData>(mocked.receive(audioJson(99), TranslationMode.SPEECH_TO_TEXT, SESSION_ID)[1].data)
        assertEquals("안녕하세요 오늘 날씨가 정말 좋네요", partial.result.partialText)

        val final = assertIs<FinalData>(mocked.receive(commitJson(), TranslationMode.SIGN_TO_SPEECH, SESSION_ID)[1].data)
        assertEquals("MP3", final.result.speech?.encoding)
        assertEquals("https://example.com/mock/audio/$REQUEST_ID.mp3", final.result.speech?.audioUrl)
    }

    @Test
    fun `mock이 켜져 있어도 잘못된 요청은 검증 오류를 보낸다`() {
        val mocked = TranslationService(decoder, speechAudio, signFrames, MockTranslationResponder())

        val error = mocked.receive(audioJson(), TranslationMode.SIGN_TO_SPEECH, SESSION_ID).single()
        assertEquals("MODE_INPUT_MISMATCH", error.error?.code)
    }

    @Test
    fun `audio and commit decode to typed DTOs`() {
        val audio = assertIs<AudioChunk>(decoder.decode(audioJson(), TranslationMode.SPEECH_TO_TEXT))
        assertEquals("ko-KR", audio.input.locale)
        assertEquals(1, audio.sequence)
        assertEquals(REQUEST_ID, audio.requestId.toString())
        assertIs<CommitCommand>(decoder.decode(commitJson(), TranslationMode.SPEECH_TO_TEXT))
    }

    @Test
    fun `video input decodes with defaults`() {
        val jpeg =
            ByteArrayOutputStream().also { ImageIO.write(BufferedImage(2, 2, BufferedImage.TYPE_INT_RGB), "jpeg", it) }
        val base64 = Base64.getEncoder().encodeToString(jpeg.toByteArray())
        val video = """{"type":"VIDEO_CHUNK","requestId":"$REQUEST_ID","sequence":1,
          "timestamp":"2026-09-06T12:00:01Z","input":{"encoding":"JPEG","width":2,
          "height":2,"fps":15,"frames":[{"frameIndex":1,"capturedAt":"2026-09-06T12:00:00Z",
          "contentBase64":"$base64"}]}}"""
        val command = assertIs<VideoChunk>(decoder.decode(video, TranslationMode.SIGN_TO_SPEECH))
        assertEquals(true, command.input.nonManualFeaturesEnabled)
        assertEquals(1, command.input.frames.size)
        listOf(video.replace(base64, "/9j/2Q=="), video.replace("\"width\":2", "\"width\":3")).forEach { invalid ->
            assertEquals(
                "INVALID_MEDIA",
                assertFailsWith<TranslationProtocolException> {
                    decoder.decode(invalid, TranslationMode.SIGN_TO_SPEECH)
                }.code,
            )
        }
    }

    @Test
    fun `malformed JSON invalid numbers timestamps and UUIDs are rejected`() {
        listOf(
            "{", "[]", "null", audioJson() + "{}",
            audioJson().replace("\"sequence\":1", "\"sequence\":1,\"sequence\":2"),
            audioJson().replace("\"sequence\":1", "\"sequence\":1.5"),
            audioJson().replace("\"sequence\":1", "\"sequence\":\"1\""),
            audioJson().replace("\"sequence\":1", "\"sequence\":2147483648"),
            audioJson(0),
            audioJson().replace(REQUEST_ID, "1-1-1-1-1"),
            audioJson().replace("2026-09-06T12:05:01.000Z", "yesterday"),
            audioJson().replace("\"channels\":1", "\"channels\":null"),
            commitJson().replace("USER_FINISHED", "UNKNOWN"),
        ).forEach { json ->
            val error =
                assertFailsWith<TranslationProtocolException> { decoder.decode(json, TranslationMode.SPEECH_TO_TEXT) }
            assertEquals("INVALID_MESSAGE", error.code)
        }
    }

    @Test
    fun `media mode and format errors retain request id`() {
        val cases = listOf(
            Triple(audioJson(), TranslationMode.SIGN_TO_SPEECH, "MODE_INPUT_MISMATCH"),
            Triple(audioJson().replace("PCM_S16LE", "MP3"), TranslationMode.SPEECH_TO_TEXT, "UNSUPPORTED_MEDIA_FORMAT"),
            Triple(audioJson().replace("AAA=", "%%%"), TranslationMode.SPEECH_TO_TEXT, "INVALID_MEDIA"),
            Triple(audioJson().replace("AAA=", "AA=="), TranslationMode.SPEECH_TO_TEXT, "INVALID_MEDIA"),
        )
        cases.forEach { (json, mode, code) ->
            val error = assertFailsWith<TranslationProtocolException> { decoder.decode(json, mode) }
            assertEquals(code, error.code)
            assertEquals(REQUEST_ID, error.requestId.toString())
        }
    }
}
