package modeep.backend.shared.translation

import org.junit.jupiter.api.Test
import tools.jackson.databind.json.JsonMapper
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import java.awt.image.BufferedImage
import java.io.ByteArrayOutputStream
import java.util.Base64
import javax.imageio.ImageIO

internal const val REQUEST_ID = "550e8400-e29b-41d4-a716-446655440000"
internal fun audioJson(sequence: Int = 1) = """
    {"type":"AUDIO_CHUNK","requestId":"$REQUEST_ID","sequence":$sequence,
     "timestamp":"2026-09-06T12:05:01.000Z",
     "input":{"capturedAt":"2026-09-06T12:05:00.000Z","encoding":"PCM_S16LE",
       "sampleRateHz":16000,"channels":1,"durationMs":1000,"contentBase64":"AAA="}}
""".trimIndent()

internal fun commitJson() = """
    {"type":"COMMIT","requestId":"$REQUEST_ID","timestamp":"2026-09-06T12:05:03.200Z",
     "input":{"lastSequence":1,"reason":"USER_FINISHED"}}
""".trimIndent()

class TranslationServiceTests {
    private val parser = TranslationService(JsonMapper.builder().build())

    @Test
    fun `valid input produces no storage acknowledgement and invalid input returns error`() {
        assertEquals(null, parser.receive(audioJson(), TranslationMode.SPEECH_TO_TEXT))
        val error = parser.receive(audioJson(), TranslationMode.SIGN_TO_SPEECH)
        assertEquals("MODE_INPUT_MISMATCH", error?.error?.code)
        assertEquals(REQUEST_ID, error?.requestId.toString())
    }

    @Test
    fun `audio and commit decode to typed DTOs`() {
        val audio = assertIs<AudioChunk>(parser.decode(audioJson(), TranslationMode.SPEECH_TO_TEXT))
        assertEquals("ko-KR", audio.input.locale)
        assertEquals(1, audio.sequence)
        assertEquals(REQUEST_ID, audio.requestId.toString())
        assertIs<CommitCommand>(parser.decode(commitJson(), TranslationMode.SPEECH_TO_TEXT))
    }

    @Test
    fun `video input decodes with defaults`() {
        val jpeg = ByteArrayOutputStream().also { ImageIO.write(BufferedImage(2, 2, BufferedImage.TYPE_INT_RGB), "jpeg", it) }
        val base64 = Base64.getEncoder().encodeToString(jpeg.toByteArray())
        val video = """{"type":"VIDEO_CHUNK","requestId":"$REQUEST_ID","sequence":1,
          "timestamp":"2026-09-06T12:00:01Z","input":{"encoding":"JPEG","width":2,
          "height":2,"fps":15,"frames":[{"frameIndex":1,"capturedAt":"2026-09-06T12:00:00Z",
          "contentBase64":"$base64"}]}}"""
        val command = assertIs<VideoChunk>(parser.decode(video, TranslationMode.SIGN_TO_SPEECH))
        assertEquals(true, command.input.nonManualFeaturesEnabled)
        assertEquals(1, command.input.frames.size)
        listOf(video.replace(base64, "/9j/2Q=="), video.replace("\"width\":2", "\"width\":3")).forEach { invalid ->
            assertEquals("INVALID_MEDIA", assertFailsWith<TranslationProtocolException> {
                parser.decode(invalid, TranslationMode.SIGN_TO_SPEECH)
            }.code)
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
            val error = assertFailsWith<TranslationProtocolException> { parser.decode(json, TranslationMode.SPEECH_TO_TEXT) }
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
            val error = assertFailsWith<TranslationProtocolException> { parser.decode(json, mode) }
            assertEquals(code, error.code)
            assertEquals(REQUEST_ID, error.requestId.toString())
        }
    }
}
