package modeep.backend.translation.protocol

import modeep.backend.shared.TranslationMode
import modeep.backend.translation.protocol.request.AudioChunk
import modeep.backend.translation.protocol.request.AudioInput
import modeep.backend.translation.protocol.request.CommitCommand
import modeep.backend.translation.protocol.request.CommitInput
import modeep.backend.translation.protocol.request.TranslationCommand
import modeep.backend.translation.protocol.request.VideoChunk
import modeep.backend.translation.protocol.request.VideoFrame
import modeep.backend.translation.protocol.request.VideoInput
import org.springframework.stereotype.Component
import tools.jackson.databind.DeserializationFeature
import tools.jackson.databind.JsonNode
import tools.jackson.databind.ObjectMapper
import java.io.ByteArrayInputStream
import java.time.Instant
import java.util.*
import javax.imageio.ImageIO
import javax.imageio.stream.MemoryCacheImageInputStream

/**
 * 클라이언트가 보낸 JSON을 검증해 [TranslationCommand]로 바꾼다.
 *
 * Strict wire parsing avoids Jackson coercing strings, fractions, or null into valid input.
 * 검증에 실패하면 [TranslationProtocolException]을 던진다.
 */
@Component
class TranslationCommandDecoder(
    private val mapper: ObjectMapper,
) {
    /** 모든 메시지가 공유하는 필드. type별 파서가 [input]을 꺼내 쓴다. */
    private class Envelope(
        val root: JsonNode,
        val requestId: UUID,
        val timestamp: Instant,
        val input: JsonNode,
    )

    fun decode(json: String, mode: TranslationMode): TranslationCommand {
        var requestId: UUID? = null

        try {
            val root = mapper.reader()
                .with(DeserializationFeature.FAIL_ON_TRAILING_TOKENS)
                .with(DeserializationFeature.FAIL_ON_READING_DUP_TREE_KEY)
                .readTree(json)

            invalidUnless(root != null && root.isObject)

            requestId = uuid(root.text("requestId"))
            val envelope = Envelope(
                root = root,
                requestId = requestId,
                timestamp = Instant.parse(root.text("timestamp")),
                input = root.requiredObject("input"),
            )

            return when (root.text("type")) {
                "VIDEO_CHUNK" -> parseVideoChunk(envelope, mode)
                "AUDIO_CHUNK" -> parseAudioChunk(envelope, mode)
                "COMMIT" -> parseCommit(envelope)
                else -> throw TranslationProtocolException(
                    code = "INVALID_MESSAGE",
                    message = "지원하지 않는 메시지 type입니다.",
                )
            }
        } catch (e: TranslationProtocolException) {
            // requestId를 읽은 뒤 발생한 오류라면 응답에 requestId를 포함한다.
            throw TranslationProtocolException(
                code = e.code,
                message = e.message,
                retryable = e.retryable,
                requestId = requestId ?: e.requestId,
            )
        } catch (_: Exception) {
            // parser 예외에 클라이언트 미디어나 입력 데이터가 포함될 수 있으므로 그대로 노출하지 않는다.
            throw TranslationProtocolException(
                code = "INVALID_MESSAGE",
                message = "JSON 구조 또는 필수 필드가 올바르지 않습니다.",
                retryable = false,
                requestId = requestId,
            )
        }
    }

    private fun parseVideoChunk(envelope: Envelope, mode: TranslationMode): VideoChunk {
        matchingMode(mode, TranslationMode.SIGN_TO_SPEECH)

        val input = envelope.input
        val encoding = input.text("encoding")
        supported(encoding == "JPEG")

        val framesNode = input.path("frames")
        invalidUnless(
            framesNode.isArray &&
                    !framesNode.isEmpty &&
                    framesNode.size() <= 60,
        )

        val width = input.integer("width", 1, 4096)
        val height = input.integer("height", 1, 4096)

        val frames = (0 until framesNode.size()).map { index ->
            val frame = framesNode[index]
            invalidUnless(frame.isObject)

            val content = frame.text("contentBase64")
            val bytes = media(content)
            validateJpeg(bytes, width, height)

            VideoFrame(
                frameIndex = frame.integer("frameIndex"),
                capturedAt = Instant.parse(frame.text("capturedAt")),
                contentBase64 = content,
            )
        }

        invalidUnless(
            frames.zipWithNext().all { (previous, next) ->
                next.frameIndex > previous.frameIndex
            },
        )

        return VideoChunk(
            requestId = envelope.requestId,
            timestamp = envelope.timestamp,
            sequence = envelope.root.integer("sequence", 1, Int.MAX_VALUE - 1),
            input = VideoInput(
                encoding = encoding,
                width = width,
                height = height,
                fps = input.integer("fps", 1, 120),
                frames = frames,
                nonManualFeaturesEnabled = input.optionalBoolean(
                    "nonManualFeaturesEnabled",
                    true,
                ),
                domainContext = input.optionalText("domainContext"),
            ),
        )
    }

    private fun parseAudioChunk(envelope: Envelope, mode: TranslationMode): AudioChunk {
        matchingMode(mode, TranslationMode.SPEECH_TO_TEXT)

        val input = envelope.input
        val encoding = input.text("encoding")
        supported(encoding in setOf("WEBM_OPUS", "OPUS", "PCM_S16LE"))

        val content = input.text("contentBase64")
        val bytes = media(content)
        val channels = input.integer("channels", 1, 8)

        if (encoding == "PCM_S16LE" && bytes.size % (2 * channels) != 0) {
            throw TranslationProtocolException(
                code = "INVALID_MEDIA",
                message = "PCM 샘플 길이가 올바르지 않습니다.",
                retryable = true,
            )
        }

        return AudioChunk(
            requestId = envelope.requestId,
            timestamp = envelope.timestamp,
            sequence = envelope.root.integer("sequence", 1, Int.MAX_VALUE - 1),
            input = AudioInput(
                capturedAt = Instant.parse(input.text("capturedAt")),
                encoding = encoding,
                sampleRateHz = input.integer("sampleRateHz", 1, 192000),
                channels = channels,
                durationMs = input.integer("durationMs", 1, 30000),
                contentBase64 = content,
                locale = input.optionalText("locale") ?: "ko-KR",
                domainContext = input.optionalText("domainContext"),
            ),
        )
    }

    private fun parseCommit(envelope: Envelope): CommitCommand {
        val input = envelope.input
        val reason = input.text("reason")
        invalidUnless(reason == "USER_FINISHED")

        return CommitCommand(
            requestId = envelope.requestId,
            timestamp = envelope.timestamp,
            input = CommitInput(
                lastSequence = input.integer(
                    "lastSequence",
                    1,
                    Int.MAX_VALUE - 1,
                ),
                reason = reason,
            ),
        )
    }

    private fun uuid(value: String): UUID {
        invalidUnless(
            value.matches(
                Regex(
                    "[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-" +
                            "[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
                ),
            ),
        )
        return UUID.fromString(value)
    }

    private fun media(value: String): ByteArray {
        try {
            val bytes = Base64.getDecoder().decode(value)
            if (bytes.isNotEmpty()) {
                return bytes
            }
        } catch (_: IllegalArgumentException) {
            // Invalid base64 is reported as a media error, not as a JSON parsing error.
        }

        throw TranslationProtocolException(
            code = "INVALID_MEDIA",
            message = "Base64 미디어가 비어 있거나 올바르지 않습니다.",
            retryable = true,
        )
    }

    private fun validateJpeg(bytes: ByteArray, width: Int, height: Int) {
        try {
            require(
                bytes.size >= 4 &&
                        bytes[0] == 0xff.toByte() &&
                        bytes[1] == 0xd8.toByte() &&
                        bytes[bytes.size - 2] == 0xff.toByte() &&
                        bytes.last() == 0xd9.toByte(),
            )

            MemoryCacheImageInputStream(ByteArrayInputStream(bytes)).use { stream ->
                val readers = ImageIO.getImageReaders(stream)
                require(readers.hasNext())

                val reader = readers.next()
                try {
                    reader.input = stream
                    require(reader.formatName.equals("JPEG", ignoreCase = true))
                    require(reader.getWidth(0) == width && reader.getHeight(0) == height)

                    // Check dimensions before decoding to bound decompression memory.
                    require(width.toLong() * height <= 4_194_304)
                    reader.read(0).flush()
                } finally {
                    reader.dispose()
                }
            }
        } catch (_: Exception) {
            throw TranslationProtocolException(
                code = "INVALID_MEDIA",
                message = "JPEG 프레임이 손상되었거나 크기 정보가 올바르지 않습니다.",
                retryable = true,
            )
        }
    }

    private fun matchingMode(actual: TranslationMode, expected: TranslationMode) {
        if (actual != expected) {
            throw TranslationProtocolException(
                code = "MODE_INPUT_MISMATCH",
                message = "연결 모드와 입력 미디어가 다릅니다.",
            )
        }
    }

    private fun supported(condition: Boolean) {
        if (!condition) {
            throw TranslationProtocolException(
                code = "UNSUPPORTED_MEDIA_FORMAT",
                message = "지원하지 않는 미디어 인코딩입니다.",
            )
        }
    }

    private fun invalidUnless(condition: Boolean) {
        if (!condition) {
            throw TranslationProtocolException(
                code = "INVALID_MESSAGE",
                message = "JSON 구조 또는 필수 필드가 올바르지 않습니다.",
            )
        }
    }

    private fun JsonNode.text(name: String): String {
        val node = path(name)
        invalidUnless(node.isString)

        return node.asString().also {
            invalidUnless(it.isNotBlank())
        }
    }

    private fun JsonNode.optionalText(name: String): String? =
        if (!has(name)) null else text(name)

    private fun JsonNode.integer(
        name: String,
        min: Int = 1,
        max: Int = Int.MAX_VALUE,
    ): Int {
        val node = path(name)
        invalidUnless(node.isIntegralNumber && node.canConvertToInt())

        return node.intValue().also {
            invalidUnless(it in min..max)
        }
    }

    private fun JsonNode.requiredObject(name: String): JsonNode =
        path(name).also {
            invalidUnless(it.isObject)
        }

    private fun JsonNode.optionalBoolean(name: String, default: Boolean): Boolean {
        if (!has(name)) {
            return default
        }

        val node = path(name)
        invalidUnless(node.isBoolean)
        return node.booleanValue()
    }
}
