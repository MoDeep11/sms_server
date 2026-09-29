package modeep.backend.shared.translation

import modeep.backend.audio.service.SpeechAudioChunk
import modeep.backend.audio.service.SpeechAudioService
import modeep.backend.shared.translation.dto.TranslationError
import modeep.backend.shared.translation.dto.TranslationMode
import modeep.backend.shared.translation.dto.TranslationResponse
import modeep.backend.shared.translation.dto.TranslationStatus
import modeep.backend.shared.translation.dto.request.AudioChunk
import modeep.backend.shared.translation.dto.request.AudioInput
import modeep.backend.shared.translation.dto.request.CommitCommand
import modeep.backend.shared.translation.dto.request.CommitInput
import modeep.backend.shared.translation.dto.request.TranslationCommand
import modeep.backend.shared.translation.dto.request.VideoChunk
import modeep.backend.shared.translation.dto.request.VideoFrame
import modeep.backend.shared.translation.dto.request.VideoInput
import modeep.backend.shared.translation.dto.response.AckData
import org.slf4j.LoggerFactory
import org.springframework.dao.DataAccessException
import org.springframework.stereotype.Service
import org.springframework.transaction.TransactionException
import tools.jackson.databind.DeserializationFeature
import tools.jackson.databind.JsonNode
import tools.jackson.databind.ObjectMapper
import java.io.ByteArrayInputStream
import java.time.Instant
import java.util.*
import javax.imageio.ImageIO
import javax.imageio.stream.MemoryCacheImageInputStream

class TranslationProtocolException(
    val code: String,
    override val message: String,
    val retryable: Boolean = false,
    val requestId: UUID? = null,
) : RuntimeException(message)

/**
 * STOMP transport와 실제 번역 도메인 로직을 분리한다.
 *
 * 이 서비스는 STOMP를 알 필요가 없다.
 * 전달받은 JSON을 검증/디코딩하고, 음성 청크는 저장이 커밋된 뒤에만 ACK를 돌려준다.
 *
 * [mock]이 등록돼 있으면(`translation.mock.enabled=true`) 검증을 통과한 요청에 저장 없이 가짜 응답을 돌려준다.
 */
@Service
class TranslationService(
    private val mapper: ObjectMapper,
    private val speechAudio: SpeechAudioService,
    private val mock: MockTranslationResponder? = null,
) {
    private val log = LoggerFactory.getLogger(javaClass)

    /** 요청 하나에 대한 응답을 보낼 순서대로 돌려준다. 보낼 응답이 없으면 빈 목록이다. */
    fun receive(json: String, mode: TranslationMode): List<TranslationResponse> = try {
        val command = decode(json, mode)

        log.debug(
            "Accepted translation command: type={}, requestId={}",
            command.javaClass.simpleName,
            command.requestId,
        )
        if (mock != null) {
            mock.respond(command, mode)
        } else {
            listOfNotNull(
                when (command) {
                    is AudioChunk -> storeAudio(command)
                    is CommitCommand -> if (mode == TranslationMode.SPEECH_TO_TEXT) commit(command) else null
                    // TODO: 수어 프레임 저장(S3 + sign_frame_batch)과 AI 처리 파이프라인 연결
                    else -> null
                },
            )
        }
    } catch (exception: TranslationProtocolException) {
        log.debug("Rejected translation command: code={}", exception.code)
        listOf(
            TranslationResponse(
                type = "ERROR",
                requestId = exception.requestId,
                success = false,
                error = TranslationError(
                    exception.code,
                    exception.message,
                    exception.retryable,
                ),
            ),
        )
    }

    private fun storeAudio(chunk: AudioChunk): TranslationResponse {
        val saved = try {
            speechAudio.save(
                SpeechAudioChunk(
                    requestId = chunk.requestId,
                    sequence = chunk.sequence,
                    encoding = chunk.input.encoding,
                    durationMs = chunk.input.durationMs,
                    sampleRateHz = chunk.input.sampleRateHz,
                    channels = chunk.input.channels,
                ),
                Base64.getDecoder().decode(chunk.input.contentBase64),
            )
        } catch (exception: DataAccessException) {
            return storageUnavailable(chunk.requestId, exception)
        } catch (exception: TransactionException) {
            return storageUnavailable(chunk.requestId, exception)
        }
        return TranslationResponse(
            type = "ACK",
            requestId = chunk.requestId,
            data = AckData(TranslationStatus.RECEIVING, chunk.sequence, duplicate = !saved),
        )
    }

    /** 1..lastSequence가 모두 저장된 경우에만 최종 처리를 시작한다. */
    private fun commit(command: CommitCommand): TranslationResponse {
        val missing = try {
            speechAudio.commit(command.requestId, command.input.lastSequence)
        } catch (exception: DataAccessException) {
            return storageUnavailable(command.requestId, exception)
        } catch (exception: TransactionException) {
            return storageUnavailable(command.requestId, exception)
        }
        if (missing.isNotEmpty()) {
            return TranslationResponse(
                type = "ERROR",
                requestId = command.requestId,
                success = false,
                error = TranslationError(
                    code = "SEQUENCE_GAP",
                    message = "저장되지 않은 sequence가 있어 최종 처리를 시작할 수 없습니다.",
                    retryable = true,
                    details = mapOf("missingSequences" to missing),
                ),
            )
        }
        // TODO: AI 처리 파이프라인으로 전달하고 PARTIAL / FINAL을 보낸다.
        return TranslationResponse(
            type = "ACK",
            requestId = command.requestId,
            data = AckData(TranslationStatus.PROCESSING, command.input.lastSequence, duplicate = false),
        )
    }

    /** 저장 실패 시 성공 ACK를 보내지 않는다. 클라이언트는 같은 청크를 재전송한다. */
    private fun storageUnavailable(requestId: UUID, exception: Exception): TranslationResponse {
        log.warn("Translation input storage failed: requestId={}", requestId, exception)
        return TranslationResponse(
            type = "ERROR",
            requestId = requestId,
            success = false,
            error = TranslationError(
                code = "STORAGE_UNAVAILABLE",
                message = "입력을 저장하지 못했습니다. 같은 청크를 다시 전송해 주세요.",
                retryable = true,
            ),
        )
    }

    /** Strict wire parsing avoids Jackson coercing strings, fractions, or null into valid input. */
    fun decode(json: String, mode: TranslationMode): TranslationCommand {
        var requestId: UUID? = null

        try {
            val root = mapper.reader()
                .with(DeserializationFeature.FAIL_ON_TRAILING_TOKENS)
                .with(DeserializationFeature.FAIL_ON_READING_DUP_TREE_KEY)
                .readTree(json)

            invalidUnless(root != null && root.isObject)

            requestId = uuid(root.text("requestId"))
            val timestamp = Instant.parse(root.text("timestamp"))
            val input = root.requiredObject("input")

            return when (root.text("type")) {
                "VIDEO_CHUNK" -> {
                    matchingMode(mode, TranslationMode.SIGN_TO_SPEECH)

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

                    VideoChunk(
                        requestId = requestId,
                        timestamp = timestamp,
                        sequence = root.integer("sequence", 1, Int.MAX_VALUE - 1),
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

                "AUDIO_CHUNK" -> {
                    matchingMode(mode, TranslationMode.SPEECH_TO_TEXT)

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

                    AudioChunk(
                        requestId = requestId,
                        timestamp = timestamp,
                        sequence = root.integer("sequence", 1, Int.MAX_VALUE - 1),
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

                "COMMIT" -> {
                    val reason = input.text("reason")
                    invalidUnless(reason == "USER_FINISHED")

                    CommitCommand(
                        requestId = requestId,
                        timestamp = timestamp,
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
