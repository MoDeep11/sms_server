package modeep.backend.translation

import modeep.backend.shared.TranslationMode
import modeep.backend.shared.TranslationStatus
import modeep.backend.sign.SignFrame
import modeep.backend.sign.SignFrameBatch
import modeep.backend.sign.SignFrameService
import modeep.backend.speech.SpeechAudioChunk
import modeep.backend.speech.SpeechAudioService
import modeep.backend.translation.metrics.Stage
import modeep.backend.translation.metrics.timed
import modeep.backend.translation.protocol.TranslationCommandDecoder
import modeep.backend.translation.protocol.TranslationProtocolException
import modeep.backend.translation.protocol.request.AudioChunk
import modeep.backend.translation.protocol.request.CommitCommand
import modeep.backend.translation.protocol.request.VideoChunk
import modeep.backend.translation.protocol.response.AckData
import modeep.backend.translation.protocol.response.TranslationError
import modeep.backend.translation.protocol.response.TranslationResponse
import io.micrometer.core.instrument.MeterRegistry
import io.micrometer.core.instrument.simple.SimpleMeterRegistry
import org.slf4j.LoggerFactory
import org.springframework.dao.DataAccessException
import org.springframework.stereotype.Service
import org.springframework.transaction.TransactionException
import java.util.*

/**
 * STOMP transport와 실제 번역 도메인 로직을 분리한다.
 *
 * 이 서비스는 STOMP를 알 필요가 없다.
 * 전달받은 JSON은 [decoder]로 검증/디코딩하고, 음성·수어 청크는 저장이 커밋된 뒤에만 ACK를 돌려준다.
 *
 * [mock]이 등록돼 있으면(`translation.mock.enabled=true`) 검증을 통과한 요청에 저장 없이 가짜 응답을 돌려준다.
 */
@Service
class TranslationService(
    private val decoder: TranslationCommandDecoder,
    private val speechAudio: SpeechAudioService,
    private val signFrames: SignFrameService,
    private val mock: MockTranslationResponder? = null,
    private val meters: MeterRegistry = SimpleMeterRegistry(),
) {
    private val log = LoggerFactory.getLogger(javaClass)

    /** 요청 하나에 대한 응답을 보낼 순서대로 돌려준다. 보낼 응답이 없으면 빈 목록이다. */
    fun receive(json: String, mode: TranslationMode): List<TranslationResponse> = try {
        val command = meters.timed(Stage.DECODE) { decoder.decode(json, mode) }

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
                    is VideoChunk -> storeVideo(command)
                    is CommitCommand -> commit(command, mode)
                    // TODO: AI 처리 파이프라인 연결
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

    private fun storeAudio(chunk: AudioChunk): TranslationResponse = store(chunk.requestId, chunk.sequence) {
        val saved = speechAudio.save(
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
        saved.duplicate to saved.lastStoredSequence
    }

    /** VIDEO_CHUNK 하나(프레임 묶음)를 한 행으로 저장한 뒤 ACK한다. */
    private fun storeVideo(chunk: VideoChunk): TranslationResponse = store(chunk.requestId, chunk.sequence) {
        val saved = signFrames.save(
            SignFrameBatch(
                requestId = chunk.requestId,
                sequence = chunk.sequence,
                encoding = chunk.input.encoding,
                width = chunk.input.width,
                height = chunk.input.height,
                fps = chunk.input.fps,
                frames = chunk.input.frames.map {
                    SignFrame(it.frameIndex, it.capturedAt, Base64.getDecoder().decode(it.contentBase64))
                },
            ),
        )
        saved.duplicate to saved.lastStoredSequence
    }

    /** [save]가 커밋까지 끝난 경우에만 ACK를 만든다. save는 (duplicate, lastStoredSequence)를 돌려준다. */
    private inline fun store(requestId: UUID, sequence: Int, save: () -> Pair<Boolean, Int>): TranslationResponse {
        val (duplicate, lastStoredSequence) = try {
            meters.timed(Stage.DB_SAVE) { save() }
        } catch (exception: DataAccessException) {
            return storageUnavailable(requestId, exception)
        } catch (exception: TransactionException) {
            return storageUnavailable(requestId, exception)
        }
        return TranslationResponse(
            type = "ACK",
            requestId = requestId,
            data = AckData(
                TranslationStatus.RECEIVING,
                sequence,
                lastStoredSequence = lastStoredSequence,
                duplicate = duplicate,
            ),
        )
    }

    /** 1..lastSequence가 모두 저장된 경우에만 최종 처리를 시작한다. */
    private fun commit(command: CommitCommand, mode: TranslationMode): TranslationResponse {
        val missing = try {
            when (mode) {
                TranslationMode.SPEECH_TO_TEXT -> speechAudio.commit(command.requestId, command.input.lastSequence)
                TranslationMode.SIGN_TO_SPEECH -> signFrames.commit(command.requestId, command.input.lastSequence)
            }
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
}
