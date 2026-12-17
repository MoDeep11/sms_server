package modeep.backend.translation

import io.micrometer.core.instrument.MeterRegistry
import io.micrometer.core.instrument.simple.SimpleMeterRegistry
import modeep.backend.shared.ChunkSaveResult
import modeep.backend.shared.TranslationMode
import modeep.backend.shared.TranslationStatus
import modeep.backend.sign.SignFrame
import modeep.backend.sign.SignFrameBatch
import modeep.backend.sign.SignFrameService
import modeep.backend.speech.SpeechAudioChunk
import modeep.backend.speech.SpeechAudioService
import modeep.backend.translation.logging.withTranslationMdc
import modeep.backend.translation.metrics.Stage
import modeep.backend.translation.metrics.timed
import modeep.backend.translation.protocol.TranslationCommandDecoder
import modeep.backend.translation.protocol.TranslationProtocolException
import modeep.backend.translation.protocol.request.AudioChunk
import modeep.backend.translation.protocol.request.CommitCommand
import modeep.backend.translation.protocol.request.MediaChunk
import modeep.backend.translation.protocol.request.VideoChunk
import modeep.backend.translation.protocol.response.AckData
import modeep.backend.translation.protocol.response.TranslationError
import modeep.backend.translation.protocol.response.TranslationResponse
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
 * 그렇지 않고 [ai]가 등록돼 있으면 저장된 청크와 COMMIT을 AI 서버로 넘기며, 결과(FINAL / FALLBACK / ERROR)는
 * [ai]가 나중에 해당 세션으로 따로 보낸다.
 */
@Service
class TranslationService(
    private val decoder: TranslationCommandDecoder,
    private val speechAudio: SpeechAudioService,
    private val signFrames: SignFrameService,
    private val mock: MockTranslationResponder? = null,
    private val ai: TranslationAiBridge? = null,
    private val meters: MeterRegistry = SimpleMeterRegistry(),
) {
    private val log = LoggerFactory.getLogger(javaClass)

    /**
     * 요청 하나에 대한 응답을 보낼 순서대로 돌려준다. 보낼 응답이 없으면 빈 목록이다.
     * [sessionId]는 AI 결과를 나중에 보낼 STOMP 세션이다.
     */
    fun receive(json: String, mode: TranslationMode, sessionId: String): List<TranslationResponse> = try {
        val command = meters.timed(Stage.DECODE) { decoder.decode(json, mode) }

        withTranslationMdc(requestId = command.requestId) {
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
                        is AudioChunk -> storeAudio(command).also { forward(it, sessionId, mode, command) }
                        is VideoChunk -> storeVideo(command).also { forward(it, sessionId, mode, command) }
                        is CommitCommand -> commit(command, mode, sessionId)
                    },
                )
            }
        }
    } catch (exception: TranslationProtocolException) {
        withTranslationMdc(requestId = exception.requestId) {
            log.debug("Rejected translation command: code={}", exception.code)
        }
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
        speechAudio.save(
            SpeechAudioChunk(
                requestId = chunk.requestId,
                sequence = chunk.sequence,
                encoding = chunk.input.encoding,
                durationMs = chunk.input.durationMs,
                sampleRateHz = chunk.input.sampleRateHz,
                channels = chunk.input.channels,
                sentAt = chunk.timestamp,
                capturedAt = chunk.input.capturedAt,
                locale = chunk.input.locale,
                domainContext = chunk.input.domainContext,
            ),
            Base64.getDecoder().decode(chunk.input.contentBase64),
        )
    }

    /** VIDEO_CHUNK 하나(프레임 묶음)를 한 행으로 저장한 뒤 ACK한다. */
    private fun storeVideo(chunk: VideoChunk): TranslationResponse = store(chunk.requestId, chunk.sequence) {
        signFrames.save(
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
                sentAt = chunk.timestamp,
                nonManualFeaturesEnabled = chunk.input.nonManualFeaturesEnabled,
                domainContext = chunk.input.domainContext,
            ),
        )
    }

    /** 새로 저장된 청크만 AI로 넘긴다. 저장 실패나 이미 있던 청크(duplicate ACK)는 넘기지 않는다. */
    private fun forward(response: TranslationResponse, sessionId: String, mode: TranslationMode, chunk: MediaChunk) {
        val ack = response.data as? AckData ?: return
        if (!ack.duplicate) ai?.chunkStored(sessionId, mode, chunk)
    }

    /** [save]가 커밋까지 끝난 경우에만 ACK를 만든다. */
    private inline fun store(requestId: UUID, sequence: Int, save: () -> ChunkSaveResult): TranslationResponse {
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
    private fun commit(command: CommitCommand, mode: TranslationMode, sessionId: String): TranslationResponse? {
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
        val ack = TranslationResponse(
            type = "ACK",
            requestId = command.requestId,
            data = AckData(TranslationStatus.PROCESSING, command.input.lastSequence, duplicate = false),
        )
        // AI가 붙어 있으면 ACK를 [ai]가 먼저 보내고 commit을 넘긴다. 그래야 FINAL이 ACK보다 먼저 도착하지 않는다.
        return if (ai != null) ai.committed(sessionId, mode, command, ack) else ack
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
