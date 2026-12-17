package modeep.backend.translation

import io.grpc.Status
import io.micrometer.core.instrument.MeterRegistry
import io.micrometer.core.instrument.simple.SimpleMeterRegistry
import modeep.backend.shared.TranslationMode
import modeep.backend.translation.ai.AiResult
import modeep.backend.translation.ai.AiTranslationClient
import modeep.backend.translation.metrics.AiOutcome
import modeep.backend.translation.metrics.AiStreamError
import modeep.backend.translation.metrics.aiDuration
import modeep.backend.translation.metrics.aiResult
import modeep.backend.translation.metrics.aiStreamError
import modeep.backend.translation.protocol.request.CommitCommand
import modeep.backend.translation.protocol.request.MediaChunk
import modeep.backend.translation.protocol.response.FallbackData
import modeep.backend.translation.protocol.response.FallbackResult
import modeep.backend.translation.protocol.response.FinalData
import modeep.backend.translation.protocol.response.FinalResult
import modeep.backend.translation.protocol.response.SpeechResult
import modeep.backend.translation.protocol.response.TranslationError
import modeep.backend.translation.protocol.response.TranslationResponse
import modeep.backend.translation.transport.TranslationSessionSender
import org.slf4j.LoggerFactory
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty
import org.springframework.context.event.EventListener
import org.springframework.dao.DataAccessException
import org.springframework.stereotype.Component
import org.springframework.web.socket.messaging.SessionDisconnectEvent
import java.util.*
import java.util.concurrent.ConcurrentHashMap

/**
 * 저장이 끝난 입력을 AI `TranslateStream`으로 넘기고, AI 결과를 FE 응답(FINAL / FALLBACK / ERROR)으로 바꿔
 * 요청을 보낸 STOMP 세션에 보낸다. `translation.ai.enabled=false`면 등록되지 않는다.
 *
 * AI는 sequence가 1부터 빠짐없이 와야 받으므로, 재전송 때문에 순서가 어긋나 저장된 청크는 앞 번호가 채워질 때까지
 * 메모리에 두었다가 순서대로 보낸다.
 *
 * AI는 스트림 사이에 상태를 남기지 않는다(`contracts/README.md` 재전송). 그래서 이 요청의 스트림이 없을 때
 * (재연결해 이어서 보내거나, 오류 결과 뒤 같은 requestId로 다시 COMMIT한 경우) 새 스트림을 열고
 * DB에 저장된 청크 1..n을 [storedChunks]로 읽어 다시 보낸다.
 *
 * 결과가 나온 요청은 세션이 끝날 때까지 기억한다. FINAL·FALLBACK 뒤의 COMMIT에는 ACK만 돌려 결과를 두 번 보내지 않고,
 * 재시도 가능한 ERROR 뒤의 COMMIT은 처음부터 다시 처리한다.
 */
@Component
@ConditionalOnProperty(name = ["translation.ai.enabled"], havingValue = "true", matchIfMissing = true)
class TranslationAiBridge(
    private val client: AiTranslationClient,
    private val sender: TranslationSessionSender,
    private val speech: SynthesizedSpeechStore,
    private val storedChunks: StoredChunkReader,
    private val meters: MeterRegistry = SimpleMeterRegistry(),
) {
    private val log = LoggerFactory.getLogger(javaClass)
    private val requests = ConcurrentHashMap<UUID, AiRequest>()

    private class AiRequest(val sessionId: String, val mode: TranslationMode) {
        /** 스트림을 새로 열 때마다 바뀐다. 앞 스트림의 늦은 결과를 버리는 데 쓴다. */
        var attempt = 0
        var streaming = false
        var nextSequence = 1
        val waiting = TreeMap<Int, MediaChunk>()
        var committed = false

        /** COMMIT을 AI로 넘긴 시각(`System.nanoTime`). 0이면 아직 넘기지 않았다. */
        var committedAt = 0L

        /** FE에 보낸 결과. null이면 아직 결과가 없다. */
        var result: TranslationResponse? = null

        fun reset() {
            attempt++
            streaming = false
            nextSequence = 1
            waiting.clear()
            committed = false
            committedAt = 0L
            result = null
        }
    }

    /**
     * 새로 저장된 청크를 넘긴다. 이 요청의 스트림이 없으면 열고 DB에 이미 있는 청크부터 보낸다(재연결 뒤 이어 보내기).
     * 중복 저장된 청크는 [TranslationService]가 넘기지 않는다.
     */
    fun chunkStored(sessionId: String, mode: TranslationMode, chunk: MediaChunk) {
        val request = requestFor(sessionId, mode, chunk.requestId)
        synchronized(request) {
            if (request.result != null || request.committed || chunk.sequence < request.nextSequence) return
            if (!request.streaming) {
                open(chunk.requestId, request)?.let {
                    request.result = it
                    sender.send(request.sessionId, it)
                    return
                }
                // 재연결 뒤라면 앞 연결에서 저장된 청크가 DB에 있다. 이 청크도 이미 저장돼 있어 함께 읽힌다.
                if (!replay(chunk.requestId, request)) {
                    meters.aiStreamError(request.mode, AiStreamError.REPLAY_FAILED)
                    restart(chunk.requestId, request)
                    return
                }
            }
            if (chunk.sequence >= request.nextSequence) request.waiting[chunk.sequence] = chunk
            drain(request)
        }
    }

    /**
     * 1..lastSequence가 모두 저장된 뒤 호출한다. 최종 처리를 시작할 수 있으면 [ack]를 세션에 먼저 보내고 commit을 넘긴 뒤
     * null을, 시작할 수 없으면 [ack] 대신 보낼 ERROR를 돌려준다.
     *
     * 스트림이 없으면 새로 열고 DB의 청크를 다시 보낸 뒤 commit한다. 처리 중이거나 FINAL·FALLBACK이 이미 나간 요청이면
     * [ack]만 돌려주고, 재시도할 수 없는 ERROR가 나간 요청이면 그 ERROR를 다시 돌려준다.
     */
    fun committed(sessionId: String, mode: TranslationMode, command: CommitCommand, ack: TranslationResponse): TranslationResponse? {
        val requestId = command.requestId
        val request = requestFor(sessionId, mode, requestId)
        synchronized(request) {
            val result = request.result
            if (result != null) {
                if (result.type != "ERROR") return ack
                if (result.error?.retryable != true) return result
                log.info("Retrying AI processing after an error: requestId={}, code={}", requestId, result.error?.code)
                request.reset()
            } else if (request.committed) {
                return ack
            }
            if (!request.streaming) open(requestId, request)?.let { return it }
            if (!replay(requestId, request)) {
                meters.aiStreamError(request.mode, AiStreamError.REPLAY_FAILED)
                restart(requestId, request)
                return error(requestId, "STORAGE_UNAVAILABLE", "저장된 입력을 읽지 못했습니다. 다시 시도해 주세요.", retryable = true)
            }
            if (request.nextSequence - 1 != command.input.lastSequence) {
                log.warn(
                    "AI stream does not match the stored chunks: requestId={}, sent={}, lastSequence={}",
                    requestId,
                    request.nextSequence - 1,
                    command.input.lastSequence,
                )
                meters.aiStreamError(request.mode, AiStreamError.SEQUENCE_MISMATCH)
                // 열어 둔 스트림이 AI 동시 스트림 자리를 차지하지 않도록 닫는다. 다음 COMMIT은 DB에서 처음부터 다시 보낸다.
                restart(requestId, request)
                return unavailable(requestId, "AI로 보낸 청크가 저장된 청크와 맞지 않습니다.")
            }
            request.committed = true
            request.committedAt = System.nanoTime()
            sender.send(sessionId, ack)
            client.commit(command)
        }
        return null
    }

    /** FE 연결이 끊기면 진행 중인 AI 호출을 취소하고 요청 기록을 지운다. 재연결하면 DB의 청크로 다시 시작한다. */
    @EventListener
    fun sessionClosed(event: SessionDisconnectEvent) {
        requests.entries.removeIf { (requestId, request) ->
            (request.sessionId == event.sessionId).also { if (it) client.cancel(requestId) }
        }
    }

    /**
     * 이 세션의 요청 기록을 돌려준다. 끊긴 연결의 종료 이벤트가 오기 전에 다른 세션이 같은 requestId로 이어 보내면
     * 앞 세션의 스트림을 취소하고 새 기록으로 바꾼다. 결과를 끊긴 세션으로 보내지 않기 위해서다.
     */
    private fun requestFor(sessionId: String, mode: TranslationMode, requestId: UUID): AiRequest {
        while (true) {
            val existing = requests[requestId]
            if (existing != null && existing.sessionId == sessionId) return existing
            val fresh = AiRequest(sessionId, mode)
            if (existing == null) {
                if (requests.putIfAbsent(requestId, fresh) == null) return fresh
            } else if (requests.replace(requestId, existing, fresh)) {
                synchronized(existing) {
                    existing.reset()
                    client.cancel(requestId)
                }
                return fresh
            }
        }
    }

    /** 스트림을 연다. 열지 못하면 FE에 보낼 ERROR를 돌려준다. */
    private fun open(requestId: UUID, request: AiRequest): TranslationResponse? {
        val attempt = ++request.attempt
        val opened = try {
            client.open(request.sessionId, requestId, request.mode) { complete(requestId, request, attempt, it) }
        } catch (exception: Exception) {
            log.warn("AI stream could not be opened: requestId={}", requestId, exception)
            false
        }
        if (!opened) {
            meters.aiStreamError(request.mode, AiStreamError.OPEN_FAILED)
            return unavailable(requestId, "AI 서버에 연결할 수 없습니다. 잠시 후 다시 시도해 주세요.")
        }
        request.streaming = true
        return null
    }

    /** DB에 저장된 청크 중 아직 보내지 않은 것을 순서대로 보낸다. 읽지 못하면 false다. */
    private fun replay(requestId: UUID, request: AiRequest): Boolean {
        val stored = try {
            storedChunks.read(request.mode, requestId, request.nextSequence)
        } catch (exception: Exception) {
            log.warn("Stored chunks could not be read for the AI stream: requestId={}", requestId, exception)
            return false
        }
        stored.forEach { request.waiting.putIfAbsent(it.sequence, it) }
        drain(request)
        return true
    }

    private fun drain(request: AiRequest) {
        while (true) {
            val next = request.waiting.remove(request.nextSequence) ?: break
            client.send(next)
            request.nextSequence++
        }
    }

    /** 스트림을 닫고 처음 상태로 돌린다. 다음 청크나 COMMIT이 스트림을 새로 연다. */
    private fun restart(requestId: UUID, request: AiRequest) {
        request.reset()
        client.cancel(requestId)
    }

    /** gRPC 스레드에서 호출된다. 앞 스트림의 결과이거나 세션이 끝난 요청이면 버린다. */
    private fun complete(requestId: UUID, request: AiRequest, attempt: Int, result: AiResult) {
        fun current() = request.attempt == attempt && requests[requestId] === request
        val committedAt = synchronized(request) {
            if (!current()) return
            request.streaming = false
            request.waiting.clear()
            request.committedAt
        }
        var outcome = outcome(result)
        val response = try {
            response(requestId, request.mode, result)
        } catch (exception: DataAccessException) {
            outcome = AiOutcome.CONVERSION_FAILED
            log.warn("Synthesized speech storage failed: requestId={}", requestId, exception)
            error(requestId, "STORAGE_UNAVAILABLE", "합성 음성을 저장하지 못했습니다. 다시 시도해 주세요.", retryable = true)
        } catch (exception: Exception) {
            outcome = AiOutcome.CONVERSION_FAILED
            log.warn("AI result conversion failed: requestId={}", requestId, exception)
            error(requestId, "INTERNAL_ERROR", "번역 결과를 처리하지 못했습니다.", retryable = true)
        }
        synchronized(request) {
            if (!current()) return
            request.result = response
        }
        record(request.mode, outcome, result, response, committedAt)
        sender.send(request.sessionId, response)
    }

    private fun outcome(result: AiResult): String = when (result) {
        is AiResult.Final -> AiOutcome.FINAL
        is AiResult.Fallback -> AiOutcome.FALLBACK
        is AiResult.Error -> AiOutcome.ERROR
        is AiResult.Failed -> AiOutcome.FAILED
        is AiResult.TimedOut -> AiOutcome.TIMEOUT
    }

    /** `code`는 태그 값이 늘어나지 않도록 정해진 코드만 쓴다. AI 오류·gRPC 실패는 FE용 코드 대신 원래 코드(gRPC status)를 남긴다. */
    private fun record(mode: TranslationMode, outcome: String, result: AiResult, response: TranslationResponse, committedAt: Long) {
        val code = when {
            outcome == AiOutcome.FAILED && result is AiResult.Failed -> result.status.name
            outcome == AiOutcome.FALLBACK && result is AiResult.Fallback -> result.reason
            outcome == AiOutcome.ERROR && result is AiResult.Error -> result.code
            else -> response.error?.code
        }
        meters.aiResult(mode, outcome, code)
        if (committedAt != 0L) meters.aiDuration(mode, outcome, System.nanoTime() - committedAt)
    }

    private fun response(requestId: UUID, mode: TranslationMode, result: AiResult): TranslationResponse = when (result) {
        is AiResult.Final -> TranslationResponse(
            type = "FINAL",
            requestId = requestId,
            data = FinalData(
                mode = mode,
                result = FinalResult(
                    text = result.text,
                    confidence = result.confidence,
                    speech = result.speech?.let { SpeechResult("WAV", speech.save(requestId, it.wav), it.durationMs) },
                ),
                processingLatencyMs = result.processingLatencyMs,
            ),
        )

        is AiResult.Fallback -> TranslationResponse(
            type = "FALLBACK",
            requestId = requestId,
            data = FallbackData(
                mode = mode,
                result = FallbackResult(
                    observedConfidence = result.observedConfidence,
                    reason = result.reason,
                    message = result.message,
                    retryable = result.retryable,
                ),
            ),
        )

        // INVALID_MESSAGE는 BE가 순서를 잘못 보낸 것이라 FE 탓이 아니다.
        is AiResult.Error -> if (result.code == "INVALID_MESSAGE") {
            log.warn("AI rejected the backend stream: requestId={}, message={}", requestId, result.message)
            error(requestId, "INTERNAL_ERROR", "번역 요청을 처리하지 못했습니다.", retryable = true)
        } else {
            error(requestId, result.code, result.message, result.retryable)
        }

        is AiResult.Failed -> {
            log.warn("AI call failed: requestId={}, status={}, description={}", requestId, result.status, result.description)
            if (result.retryable || result.status == Status.Code.DEADLINE_EXCEEDED) {
                error(requestId, "MODEL_UNAVAILABLE", "AI 서버에 연결할 수 없습니다. 잠시 후 다시 시도해 주세요.", retryable = true)
            } else {
                error(requestId, "INTERNAL_ERROR", "번역 요청을 처리하지 못했습니다.", retryable = false)
            }
        }

        is AiResult.TimedOut -> error(requestId, "PROCESSING_TIMEOUT", "번역 결과를 제한 시간 안에 만들지 못했습니다.", retryable = true)
    }

    private fun unavailable(requestId: UUID, message: String) = error(requestId, "MODEL_UNAVAILABLE", message, retryable = true)

    private fun error(requestId: UUID, code: String, message: String, retryable: Boolean) = TranslationResponse(
        type = "ERROR",
        requestId = requestId,
        success = false,
        error = TranslationError(code, message, retryable),
    )
}
