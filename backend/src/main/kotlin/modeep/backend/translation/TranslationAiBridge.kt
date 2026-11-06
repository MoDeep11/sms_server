package modeep.backend.translation

import io.grpc.Status
import modeep.backend.shared.TranslationMode
import modeep.backend.translation.ai.AiResult
import modeep.backend.translation.ai.AiTranslationClient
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
 * 메모리에 두었다가 순서대로 보낸다. 결과가 나온 요청은 같은 requestId로 스트림을 다시 열지 않도록 세션이 끝날 때까지 기억한다.
 */
@Component
@ConditionalOnProperty(name = ["translation.ai.enabled"], havingValue = "true", matchIfMissing = true)
class TranslationAiBridge(
    private val client: AiTranslationClient,
    private val sender: TranslationSessionSender,
    private val speech: SynthesizedSpeechStore,
) {
    private val log = LoggerFactory.getLogger(javaClass)
    private val requests = ConcurrentHashMap<UUID, AiRequest>()

    private class AiRequest(val sessionId: String, val mode: TranslationMode) {
        var nextSequence = 1
        val waiting = TreeMap<Int, MediaChunk>()
        var committed = false
        var finished = false
    }

    /** 새로 저장된 청크를 넘긴다. 이 요청의 첫 청크면 스트림을 연다. 중복 저장된 청크는 넘기지 않는다. */
    fun chunkStored(sessionId: String, mode: TranslationMode, chunk: MediaChunk) {
        var created = false
        val request = requests.computeIfAbsent(chunk.requestId) {
            created = true
            AiRequest(sessionId, mode)
        }
        synchronized(request) {
            if (created) open(chunk.requestId, request)
            if (request.finished || request.committed || chunk.sequence < request.nextSequence) return
            request.waiting[chunk.sequence] = chunk
            while (true) {
                val next = request.waiting.remove(request.nextSequence) ?: break
                client.send(next)
                request.nextSequence++
            }
        }
    }

    /**
     * 1..lastSequence가 모두 저장된 뒤 호출한다. 최종 처리를 시작할 수 있으면 [ack]를 세션에 먼저 보내고 commit을 넘긴 뒤
     * null을, 시작할 수 없으면 [ack] 대신 보낼 ERROR를 돌려준다. 결과가 이미 나왔거나 두 번째 COMMIT이면 [ack]를 돌려준다.
     */
    fun committed(sessionId: String, command: CommitCommand, ack: TranslationResponse): TranslationResponse? {
        val request = requests[command.requestId]
            ?: return unavailable(command.requestId, "AI 처리 스트림이 없습니다.")
        synchronized(request) {
            if (request.finished || request.committed) return ack
            if (request.nextSequence - 1 != command.input.lastSequence) {
                log.warn(
                    "AI stream is behind the stored chunks: requestId={}, sent={}, lastSequence={}",
                    command.requestId,
                    request.nextSequence - 1,
                    command.input.lastSequence,
                )
                return unavailable(command.requestId, "AI로 보낸 청크가 저장된 청크와 맞지 않습니다.")
            }
            request.committed = true
            sender.send(sessionId, ack)
            client.commit(command)
        }
        return null
    }

    /** FE 연결이 끊기면 진행 중인 AI 호출을 취소하고 요청 기록을 지운다. */
    @EventListener
    fun sessionClosed(event: SessionDisconnectEvent) {
        requests.entries.removeIf { (requestId, request) ->
            (request.sessionId == event.sessionId).also { if (it) client.cancel(requestId) }
        }
    }

    /** 채널 생성 실패처럼 호출 자체가 예외로 끝나도 ACK는 그대로 보내고 결과로 오류를 알린다. */
    private fun open(requestId: UUID, request: AiRequest) {
        try {
            client.open(request.sessionId, requestId, request.mode) { complete(requestId, request, it) }
        } catch (exception: Exception) {
            log.warn("AI stream could not be opened: requestId={}", requestId, exception)
            complete(requestId, request, AiResult.Failed(requestId, Status.Code.UNAVAILABLE, exception.message))
        }
    }

    private fun complete(requestId: UUID, request: AiRequest, result: AiResult) {
        synchronized(request) {
            request.finished = true
            request.waiting.clear()
        }
        val response = try {
            response(requestId, request.mode, result)
        } catch (exception: DataAccessException) {
            log.warn("Synthesized speech storage failed: requestId={}", requestId, exception)
            error(requestId, "STORAGE_UNAVAILABLE", "합성 음성을 저장하지 못했습니다. 다시 시도해 주세요.", retryable = true)
        } catch (exception: Exception) {
            log.warn("AI result conversion failed: requestId={}", requestId, exception)
            error(requestId, "INTERNAL_ERROR", "번역 결과를 처리하지 못했습니다.", retryable = true)
        }
        sender.send(request.sessionId, response)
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
