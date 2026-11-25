package modeep.backend.translation.ai

import io.grpc.Status
import io.grpc.stub.ClientCallStreamObserver
import io.grpc.stub.ClientResponseObserver
import modeep.backend.shared.TranslationMode
import modeep.backend.translation.logging.withTranslationMdc
import modeep.backend.translation.protocol.request.CommitCommand
import modeep.backend.translation.protocol.request.MediaChunk
import modeep.contracts.ai.v1.AIServiceGrpc
import modeep.contracts.ai.v1.StreamRequest
import modeep.contracts.ai.v1.StreamResponse
import org.slf4j.LoggerFactory
import org.springframework.beans.factory.DisposableBean
import org.springframework.beans.factory.annotation.Value
import org.springframework.stereotype.Component
import java.time.Duration
import java.util.*
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit

/**
 * AI 서버 `TranslateStream` 클라이언트. 입력 요청(requestId) 하나마다 스트림 하나를 열어 둔다.
 *
 * 순서는 계약(`contracts/README.md`)대로 [open](start_request) → [send](청크) → [commit](commit + half-close)이다.
 * AI는 요청마다 응답을 정확히 하나 보내고 RPC를 끝내며, 순서 위반 등은 commit 전에도 오류 응답으로 끝낼 수 있다.
 * 결과는 요청마다 한 번 `onResult`로 전달되며 gRPC 스레드에서 호출된다.
 *
 * 처리 제한 시간은 BE가 정한다. 호출 시작 시점의 deadline은 쓰지 않고 commit 시점부터 [processingTimeout]이
 * 지나면 RPC를 cancel하고 [AiResult.TimedOut]을 전달한다.
 */
@Component
class AiTranslationClient(
    private val stub: AIServiceGrpc.AIServiceStub,
    @Value("\${translation.ai.processing-timeout:10s}") private val processingTimeout: Duration,
) : DisposableBean {
    private val log = LoggerFactory.getLogger(javaClass)
    private val streams = ConcurrentHashMap<UUID, AiStream>()
    private val timer = Executors.newSingleThreadScheduledExecutor { Thread(it, "ai-processing-timeout").apply { isDaemon = true } }

    /** 스트림을 열고 start_request를 보낸다. 같은 requestId의 스트림이 이미 열려 있으면 false다. */
    fun open(sessionId: String, requestId: UUID, mode: TranslationMode, onResult: (AiResult) -> Unit): Boolean {
        val stream = AiStream(sessionId, requestId, onResult)
        if (streams.putIfAbsent(requestId, stream) != null) return false
        stub.translateStream(stream)
        stream.send(AiMessages.start(sessionId, requestId, mode))
        return true
    }

    /** 저장이 끝난 청크를 보낸다. 열린 스트림이 없으면(이미 끝났거나 열지 않음) false다. */
    fun send(chunk: MediaChunk): Boolean {
        val stream = streams[chunk.requestId] ?: return false
        return stream.send(AiMessages.chunk(stream.sessionId, chunk))
    }

    /** commit을 보내고 요청 스트림을 half-close한 뒤 처리 제한 시간을 잰다. */
    fun commit(command: CommitCommand): Boolean {
        val stream = streams[command.requestId] ?: return false
        if (!stream.sendLast(AiMessages.commit(stream.sessionId, command))) return false
        stream.timeout = timer.schedule({ stream.cancel(AiResult.TimedOut(stream.requestId)) }, processingTimeout.toMillis(), TimeUnit.MILLISECONDS)
        return true
    }

    /** FE 연결 끊김 등으로 처리를 그만둔다. AI는 응답하지 않으며 `onResult`도 호출되지 않는다. */
    fun cancel(requestId: UUID): Boolean = streams[requestId]?.cancel(null) ?: false

    fun isOpen(requestId: UUID): Boolean = streams.containsKey(requestId)

    override fun destroy() {
        streams.values.forEach { it.cancel(null) }
        timer.shutdownNow()
    }

    /**
     * 요청 스트림 하나. `StreamObserver`는 thread-safe가 아니라서 보내기·half-close·cancel을 이 객체로 직렬화한다.
     * 응답·오류·cancel 중 먼저 일어난 하나만 결과가 된다.
     */
    private inner class AiStream(
        val sessionId: String,
        val requestId: UUID,
        private val onResult: (AiResult) -> Unit,
    ) : ClientResponseObserver<StreamRequest, StreamResponse> {
        private lateinit var requests: ClientCallStreamObserver<StreamRequest>
        private var finished = false
        private var halfClosed = false
        var timeout: ScheduledFuture<*>? = null

        override fun beforeStart(requestStream: ClientCallStreamObserver<StreamRequest>) {
            requests = requestStream
        }

        override fun onNext(response: StreamResponse) {
            finish(AiMessages.result(requestId, response) ?: AiResult.Failed(requestId, Status.Code.INTERNAL, "empty response payload"))
        }

        override fun onError(t: Throwable) {
            val status = Status.fromThrowable(t)
            finish(AiResult.Failed(requestId, status.code, status.description))
        }

        /** 정상이라면 [onNext]가 먼저 와서 이미 끝난 상태다. */
        override fun onCompleted() {
            finish(AiResult.Failed(requestId, Status.Code.INTERNAL, "stream completed without response"))
        }

        /** 끝났거나 half-close한 뒤에는 보내지 않는다. */
        @Synchronized
        fun send(request: StreamRequest): Boolean {
            if (finished || halfClosed) return false
            requests.onNext(request)
            return true
        }

        /** 마지막 메시지(commit)를 보내고 바로 half-close한다. */
        @Synchronized
        fun sendLast(request: StreamRequest): Boolean {
            if (!send(request)) return false
            halfClosed = true
            requests.onCompleted()
            return true
        }

        /** [result]가 null이면 아무것도 전달하지 않고 끝낸다. */
        fun cancel(result: AiResult?): Boolean {
            if (!finish(result)) return false
            synchronized(this) { requests.cancel("cancelled by backend", null) }
            return true
        }

        /** 결과 처리기는 락 밖에서 호출한다. 끝난 뒤에는 [send]가 더 보내지 않는다. */
        private fun finish(result: AiResult?): Boolean {
            synchronized(this) {
                if (finished) return false
                finished = true
            }
            streams.remove(requestId, this)
            timeout?.cancel(false)
            if (result != null) {
                // gRPC·타임아웃 스레드라 요청 스레드의 MDC가 없다. 결과 처리 로그에도 같은 ID가 붙도록 다시 넣는다.
                withTranslationMdc(sessionId, requestId) {
                    try {
                        onResult(result)
                    } catch (exception: Exception) {
                        log.warn("AI result handler failed: requestId={}", requestId, exception)
                    }
                }
            }
            return true
        }
    }
}
