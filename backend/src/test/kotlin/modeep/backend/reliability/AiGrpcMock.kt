package modeep.backend.reliability

import io.grpc.CallOptions
import io.grpc.ManagedChannel
import io.grpc.ManagedChannelBuilder
import io.grpc.MethodDescriptor
import io.grpc.Server
import io.grpc.ServerBuilder
import io.grpc.ServerServiceDefinition
import io.grpc.stub.ClientCalls
import io.grpc.stub.ServerCalls
import java.io.ByteArrayInputStream
import java.io.InputStream
import java.nio.ByteBuffer
import java.util.concurrent.ConcurrentHashMap

/**
 * AI 서버 자리를 채우는 가짜 gRPC 서버.
 *
 * 실제 AI 서버의 proto 계약이 아직 이 저장소에 없어서, 계약과 무관하게 바이트 덩어리를 그대로 받는 unary 호출 하나만 둔다.
 * 직렬화(protobuf)는 빠지지만 HTTP/2 프레이밍·로컬 소켓·스레드 전환 비용은 실제 gRPC와 같다.
 * 진짜 AI 클라이언트가 붙으면 [send] 호출 부분만 실제 stub 호출로 바꾸면 같은 표를 다시 만들 수 있다.
 *
 * 요청 앞 8바이트는 호출 번호다. 서버가 받은 시각을 번호별로 기록해 "보내기 시작 → AI 서버가 받음"을 잴 수 있다.
 */
class AiGrpcMock(private val processingDelayMs: Long = 0) : AutoCloseable {
    /** 호출 번호 → AI 서버가 요청을 다 받은 시각(System.nanoTime). */
    val receivedAtNanos = ConcurrentHashMap<Long, Long>()

    private val server: Server = ServerBuilder.forPort(0)
        .maxInboundMessageSize(MAX_MESSAGE_BYTES)
        .addService(
            ServerServiceDefinition.builder("ai.Mock")
                .addMethod(
                    METHOD,
                    ServerCalls.asyncUnaryCall<ByteArray, ByteArray> { request, observer ->
                        receivedAtNanos[ByteBuffer.wrap(request).long] = System.nanoTime()
                        if (processingDelayMs > 0) Thread.sleep(processingDelayMs)
                        observer.onNext(ByteArray(RESPONSE_BYTES))
                        observer.onCompleted()
                    },
                )
                .build(),
        )
        .build()
        .start()

    val port: Int get() = server.port

    /** [port]로 붙는 클라이언트 채널. 프록시를 끼우려면 다른 포트를 넘긴다. */
    fun channel(port: Int = this.port): ManagedChannel =
        ManagedChannelBuilder.forAddress("127.0.0.1", port).usePlaintext().maxInboundMessageSize(MAX_MESSAGE_BYTES).build()

    /** unary 호출 하나. 응답을 받을 때까지 막힌다. */
    fun send(channel: ManagedChannel, payload: ByteArray): ByteArray =
        ClientCalls.blockingUnaryCall(channel, METHOD, CallOptions.DEFAULT, payload)

    override fun close() {
        server.shutdownNow().awaitTermination(5, java.util.concurrent.TimeUnit.SECONDS)
    }

    companion object {
        private const val MAX_MESSAGE_BYTES = 16 * 1024 * 1024
        private const val RESPONSE_BYTES = 64

        private val marshaller = object : MethodDescriptor.Marshaller<ByteArray> {
            override fun stream(value: ByteArray): InputStream = ByteArrayInputStream(value)
            override fun parse(stream: InputStream): ByteArray = stream.readAllBytes()
        }

        val METHOD: MethodDescriptor<ByteArray, ByteArray> = MethodDescriptor.newBuilder<ByteArray, ByteArray>()
            .setType(MethodDescriptor.MethodType.UNARY)
            .setFullMethodName(MethodDescriptor.generateFullMethodName("ai.Mock", "Process"))
            .setRequestMarshaller(marshaller)
            .setResponseMarshaller(marshaller)
            .build()

        /** 앞 8바이트에 [id]를 넣은 [size]바이트 요청. */
        fun payload(id: Long, size: Int, filler: ByteArray): ByteArray =
            ByteBuffer.allocate(size).putLong(id).put(filler, 0, size - Long.SIZE_BYTES).array()
    }
}
