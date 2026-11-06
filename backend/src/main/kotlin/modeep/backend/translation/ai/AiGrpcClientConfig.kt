package modeep.backend.translation.ai

import modeep.contracts.ai.v1.AIServiceGrpc
import org.springframework.context.annotation.Configuration
import org.springframework.grpc.client.ImportGrpcClients

/**
 * `spring.grpc.client.channel.ai` 채널에 붙는 AI 서버 stub을 등록한다.
 *
 * `TranslateStream`은 클라이언트 스트리밍이라 blocking stub으로는 호출할 수 없어 async stub만 쓴다.
 */
@Configuration
@ImportGrpcClients(target = "ai", types = [AIServiceGrpc.AIServiceStub::class])
class AiGrpcClientConfig
