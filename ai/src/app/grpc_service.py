"""gRPC service adapter."""

from sms.ai.v1 import sms_ai_pb2_grpc

from app.orchestrator import TranslationOrchestrator


class AIService(sms_ai_pb2_grpc.AIServiceServicer):
    def __init__(self, orchestrator: TranslationOrchestrator) -> None:
        self.orchestrator = orchestrator

    async def TranslateStream(self, request_iterator, context):  # noqa: N802 - generated RPC name
        return await self.orchestrator.translate(request_iterator)
