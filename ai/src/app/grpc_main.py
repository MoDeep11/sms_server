"""Executable grpc.aio server entrypoint."""

from __future__ import annotations

import asyncio
import logging
import os
import signal

import grpc
from sms.ai.v1 import sms_ai_pb2_grpc

from app.grpc_service import AIService
from app.mock_pipeline import default_mock_modules
from app.orchestrator import PipelineModules, TranslationOrchestrator

MAX_MESSAGE_BYTES = 8 * 1024 * 1024


def create_server(
    *,
    max_concurrent_streams: int | None = None,
    modules: PipelineModules | None = None,
    low_confidence_threshold: float | None = None,
) -> grpc.aio.Server:
    if max_concurrent_streams is None:
        max_concurrent_streams = _positive_int_env("MAX_CONCURRENT_STREAMS", 32)
    threshold = low_confidence_threshold
    if threshold is None:
        threshold = _confidence_env()
    elif not 0.0 <= threshold <= 1.0:
        raise ValueError("low_confidence_threshold must be between 0.0 and 1.0")
    server = grpc.aio.server(
        maximum_concurrent_rpcs=max_concurrent_streams,
        options=(
            ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
            ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
        )
    )
    modules = modules or _default_modules()
    sms_ai_pb2_grpc.add_AIServiceServicer_to_server(
        AIService(TranslationOrchestrator(modules, threshold)), server
    )
    return server


def _default_modules() -> PipelineModules:
    audio_backend = os.getenv("AI_AUDIO_BACKEND", "mock").strip().lower()
    llm_backend = os.getenv("AI_LLM_BACKEND", "mock").strip().lower()
    sign_backend = os.getenv("AI_SIGN_BACKEND", "mock").strip().lower()
    if audio_backend not in {"mock", "real"}:
        raise ValueError("AI_AUDIO_BACKEND must be 'mock' or 'real'")
    if llm_backend not in {"mock", "real"}:
        raise ValueError("AI_LLM_BACKEND must be 'mock' or 'real'")
    if sign_backend not in {"mock", "real"}:
        raise ValueError("AI_SIGN_BACKEND must be 'mock' or 'real'")

    landmarks, sign, speech, sentence, synthesizer = default_mock_modules()
    from app.context_service.null import NullContextStore

    context = NullContextStore()

    if audio_backend == "real":
        # Keep the OpenAI SDK out of grpc_main's import path. Engines load only
        # when a server is explicitly assembled with the real audio backend.
        from app.audio_service.stt import OpenAISpeechRecognizer
        from app.audio_service.tts import OpenAISpeechSynthesizer

        speech = OpenAISpeechRecognizer()
        synthesizer = OpenAISpeechSynthesizer()

    if llm_backend == "real":
        from app.llm_service.sentence import OpenAISentenceGenerator
        from app.llm_service.settings import OpenAISettings

        settings = OpenAISettings.from_env()
        sentence = OpenAISentenceGenerator(
            api_key=settings.api_key,
            model=settings.model,
            timeout=settings.timeout,
            max_retries=settings.max_retries,
        )

    if os.getenv("REDIS_HOST", "").strip():
        # Keep redis-py out of grpc_main's import path unless context is enabled.
        from app.context_service.settings import RedisSettings
        from app.context_service.store import RedisContextStore

        context = RedisContextStore(RedisSettings.from_env())

    video_sign = None
    if sign_backend == "real":
        from app.sign_service.client import CvSignRecognizer
        from app.sign_service.settings import CvSettings

        video_sign = CvSignRecognizer(CvSettings.from_env())

    return PipelineModules(landmarks, sign, speech, sentence, synthesizer, context, video_sign)


async def serve() -> None:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
    host = os.getenv("GRPC_HOST", "0.0.0.0")
    port = int(os.getenv("GRPC_PORT", "50051"))
    server = create_server()
    server.add_insecure_port(f"{host}:{port}")
    await server.start()
    logging.getLogger(__name__).info("AI gRPC server listening on %s:%d", host, port)
    stopped = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, stopped.set)
    try:
        await stopped.wait()
    finally:
        await server.stop(grace=5)


def _positive_int_env(name: str, default: int) -> int:
    raw = os.getenv(name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}")
    return value


def _confidence_env() -> float | None:
    raw = os.getenv("LOW_CONFIDENCE_THRESHOLD", "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"LOW_CONFIDENCE_THRESHOLD must be a number between 0.0 and 1.0, got {raw!r}") from exc
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"LOW_CONFIDENCE_THRESHOLD must be between 0.0 and 1.0, got {raw!r}")
    return value


if __name__ == "__main__":
    asyncio.run(serve())
