"""Request validation and orchestration for one TranslateStream RPC."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import AsyncIterable

from app.interfaces import (
    AiModuleError,
    AudioChunkInput,
    AudioEncoding,
    ConversationContextStore,
    ConversationTurn,
    JpegFrame,
    LandmarkExtractor,
    RequestContext,
    SentenceGenerator,
    SignRecognizer,
    SignFallbackReason,
    VideoSignRecognizer,
    SpeechRecognizer,
    SpeechSynthesizer,
    TranslationMode,
    VideoChunkInput,
)
from app.context_service.null import NullContextStore
from sms.ai.v1 import sms_ai_pb2 as pb

LOGGER = logging.getLogger(__name__)
FALLBACK_MESSAGE = "입력 품질이 충분하지 않습니다. 다시 시도해 주세요."


def _close_quietly(session: object) -> None:
    try:
        session.close()  # type: ignore[attr-defined]
    except Exception:
        LOGGER.exception("session close failed")


async def _close_sessions(sessions: list[object]) -> None:
    """열린 세션을 모두 닫는다. RPC가 취소된 뒤에도 닫기가 반드시 실행되도록 먼저 제출한다.

    클라이언트가 RPC를 취소하면 이 코루틴은 CancelledError가 전파되는 중에 실행되고, 이어서 한 번 더 취소될 수 있다.
    `asyncio.to_thread`를 gather로 감싸는 방식은 작업이 시작되기 전에 취소되면 close가 아예 실행되지 않아
    CV 스트림 같은 외부 자원이 닫히지 않은 채 남았다. 스레드에는 즉시 제출하고, 그 완료만 기다린다.
    """
    loop = asyncio.get_running_loop()
    closers = [loop.run_in_executor(None, _close_quietly, session) for session in reversed(sessions)]
    if closers:
        await asyncio.shield(asyncio.gather(*closers))


class RequestValidationError(Exception):
    def __init__(self, message: str, code: str = "INVALID_MESSAGE", retryable: bool | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = (code == "INVALID_MESSAGE") if retryable is None else retryable


@dataclass(slots=True)
class PipelineModules:
    landmarks: LandmarkExtractor
    sign: SignRecognizer
    speech: SpeechRecognizer
    sentence: SentenceGenerator
    synthesizer: SpeechSynthesizer
    context: ConversationContextStore = field(default_factory=NullContextStore)
    video_sign: VideoSignRecognizer | None = None


class TranslationOrchestrator:
    def __init__(self, modules: PipelineModules, low_confidence_threshold: float | None = None) -> None:
        self.modules = modules
        self.low_confidence_threshold = low_confidence_threshold

    async def translate(self, requests: AsyncIterable[pb.StreamRequest]) -> pb.StreamResponse:
        session_id = ""
        request_id = ""
        ctx: RequestContext | None = None
        sessions: list[object] = []
        expected_sequence = 1
        first_locale: str | None = None
        first_domain: str | None = None
        committed = False
        commit_started: float | None = None
        last_frame_index = 0

        try:
            async for request in requests:
                payload = request.WhichOneof("payload")
                if not request.session_id or not request.request_id:
                    raise RequestValidationError("session_id and request_id are required")
                if not session_id:
                    session_id, request_id = request.session_id, request.request_id
                elif (request.session_id, request.request_id) != (session_id, request_id):
                    raise RequestValidationError("session_id and request_id must remain unchanged")

                if payload == "start_request":
                    if ctx is not None:
                        raise RequestValidationError("start_request must appear exactly once and first")
                    mode = _translation_mode(request.start_request.mode)
                    ctx = RequestContext(session_id, request_id, mode)
                    if mode is TranslationMode.SIGN_TO_SPEECH:
                        if self.modules.video_sign is not None:
                            sessions.append(await asyncio.to_thread(self.modules.video_sign.open, ctx))
                        else:
                            sessions.append(await asyncio.to_thread(self.modules.landmarks.open, ctx))
                            sessions.append(await asyncio.to_thread(self.modules.sign.open, ctx))
                    else:
                        sessions.append(await asyncio.to_thread(self.modules.speech.open, ctx))
                    continue

                if ctx is None:
                    raise RequestValidationError("the first message must be start_request")
                if committed:
                    raise RequestValidationError("no message is allowed after commit")

                if payload == "video_chunk":
                    if ctx.mode is not TranslationMode.SIGN_TO_SPEECH:
                        raise RequestValidationError("video input does not match translation mode", "MODE_INPUT_MISMATCH")
                    chunk, first_domain, last_frame_index = _video_input(
                        request.video_chunk, expected_sequence, first_domain, last_frame_index
                    )
                    if self.modules.video_sign is not None:
                        await asyncio.to_thread(sessions[0].feed, chunk)
                    else:
                        landmarks = await asyncio.to_thread(sessions[0].extract, chunk)
                        await asyncio.to_thread(sessions[1].feed, chunk.sequence, landmarks)
                    expected_sequence += 1
                elif payload == "audio_chunk":
                    if ctx.mode is not TranslationMode.SPEECH_TO_TEXT:
                        raise RequestValidationError("audio input does not match translation mode", "MODE_INPUT_MISMATCH")
                    chunk, first_locale, first_domain = _audio_input(
                        request.audio_chunk, expected_sequence, first_locale, first_domain
                    )
                    await asyncio.to_thread(sessions[0].feed, chunk)
                    expected_sequence += 1
                elif payload == "commit":
                    if request.commit.reason == pb.COMMIT_REASON_UNSPECIFIED:
                        raise RequestValidationError("commit reason must be specified")
                    if expected_sequence == 1:
                        raise RequestValidationError("at least one media chunk is required")
                    if request.commit.last_sequence != expected_sequence - 1:
                        raise RequestValidationError("commit last_sequence does not match the final chunk")
                    committed = True
                    commit_started = time.perf_counter()
                else:
                    raise RequestValidationError("request payload is required")

            if not committed or ctx is None or commit_started is None:
                raise RequestValidationError("stream ended without commit")
            return await self._finalize(ctx, sessions, first_domain, commit_started)
        except RequestValidationError as exc:
            return _error(session_id, request_id, exc.code, str(exc), exc.retryable)
        except AiModuleError as exc:
            return _error(session_id, request_id, exc.code, str(exc), exc.retryable)
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.exception(
                "unexpected pipeline failure",
                extra={"session_id": session_id, "request_id": request_id},
            )
            return _error(session_id, request_id, "INTERNAL_ERROR", "unexpected pipeline failure", False)
        finally:
            await _close_sessions(sessions)

    async def _finalize(
        self,
        ctx: RequestContext,
        sessions: list[object],
        domain_context: str | None,
        started: float,
    ) -> pb.StreamResponse:
        if ctx.mode is TranslationMode.SPEECH_TO_TEXT:
            transcript = await asyncio.to_thread(sessions[0].finalize)
            text = transcript.text.strip()
            fallback = self._fallback(text, transcript.confidence, transcript.calibrated)
            if fallback:
                return pb.StreamResponse(session_id=ctx.session_id, request_id=ctx.request_id, fallback_result=fallback)
            result = pb.FinalResult(text=text, processing_latency_ms=_elapsed_ms(started))
            if transcript.confidence is not None and transcript.calibrated:
                result.confidence = transcript.confidence
            return pb.StreamResponse(session_id=ctx.session_id, request_id=ctx.request_id, final_result=result)

        sign_session = sessions[0] if self.modules.video_sign is not None else sessions[1]
        hypothesis = await asyncio.to_thread(sign_session.finalize)
        if hypothesis.fallback_reason is not None:
            reason = (
                pb.FALLBACK_REASON_LOW_CONFIDENCE
                if hypothesis.fallback_reason is SignFallbackReason.LOW_CONFIDENCE
                else pb.FALLBACK_REASON_POOR_INPUT_QUALITY
            )
            retryable = hypothesis.fallback_retryable
            fallback = pb.FallbackResult(
                reason=reason,
                message=FALLBACK_MESSAGE,
                retryable=True if retryable is None else retryable,
            )
            if hypothesis.confidence is not None:
                fallback.observed_confidence = hypothesis.confidence
            return pb.StreamResponse(session_id=ctx.session_id, request_id=ctx.request_id, fallback_result=fallback)
        fallback = self._fallback(bool(hypothesis.tokens), hypothesis.confidence, hypothesis.calibrated)
        if fallback:
            return pb.StreamResponse(session_id=ctx.session_id, request_id=ctx.request_id, fallback_result=fallback)
        history = await self._load_context(ctx)
        sentence = await asyncio.to_thread(
            self.modules.sentence.compose,
            ctx,
            hypothesis,
            domain_context,
            history=history,
        )
        audio = await asyncio.to_thread(self.modules.synthesizer.synthesize, ctx, sentence.text)
        await self._append_context(
            ctx,
            ConversationTurn(ctx.request_id, hypothesis.glosses, sentence.text, datetime.now(timezone.utc)),
        )
        result = pb.FinalResult(
            text=sentence.text,
            speech=pb.SpeechOutput(
                encoding=pb.SPEECH_ENCODING_WAV,
                audio_data=audio.audio,
                duration_ms=audio.duration_ms,
            ),
            processing_latency_ms=_elapsed_ms(started),
        )
        if hypothesis.confidence is not None and hypothesis.calibrated:
            result.confidence = hypothesis.confidence
        return pb.StreamResponse(session_id=ctx.session_id, request_id=ctx.request_id, final_result=result)

    async def _load_context(self, ctx: RequestContext) -> tuple[ConversationTurn, ...]:
        try:
            history = await asyncio.to_thread(self.modules.context.load, ctx.session_id)
            return tuple(turn for turn in history if turn.request_id != ctx.request_id)
        except Exception as exc:
            LOGGER.warning(
                "conversation context load failed session_id=%s request_id=%s exception=%s",
                ctx.session_id,
                ctx.request_id,
                type(exc).__name__,
            )
            return ()

    async def _append_context(self, ctx: RequestContext, turn: ConversationTurn) -> None:
        try:
            await asyncio.to_thread(self.modules.context.append, ctx.session_id, turn)
        except Exception as exc:
            LOGGER.warning(
                "conversation context append failed session_id=%s request_id=%s exception=%s",
                ctx.session_id,
                ctx.request_id,
                type(exc).__name__,
            )

    def _fallback(self, has_result: object, confidence: float | None, calibrated: bool) -> pb.FallbackResult | None:
        if not has_result:
            return pb.FallbackResult(
                reason=pb.FALLBACK_REASON_POOR_INPUT_QUALITY,
                message=FALLBACK_MESSAGE,
                retryable=True,
            )
        threshold = self.low_confidence_threshold
        if threshold is not None and calibrated and confidence is not None and confidence < threshold:
            return pb.FallbackResult(
                reason=pb.FALLBACK_REASON_LOW_CONFIDENCE,
                observed_confidence=confidence,
                message=FALLBACK_MESSAGE,
                retryable=True,
            )
        return None


def _translation_mode(value: int) -> TranslationMode:
    if value == pb.TRANSLATION_MODE_SIGN_TO_SPEECH:
        return TranslationMode.SIGN_TO_SPEECH
    if value == pb.TRANSLATION_MODE_SPEECH_TO_TEXT:
        return TranslationMode.SPEECH_TO_TEXT
    raise RequestValidationError("translation mode must be specified")


def _video_input(
    message: pb.VideoChunk,
    expected: int,
    fixed_domain: str | None,
    last_frame_index: int,
) -> tuple[VideoChunkInput, str | None, int]:
    _sequence(message.sequence, expected)
    domain = message.domain_context or None
    if expected > 1 and domain != fixed_domain:
        LOGGER.warning("ignoring changed domain_context")
        domain = fixed_domain
    elif expected == 1:
        fixed_domain = domain
    try:
        _utc(message.timestamp)
        frames = tuple(JpegFrame(frame.frame_index, _utc(frame.captured_at), frame.jpeg_data) for frame in message.frames)
        if frames and frames[0].frame_index <= last_frame_index:
            raise ValueError("frame_index must increase across video chunks")
        enabled = message.non_manual_features_enabled if message.HasField("non_manual_features_enabled") else True
        chunk = VideoChunkInput(message.sequence, message.width, message.height, message.fps, frames, enabled, domain)
        return chunk, fixed_domain, frames[-1].frame_index
    except ValueError as exc:
        raise RequestValidationError(str(exc)) from exc


def _audio_input(
    message: pb.AudioChunk,
    expected: int,
    fixed_locale: str | None,
    fixed_domain: str | None,
) -> tuple[AudioChunkInput, str, str | None]:
    _sequence(message.sequence, expected)
    encoding_values = {
        pb.AUDIO_ENCODING_WEBM_OPUS: AudioEncoding.WEBM_OPUS,
        pb.AUDIO_ENCODING_OPUS: AudioEncoding.OPUS,
        pb.AUDIO_ENCODING_PCM_S16LE: AudioEncoding.PCM_S16LE,
    }
    if message.encoding == pb.AUDIO_ENCODING_UNSPECIFIED:
        raise RequestValidationError("audio encoding must be specified")
    if message.encoding not in encoding_values:
        raise RequestValidationError("audio encoding is unsupported", "UNSUPPORTED_MEDIA_FORMAT")
    locale = message.locale or "ko-KR"
    domain = message.domain_context or None
    if expected > 1 and locale != fixed_locale:
        LOGGER.warning("ignoring changed locale")
        locale = fixed_locale
    elif expected == 1:
        fixed_locale = locale
    if expected > 1 and domain != fixed_domain:
        LOGGER.warning("ignoring changed domain_context")
        domain = fixed_domain
    elif expected == 1:
        fixed_domain = domain
    try:
        _utc(message.timestamp)
        chunk = AudioChunkInput(
            message.sequence,
            _utc(message.captured_at),
            encoding_values[message.encoding],
            message.sample_rate_hz,
            message.channels,
            message.duration_ms,
            message.audio_data,
            locale,
            domain,
        )
        return chunk, fixed_locale or locale, fixed_domain
    except ValueError as exc:
        raise RequestValidationError(str(exc)) from exc


def _sequence(actual: int, expected: int) -> None:
    if actual != expected:
        raise RequestValidationError(f"chunk sequence must be {expected}, got {actual}")


def _utc(value: str) -> datetime:
    try:
        if not value or not value.endswith("Z"):
            raise ValueError
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
        if parsed.utcoffset() != timezone.utc.utcoffset(parsed):
            raise ValueError
        return parsed
    except ValueError as exc:
        raise ValueError("timestamp must be an ISO 8601 UTC value ending in Z") from exc


def _elapsed_ms(started: float) -> int:
    return max(0, int((time.perf_counter() - started) * 1000))


def _error(session_id: str, request_id: str, code: str, message: str, retryable: bool) -> pb.StreamResponse:
    return pb.StreamResponse(
        session_id=session_id,
        request_id=request_id,
        error=pb.TranslationError(code=code, message=message, retryable=retryable),
    )
