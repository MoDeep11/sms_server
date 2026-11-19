"""End-to-end tests against a real grpc.aio server and channel."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import threading
from types import SimpleNamespace
from collections.abc import AsyncIterator

import grpc
import pytest
import pytest_asyncio
from sms.ai.v1 import sms_ai_pb2 as pb
from sms.ai.v1 import sms_ai_pb2_grpc

from app import grpc_main
from app.grpc_main import create_server
from app.interfaces import (
    AiModuleError,
    ConversationTurn,
    GeneratedSentence,
    GlossToken,
    InvalidInputError,
    InvalidStateError,
    ModelUnavailableError,
    ProcessingTimeoutError,
    SignFallbackReason,
    SignHypothesis,
    TRANSLATION_ERROR_RETRYABLE,
    Transcript,
    UnsupportedFormatError,
)
from app.mock_pipeline import default_mock_modules
from app.orchestrator import PipelineModules, TranslationOrchestrator

NOW = "2026-11-05T00:00:00.000Z"


def request(payload, session: str = "session-1", request: str = "request-1") -> pb.StreamRequest:
    message = pb.StreamRequest(session_id=session, request_id=request)
    if isinstance(payload, pb.StartRequest):
        message.start_request.CopyFrom(payload)
    elif isinstance(payload, pb.VideoChunk):
        message.video_chunk.CopyFrom(payload)
    elif isinstance(payload, pb.AudioChunk):
        message.audio_chunk.CopyFrom(payload)
    else:
        message.commit.CopyFrom(payload)
    return message


def start(mode: int) -> pb.StreamRequest:
    return request(pb.StartRequest(mode=mode))


def audio(sequence: int = 1, *, locale: str = "", domain_context: str = "") -> pb.StreamRequest:
    return request(
        pb.AudioChunk(
            sequence=sequence,
            timestamp=NOW,
            captured_at=NOW,
            encoding=pb.AUDIO_ENCODING_PCM_S16LE,
            sample_rate_hz=16_000,
            channels=1,
            duration_ms=100,
            audio_data=b"\x00\x00",
            locale=locale,
            domain_context=domain_context,
        )
    )


def video(sequence: int = 1, *, jpeg_data: bytes = b"jpeg", domain_context: str = "") -> pb.StreamRequest:
    return request(
        pb.VideoChunk(
            sequence=sequence,
            timestamp=NOW,
            fps=15,
            width=640,
            height=480,
            frames=(pb.VideoFrame(frame_index=sequence, captured_at=NOW, jpeg_data=jpeg_data),),
            domain_context=domain_context,
        )
    )


def commit(last_sequence: int = 1) -> pb.StreamRequest:
    return request(pb.Commit(last_sequence=last_sequence, reason=pb.COMMIT_REASON_USER_FINISHED))


@pytest_asyncio.fixture
async def stub() -> AsyncIterator[sms_ai_pb2_grpc.AIServiceStub]:
    server = create_server()
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
    try:
        yield sms_ai_pb2_grpc.AIServiceStub(channel)
    finally:
        await channel.close()
        await server.stop(grace=None)


@pytest.mark.asyncio
async def test_speech_to_text_returns_final_result(stub) -> None:
    response = await stub.TranslateStream(iter((start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT), audio(), commit())))
    assert response.WhichOneof("payload") == "final_result"
    assert response.final_result.text == "안녕하세요"
    assert not response.final_result.HasField("speech")


@pytest.mark.asyncio
async def test_sign_to_speech_returns_text_and_wav(stub) -> None:
    response = await stub.TranslateStream(iter((start(pb.TRANSLATION_MODE_SIGN_TO_SPEECH), video(), commit())))
    assert response.final_result.text == "안녕하세요."
    assert response.final_result.speech.encoding == pb.SPEECH_ENCODING_WAV
    assert response.final_result.speech.audio_data.startswith(b"RIFF")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("messages", "code"),
    [
        ((audio(), commit()), "INVALID_MESSAGE"),
        ((start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT), audio(2), commit(2)), "INVALID_MESSAGE"),
        ((start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT), video(), commit()), "MODE_INPUT_MISMATCH"),
        ((start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT), audio(), commit(2)), "INVALID_MESSAGE"),
        ((start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT), audio(), commit(), commit()), "INVALID_MESSAGE"),
        ((start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT), audio()), "INVALID_MESSAGE"),
    ],
)
async def test_invalid_streams_return_contract_error(stub, messages, code: str) -> None:
    response = await stub.TranslateStream(iter(messages))
    assert response.WhichOneof("payload") == "error"
    assert response.error.code == code


@pytest.mark.asyncio
async def test_changed_request_id_is_rejected(stub) -> None:
    changed = audio()
    changed.request_id = "different"
    response = await stub.TranslateStream(iter((start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT), changed)))
    assert response.error.code == "INVALID_MESSAGE"


async def _requests(*messages: pb.StreamRequest):
    for message in messages:
        yield message


class _FailingSpeechSession:
    def feed(self, chunk) -> None:
        pass

    def finalize(self) -> Transcript:
        raise ModelUnavailableError("mock model unavailable")

    def close(self) -> None:
        pass


class _BlockingSpeechSession:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.closed = threading.Event()

    def feed(self, chunk) -> None:
        pass

    def finalize(self) -> Transcript:
        self.started.set()
        self.closed.wait(timeout=2)
        raise InvalidStateError("cancelled")

    def close(self) -> None:
        self.closed.set()


class _SpeechEngine:
    def __init__(self, session) -> None:
        self.session = session

    def open(self, ctx):
        return self.session


class _TrackedSession:
    def __init__(self) -> None:
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1


class _LandmarkEngine:
    def __init__(self, session) -> None:
        self.session = session

    def open(self, ctx):
        return self.session


class _FailingSignEngine:
    def open(self, ctx):
        raise ModelUnavailableError("sign unavailable")


class _TranscriptSession:
    def __init__(self, transcript: Transcript) -> None:
        self.transcript = transcript

    def feed(self, chunk) -> None:
        pass

    def finalize(self) -> Transcript:
        return self.transcript

    def close(self) -> None:
        pass


class _SignSession:
    def __init__(self, hypothesis: SignHypothesis) -> None:
        self.hypothesis = hypothesis

    def feed(self, sequence, landmarks) -> None:
        pass

    def finalize(self) -> SignHypothesis:
        return self.hypothesis

    def close(self) -> None:
        pass


class _SignEngine:
    def __init__(self, session) -> None:
        self.session = session

    def open(self, ctx):
        return self.session


class _VideoSignSession:
    def __init__(self, hypothesis: SignHypothesis) -> None:
        self.hypothesis = hypothesis
        self.chunks = []
        self.closed = False

    def feed(self, chunk) -> None:
        self.chunks.append(chunk)

    def finalize(self) -> SignHypothesis:
        return self.hypothesis

    def close(self) -> None:
        self.closed = True


class _VideoSignEngine:
    def __init__(self, session: _VideoSignSession) -> None:
        self.session = session

    def open(self, ctx):
        return self.session


class _SynthesizerSpy:
    def __init__(self, delegate) -> None:
        self.delegate = delegate
        self.calls = 0

    def synthesize(self, ctx, text):
        self.calls += 1
        return self.delegate.synthesize(ctx, text)


class _SentenceSpy:
    def __init__(self) -> None:
        self.calls = 0

    def compose(self, ctx, hypothesis, domain_context=None, *, history=()) -> GeneratedSentence:
        self.calls += 1
        return GeneratedSentence("result", hypothesis.glosses)


def _orchestrator(speech_session) -> TranslationOrchestrator:
    landmarks, sign, _, sentence, synthesizer = default_mock_modules()
    return TranslationOrchestrator(
        PipelineModules(landmarks, sign, _SpeechEngine(speech_session), sentence, synthesizer)
    )


@pytest.mark.asyncio
async def test_known_module_error_is_mapped_to_contract_response() -> None:
    response = await _orchestrator(_FailingSpeechSession()).translate(
        _requests(start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT), audio(), commit())
    )
    assert response.error.code == "MODEL_UNAVAILABLE"
    assert response.error.retryable is True


@pytest.mark.asyncio
async def test_rpc_cancellation_closes_active_session() -> None:
    session = _BlockingSpeechSession()
    task = asyncio.create_task(
        _orchestrator(session).translate(
            _requests(start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT), audio(), commit())
        )
    )
    assert await asyncio.to_thread(session.started.wait, 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert session.closed.is_set()


@pytest.mark.asyncio
async def test_client_cancel_while_waiting_for_input_closes_session() -> None:
    """사용자가 입력을 멈춘 채 백엔드가 RPC를 취소해도 열린 세션(CV 스트림 슬롯 등)이 닫혀야 한다.

    핸들러가 다음 메시지를 기다리는 동안 취소되면 CancelledError가 전파되는 중에 정리가 실행된다.
    정리를 `asyncio.to_thread`+gather로 시작하면 이 경우 close가 실행되지 않고 세션이 남았다.
    """
    tracked = threading.Event()

    class _ClosableSession:
        def close(self) -> None:
            tracked.set()

    _, sign, speech, sentence, synthesizer = default_mock_modules()
    server = create_server(
        modules=PipelineModules(_LandmarkEngine(_ClosableSession()), sign, speech, sentence, synthesizer)
    )
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
    try:
        waiting = asyncio.Event()

        async def requests():
            yield start(pb.TRANSLATION_MODE_SIGN_TO_SPEECH)
            await waiting.wait()  # 다음 청크를 보내지 않고 멈춘 사용자

        call = sms_ai_pb2_grpc.AIServiceStub(channel).TranslateStream(requests())
        await asyncio.sleep(0.5)  # 세션이 열리고 핸들러가 다음 메시지를 기다리는 상태가 될 때까지
        call.cancel()
        assert await asyncio.to_thread(tracked.wait, 2), "취소된 RPC의 세션이 닫히지 않았다"
    finally:
        await channel.close()
        await server.stop(grace=None)


@pytest.mark.asyncio
async def test_first_session_is_closed_when_second_open_fails() -> None:
    tracked = _TrackedSession()
    _, _, speech, sentence, synthesizer = default_mock_modules()
    orchestrator = TranslationOrchestrator(
        PipelineModules(_LandmarkEngine(tracked), _FailingSignEngine(), speech, sentence, synthesizer)
    )
    response = await orchestrator.translate(_requests(start(pb.TRANSLATION_MODE_SIGN_TO_SPEECH)))
    assert response.error.code == "MODEL_UNAVAILABLE"
    assert response.error.retryable is True
    assert tracked.close_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_chunk",
    [
        pb.VideoChunk(sequence=1, fps=15, width=640, height=480, frames=(pb.VideoFrame(frame_index=1, captured_at=NOW),)),
        pb.VideoChunk(sequence=1, fps=15, width=640, height=480, frames=(pb.VideoFrame(frame_index=1, jpeg_data=b"jpeg"),)),
        pb.VideoChunk(sequence=1, timestamp="bad", fps=15, width=640, height=480, frames=(pb.VideoFrame(frame_index=1, captured_at=NOW, jpeg_data=b"jpeg"),)),
        pb.VideoChunk(sequence=1, fps=0, width=640, height=480, frames=(pb.VideoFrame(frame_index=1, captured_at=NOW, jpeg_data=b"jpeg"),)),
        pb.VideoChunk(sequence=1, fps=15, width=0, height=480, frames=(pb.VideoFrame(frame_index=1, captured_at=NOW, jpeg_data=b"jpeg"),)),
        pb.VideoChunk(sequence=1, fps=15, width=640, height=0, frames=(pb.VideoFrame(frame_index=1, captured_at=NOW, jpeg_data=b"jpeg"),)),
        pb.VideoChunk(sequence=1, fps=15, width=640, height=480),
        pb.VideoChunk(sequence=1, fps=15, width=640, height=480, frames=(pb.VideoFrame(frame_index=0, captured_at=NOW, jpeg_data=b"jpeg"),)),
    ],
)
async def test_missing_video_fields_are_invalid_message(bad_chunk) -> None:
    response = await TranslationOrchestrator(PipelineModules(*default_mock_modules())).translate(
        _requests(start(pb.TRANSLATION_MODE_SIGN_TO_SPEECH), request(bad_chunk), commit())
    )
    assert response.error.code == "INVALID_MESSAGE"
    assert response.error.retryable is True


@pytest.mark.asyncio
async def test_unspecified_audio_encoding_is_invalid_message() -> None:
    bad = audio().audio_chunk
    bad.encoding = pb.AUDIO_ENCODING_UNSPECIFIED
    response = await TranslationOrchestrator(PipelineModules(*default_mock_modules())).translate(
        _requests(start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT), request(bad), commit())
    )
    assert response.error.code == "INVALID_MESSAGE"
    assert response.error.retryable is True


@pytest.mark.asyncio
async def test_unknown_audio_encoding_is_unsupported_format() -> None:
    bad = audio()
    bad.audio_chunk.encoding = 99
    response = await TranslationOrchestrator(PipelineModules(*default_mock_modules())).translate(
        _requests(start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT), bad, commit())
    )
    assert response.error.code == "UNSUPPORTED_MEDIA_FORMAT"
    assert response.error.retryable is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("timestamp", "not-utc"),
        ("captured_at", ""),
        ("sample_rate_hz", 0),
        ("channels", 0),
        ("duration_ms", 0),
        ("audio_data", b""),
    ],
)
async def test_missing_audio_fields_are_invalid_message(field: str, value) -> None:
    bad = audio()
    setattr(bad.audio_chunk, field, value)
    response = await TranslationOrchestrator(PipelineModules(*default_mock_modules())).translate(
        _requests(start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT), bad, commit())
    )
    assert response.error.code == "INVALID_MESSAGE"
    assert response.error.retryable is True


@pytest.mark.asyncio
@pytest.mark.parametrize(("calibrated", "present"), [(False, False), (True, True)])
async def test_only_calibrated_confidence_is_exposed(calibrated: bool, present: bool) -> None:
    session = _TranscriptSession(Transcript(1, "result", 0.3, calibrated))
    response = await _orchestrator(session).translate(
        _requests(start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT), audio(), commit())
    )
    assert response.final_result.HasField("confidence") is present


@pytest.mark.asyncio
async def test_whitespace_transcript_falls_back() -> None:
    response = await _orchestrator(_TranscriptSession(Transcript(1, "   "))).translate(
        _requests(start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT), audio(), commit())
    )
    assert response.fallback_result.reason == pb.FALLBACK_REASON_POOR_INPUT_QUALITY


@pytest.mark.asyncio
async def test_normal_transcript_is_stripped() -> None:
    response = await _orchestrator(_TranscriptSession(Transcript(1, "  result  "))).translate(
        _requests(start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT), audio(), commit())
    )
    assert response.final_result.text == "result"


@pytest.mark.asyncio
async def test_frame_index_must_increase_across_chunks() -> None:
    second = video(2)
    second.video_chunk.frames[0].frame_index = 1
    response = await TranslationOrchestrator(PipelineModules(*default_mock_modules())).translate(
        _requests(start(pb.TRANSLATION_MODE_SIGN_TO_SPEECH), video(1), second, commit(2))
    )
    assert response.error.code == "INVALID_MESSAGE"


def test_grpc_main_import_does_not_load_model_frameworks() -> None:
    ai_dir = os.path.dirname(os.path.dirname(__file__))
    script = (
        "import app.grpc_main, sys; "
        "heavy={'torch','mediapipe','faster_whisper','TTS','openai','pydantic','av'}; "
        "loaded={name.split('.',1)[0] for name in sys.modules}; "
        "assert heavy.isdisjoint(loaded), heavy & loaded"
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = "src:src/app/generated"
    subprocess.run([sys.executable, "-c", script], cwd=ai_dir, env=environment, check=True)


@pytest.mark.asyncio
async def test_real_server_accepts_five_mib_video_chunk(stub) -> None:
    response = await stub.TranslateStream(
        iter((start(pb.TRANSLATION_MODE_SIGN_TO_SPEECH), video(jpeg_data=b"j" * (5 * 1024 * 1024)), commit()))
    )
    assert response.WhichOneof("payload") == "final_result"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "messages",
    [
        (start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT), start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT)),
        (start(pb.TRANSLATION_MODE_UNSPECIFIED),),
        (start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT), audio(), request(pb.Commit(last_sequence=1))),
        (start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT), pb.StreamRequest(session_id="session-1", request_id="request-1")),
        (start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT), commit()),
        (start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT), audio(), commit(), audio(2)),
    ],
)
async def test_contract_order_errors_are_invalid_message(messages) -> None:
    response = await TranslationOrchestrator(PipelineModules(*default_mock_modules())).translate(_requests(*messages))
    assert response.error.code == "INVALID_MESSAGE"
    assert response.error.retryable is True


@pytest.mark.asyncio
@pytest.mark.parametrize(("session_id", "request_id"), [("", "request-1"), ("session-1", "")])
async def test_empty_identifiers_are_invalid_message(session_id: str, request_id: str) -> None:
    first = start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT)
    first.session_id, first.request_id = session_id, request_id
    response = await TranslationOrchestrator(PipelineModules(*default_mock_modules())).translate(_requests(first))
    assert response.error.code == "INVALID_MESSAGE"
    assert response.error.retryable is True


@pytest.mark.asyncio
async def test_sign_mode_rejects_audio_input() -> None:
    response = await TranslationOrchestrator(PipelineModules(*default_mock_modules())).translate(
        _requests(start(pb.TRANSLATION_MODE_SIGN_TO_SPEECH), audio(), commit())
    )
    assert response.error.code == "MODE_INPUT_MISMATCH"


@pytest.mark.asyncio
async def test_error_echoes_ids_and_contract_retryable_value() -> None:
    response = await TranslationOrchestrator(PipelineModules(*default_mock_modules())).translate(
        _requests(start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT), video())
    )
    assert (response.session_id, response.request_id) == ("session-1", "request-1")
    assert response.error.retryable is False


class _RaisingSpeechSession:
    def __init__(self, error: AiModuleError) -> None:
        self.error = error

    def feed(self, chunk) -> None:
        pass

    def finalize(self):
        raise self.error

    def close(self) -> None:
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        InvalidInputError("invalid media"),
        UnsupportedFormatError("unsupported"),
        ModelUnavailableError("unavailable"),
        ProcessingTimeoutError("timeout"),
        AiModuleError("internal"),
    ],
)
async def test_module_error_retryable_and_ids_follow_contract(error: AiModuleError) -> None:
    response = await _orchestrator(_RaisingSpeechSession(error)).translate(
        _requests(start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT), audio(), commit())
    )
    assert (response.session_id, response.request_id) == ("session-1", "request-1")
    assert response.error.code == error.code
    assert response.error.retryable is TRANSLATION_ERROR_RETRYABLE[error.code]


class _CaptureSpeechSession(_TranscriptSession):
    def __init__(self, transcript: Transcript) -> None:
        super().__init__(transcript)
        self.chunks = []

    def feed(self, chunk) -> None:
        self.chunks.append(chunk)


@pytest.mark.asyncio
async def test_locale_and_domain_are_fixed_to_first_chunk(caplog) -> None:
    session = _CaptureSpeechSession(Transcript(2, "result"))
    with caplog.at_level("WARNING"):
        response = await _orchestrator(session).translate(
            _requests(
                start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT),
                audio(1, locale="ko-KR", domain_context="medical"),
                audio(2, locale="en-US", domain_context="legal"),
                commit(2),
            )
        )
    assert response.WhichOneof("payload") == "final_result"
    assert [(chunk.locale, chunk.domain_context) for chunk in session.chunks] == [
        ("ko-KR", "medical"),
        ("ko-KR", "medical"),
    ]
    assert "ignoring changed locale" in caplog.text
    assert "ignoring changed domain_context" in caplog.text


@pytest.mark.asyncio
async def test_two_requests_in_same_session_can_run_concurrently(stub) -> None:
    def messages(request_id: str):
        items = [start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT), audio(), commit()]
        for item in items:
            item.request_id = request_id
        return iter(items)

    first, second = await asyncio.gather(
        stub.TranslateStream(messages("request-a")),
        stub.TranslateStream(messages("request-b")),
    )
    assert {first.request_id, second.request_id} == {"request-a", "request-b"}
    assert first.WhichOneof("payload") == second.WhichOneof("payload") == "final_result"


@pytest.mark.asyncio
async def test_concurrent_stream_limit_returns_resource_exhausted() -> None:
    blocking = _BlockingSpeechSession()
    landmarks, sign, _, sentence, synthesizer = default_mock_modules()
    modules = PipelineModules(landmarks, sign, _SpeechEngine(blocking), sentence, synthesizer)
    server = create_server(max_concurrent_streams=1, modules=modules)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
    limited_stub = sms_ai_pb2_grpc.AIServiceStub(channel)
    first = asyncio.ensure_future(
        limited_stub.TranslateStream(iter((start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT), audio(), commit())))
    )
    try:
        assert await asyncio.to_thread(blocking.started.wait, 1)
        with pytest.raises(grpc.aio.AioRpcError) as caught:
            await limited_stub.TranslateStream(iter((start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT), audio(), commit())))
        assert caught.value.code() is grpc.StatusCode.RESOURCE_EXHAUSTED
    finally:
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        await channel.close()
        await server.stop(grace=None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("threshold", "confidence", "calibrated", "expected"),
    [
        (None, 0.3, True, "final_result"),
        (0.6, 0.3, True, "fallback_result"),
        (0.6, 0.3, False, "final_result"),
    ],
)
async def test_low_confidence_fallback_requires_threshold_and_calibration(
    threshold, confidence: float, calibrated: bool, expected: str
) -> None:
    response = await TranslationOrchestrator(
        _orchestrator(_TranscriptSession(Transcript(1, "result", confidence, calibrated))).modules,
        low_confidence_threshold=threshold,
    ).translate(_requests(start(pb.TRANSLATION_MODE_SPEECH_TO_TEXT), audio(), commit()))
    assert response.WhichOneof("payload") == expected
    if expected == "fallback_result":
        assert response.fallback_result.reason == pb.FALLBACK_REASON_LOW_CONFIDENCE
        assert response.fallback_result.observed_confidence == pytest.approx(confidence)


@pytest.mark.asyncio
async def test_empty_gloss_falls_back_without_sentence_generator() -> None:
    landmarks, _, speech, _, synthesizer = default_mock_modules()
    sentence = _SentenceSpy()
    modules = PipelineModules(
        landmarks,
        _SignEngine(_SignSession(SignHypothesis(1, ()))),
        speech,
        sentence,
        synthesizer,
    )
    response = await TranslationOrchestrator(modules).translate(
        _requests(start(pb.TRANSLATION_MODE_SIGN_TO_SPEECH), video(), commit())
    )
    assert response.fallback_result.reason == pb.FALLBACK_REASON_POOR_INPUT_QUALITY
    assert sentence.calls == 0


@pytest.mark.asyncio
async def test_video_sign_path_runs_sentence_and_tts_for_normal_result() -> None:
    landmarks, sign, speech, _, synthesizer = default_mock_modules()
    video_session = _VideoSignSession(
        SignHypothesis(1, (GlossToken("안녕", 1, 1),), confidence=.9, calibrated=True)
    )
    sentence = _SentenceSpy()
    synth_spy = _SynthesizerSpy(synthesizer)
    modules = PipelineModules(
        landmarks,
        sign,
        speech,
        sentence,
        synth_spy,
        video_sign=_VideoSignEngine(video_session),
    )

    response = await TranslationOrchestrator(modules).translate(
        _requests(start(pb.TRANSLATION_MODE_SIGN_TO_SPEECH), video(), commit())
    )

    assert response.WhichOneof("payload") == "final_result"
    assert response.final_result.text == "result"
    assert response.final_result.confidence == pytest.approx(.9)
    assert len(video_session.chunks) == 1
    assert sentence.calls == synth_spy.calls == 1
    assert video_session.closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fallback_reason", "proto_reason", "confidence"),
    [
        (SignFallbackReason.LOW_CONFIDENCE, pb.FALLBACK_REASON_LOW_CONFIDENCE, .2),
        (SignFallbackReason.POOR_INPUT_QUALITY, pb.FALLBACK_REASON_POOR_INPUT_QUALITY, None),
    ],
)
async def test_video_sign_fallback_preserves_mapping_and_skips_downstream(
    fallback_reason, proto_reason: int, confidence: float | None
) -> None:
    landmarks, sign, speech, _, synthesizer = default_mock_modules()
    video_session = _VideoSignSession(
        SignHypothesis(
            1,
            (),
            confidence=confidence,
            fallback_reason=fallback_reason,
            fallback_retryable=False,
        )
    )
    sentence = _SentenceSpy()
    synth_spy = _SynthesizerSpy(synthesizer)
    modules = PipelineModules(
        landmarks,
        sign,
        speech,
        sentence,
        synth_spy,
        video_sign=_VideoSignEngine(video_session),
    )

    response = await TranslationOrchestrator(modules).translate(
        _requests(start(pb.TRANSLATION_MODE_SIGN_TO_SPEECH), video(), commit())
    )

    assert response.WhichOneof("payload") == "fallback_result"
    assert response.fallback_result.reason == proto_reason
    assert response.fallback_result.retryable is False
    assert response.fallback_result.HasField("observed_confidence") is (confidence is not None)
    if confidence is not None:
        assert response.fallback_result.observed_confidence == pytest.approx(confidence)
    assert sentence.calls == synth_spy.calls == 0
    assert video_session.closed is True


class _MemoryContext:
    def __init__(self, *, fail: bool = False) -> None:
        self.turns: list[ConversationTurn] = []
        self.fail = fail
        self.load_calls = 0
        self.append_calls = 0

    def load(self, session_id):
        self.load_calls += 1
        if self.fail:
            raise RuntimeError("unavailable")
        return tuple(self.turns)

    def append(self, session_id, turn):
        self.append_calls += 1
        if self.fail:
            raise RuntimeError("unavailable")
        if not any(existing.request_id == turn.request_id for existing in self.turns):
            self.turns.append(turn)

    def clear(self, session_id):
        self.turns.clear()


class _HistorySentence:
    def __init__(self) -> None:
        self.histories = []

    def compose(self, ctx, hypothesis, domain_context=None, *, history=()):
        self.histories.append(tuple(history))
        return GeneratedSentence(f"result-{ctx.request_id}", hypothesis.glosses)


def _sign_messages(request_id: str):
    messages = [start(pb.TRANSLATION_MODE_SIGN_TO_SPEECH), video(), commit()]
    for message in messages:
        message.request_id = request_id
    return messages


@pytest.mark.asyncio
async def test_second_sign_request_receives_first_delivered_turn_as_history() -> None:
    landmarks, _, speech, _, synthesizer = default_mock_modules()
    hypothesis = SignHypothesis(1, (GlossToken("아프다", 1, 1),))
    context = _MemoryContext()
    sentence = _HistorySentence()
    modules = PipelineModules(landmarks, _SignEngine(_SignSession(hypothesis)), speech, sentence, synthesizer, context)
    orchestrator = TranslationOrchestrator(modules)

    first = await orchestrator.translate(_requests(*_sign_messages("request-1")))
    second = await orchestrator.translate(_requests(*_sign_messages("request-2")))

    assert first.WhichOneof("payload") == second.WhichOneof("payload") == "final_result"
    assert sentence.histories[0] == ()
    assert [turn.request_id for turn in sentence.histories[1]] == ["request-1"]
    assert [turn.request_id for turn in context.turns] == ["request-1", "request-2"]


@pytest.mark.asyncio
async def test_retried_request_does_not_receive_its_own_previous_turn() -> None:
    landmarks, _, speech, _, synthesizer = default_mock_modules()
    hypothesis = SignHypothesis(1, (GlossToken("아프다", 1, 1),))
    context = _MemoryContext()
    sentence = _HistorySentence()
    modules = PipelineModules(landmarks, _SignEngine(_SignSession(hypothesis)), speech, sentence, synthesizer, context)
    orchestrator = TranslationOrchestrator(modules)

    await orchestrator.translate(_requests(*_sign_messages("same-request")))
    response = await orchestrator.translate(_requests(*_sign_messages("same-request")))

    assert response.WhichOneof("payload") == "final_result"
    assert sentence.histories == [(), ()]
    assert [turn.request_id for turn in context.turns] == ["same-request"]


@pytest.mark.asyncio
async def test_context_failure_does_not_fail_translation() -> None:
    landmarks, _, speech, sentence, synthesizer = default_mock_modules()
    hypothesis = SignHypothesis(1, (GlossToken("아프다", 1, 1),))
    modules = PipelineModules(
        landmarks, _SignEngine(_SignSession(hypothesis)), speech, sentence, synthesizer, _MemoryContext(fail=True)
    )
    response = await TranslationOrchestrator(modules).translate(_requests(*_sign_messages("request-1")))
    assert response.WhichOneof("payload") == "final_result"


@pytest.mark.asyncio
async def test_tts_failure_does_not_append_context() -> None:
    class _FailingSynthesizer:
        def synthesize(self, ctx, text):
            raise ModelUnavailableError("tts unavailable")

    landmarks, _, speech, sentence, _ = default_mock_modules()
    hypothesis = SignHypothesis(1, (GlossToken("아프다", 1, 1),))
    context = _MemoryContext()
    modules = PipelineModules(
        landmarks, _SignEngine(_SignSession(hypothesis)), speech, sentence, _FailingSynthesizer(), context
    )
    response = await TranslationOrchestrator(modules).translate(_requests(*_sign_messages("request-1")))
    assert response.WhichOneof("payload") == "error"
    assert context.turns == []


@pytest.mark.asyncio
async def test_gloss_fallback_does_not_touch_context() -> None:
    landmarks, _, speech, sentence, synthesizer = default_mock_modules()
    context = _MemoryContext()
    modules = PipelineModules(
        landmarks, _SignEngine(_SignSession(SignHypothesis(1, ()))), speech, sentence, synthesizer, context
    )
    response = await TranslationOrchestrator(modules).translate(_requests(*_sign_messages("request-1")))
    assert response.WhichOneof("payload") == "fallback_result"
    assert context.load_calls == context.append_calls == 0


class _RaisingSentence:
    def __init__(self, error: AiModuleError) -> None:
        self.error = error

    def compose(self, ctx, hypothesis, domain_context=None, *, history=()):
        raise self.error


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [ModelUnavailableError("unavailable"), ProcessingTimeoutError("timeout")])
async def test_sentence_errors_follow_grpc_contract(error: AiModuleError) -> None:
    landmarks, _, speech, _, synthesizer = default_mock_modules()
    hypothesis = SignHypothesis(1, (GlossToken("아프다", 1, 1),))
    modules = PipelineModules(
        landmarks,
        _SignEngine(_SignSession(hypothesis)),
        speech,
        _RaisingSentence(error),
        synthesizer,
    )
    response = await TranslationOrchestrator(modules).translate(
        _requests(start(pb.TRANSLATION_MODE_SIGN_TO_SPEECH), video(), commit())
    )
    assert response.error.code == error.code
    assert response.error.retryable is True


@pytest.mark.parametrize("audio_backend", ["mock", "real"])
@pytest.mark.parametrize("llm_backend", ["mock", "real"])
def test_audio_and_llm_backends_are_independent(monkeypatch, audio_backend: str, llm_backend: str) -> None:
    class FakeGenerator:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

    class FakeSpeech:
        def __init__(self, **kwargs) -> None:
            pass

    class FakeSynthesizer:
        pass

    monkeypatch.setitem(
        sys.modules,
        "app.llm_service.sentence",
        SimpleNamespace(OpenAISentenceGenerator=FakeGenerator),
    )
    monkeypatch.setitem(
        sys.modules,
        "app.audio_service.stt",
        SimpleNamespace(OpenAISpeechRecognizer=FakeSpeech),
    )
    monkeypatch.setitem(
        sys.modules,
        "app.audio_service.tts",
        SimpleNamespace(OpenAISpeechSynthesizer=FakeSynthesizer),
    )
    monkeypatch.setenv("AI_AUDIO_BACKEND", audio_backend)
    monkeypatch.setenv("AI_LLM_BACKEND", llm_backend)
    monkeypatch.setenv("OPENAI_TIMEOUT_SECONDS", "4.5")
    monkeypatch.setenv("OPENAI_MAX_RETRIES", "0")
    modules = grpc_main._default_modules()

    assert isinstance(modules.sentence, FakeGenerator) is (llm_backend == "real")
    assert isinstance(modules.speech, FakeSpeech) is (audio_backend == "real")
    assert isinstance(modules.synthesizer, FakeSynthesizer) is (audio_backend == "real")
    if llm_backend == "real":
        assert modules.sentence.kwargs["timeout"] == 4.5
        assert modules.sentence.kwargs["max_retries"] == 0


def test_invalid_llm_backend_fails_clearly(monkeypatch) -> None:
    monkeypatch.setenv("AI_AUDIO_BACKEND", "mock")
    monkeypatch.setenv("AI_LLM_BACKEND", "invalid")

    with pytest.raises(ValueError, match="AI_LLM_BACKEND must be 'mock' or 'real'"):
        grpc_main._default_modules()


@pytest.mark.parametrize(("name", "value"), [("OPENAI_TIMEOUT_SECONDS", "0"), ("OPENAI_MAX_RETRIES", "-1")])
def test_invalid_llm_numeric_configuration(monkeypatch, name: str, value: str) -> None:
    monkeypatch.setenv("AI_AUDIO_BACKEND", "mock")
    monkeypatch.setenv("AI_LLM_BACKEND", "real")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        grpc_main._default_modules()


@pytest.mark.asyncio
@pytest.mark.parametrize(("calibrated", "present"), [(False, False), (True, True)])
async def test_sign_result_exposes_only_calibrated_confidence(calibrated: bool, present: bool) -> None:
    landmarks, _, speech, sentence, synthesizer = default_mock_modules()
    hypothesis = SignHypothesis(
        1,
        (GlossToken("hello", 1, 1),),
        confidence=0.3,
        calibrated=calibrated,
    )
    modules = PipelineModules(landmarks, _SignEngine(_SignSession(hypothesis)), speech, sentence, synthesizer)
    response = await TranslationOrchestrator(modules).translate(
        _requests(start(pb.TRANSLATION_MODE_SIGN_TO_SPEECH), video(), commit())
    )
    assert response.final_result.HasField("confidence") is present


@pytest.mark.parametrize("value", ["invalid", "-0.1", "1.1"])
def test_invalid_low_confidence_threshold_fails_clearly(monkeypatch, value: str) -> None:
    monkeypatch.setenv("LOW_CONFIDENCE_THRESHOLD", value)
    with pytest.raises(ValueError, match="LOW_CONFIDENCE_THRESHOLD"):
        create_server()
