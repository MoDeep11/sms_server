import threading
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from app.audio_service.stt import WhisperSpeechRecognizer
from app.interfaces import (
    AudioChunkInput,
    AudioEncoding,
    InvalidStateError,
    ModelUnavailableError,
    RequestContext,
    SpeechRecognitionSession,
    SpeechRecognizer,
    TranslationMode,
    UnsupportedFormatError,
)

NOW = datetime(2026, 11, 11, tzinfo=timezone.utc)
CTX = RequestContext("s", "r", TranslationMode.SPEECH_TO_TEXT)


class FakeWhisper:
    def __init__(self, segments=None):
        self.segments = segments if segments is not None else [SimpleNamespace(text=" 안녕하세요 ", avg_logprob=-0.2, start=0, end=1)]
        self.kwargs = None

    def transcribe(self, audio, **kwargs):
        self.audio = audio
        self.kwargs = kwargs
        return iter(self.segments), object()


def audio(sequence=1, domain_context=None, locale="ko-KR"):
    return AudioChunkInput(sequence, NOW, AudioEncoding.PCM_S16LE, 16_000, 1, 20, np.zeros(320, dtype="<i2").tobytes(), locale, domain_context)


def test_protocol_result_confidence_and_lifecycle() -> None:
    fake = FakeWhisper()
    engine = WhisperSpeechRecognizer(model=fake)
    session = engine.open(CTX)
    assert isinstance(engine, SpeechRecognizer)
    assert isinstance(session, SpeechRecognitionSession)
    session.feed(audio(domain_context="응급실"))
    result = session.finalize()
    assert (result.last_sequence, result.text, result.calibrated) == (1, "안녕하세요", False)
    assert result.confidence == pytest.approx(np.exp(-0.2))
    assert fake.kwargs["language"] == "ko"
    assert "응급실" in fake.kwargs["initial_prompt"]
    with pytest.raises(InvalidStateError):
        session.feed(audio(2))
    session.close()
    session.close()
    with pytest.raises(InvalidStateError):
        session.finalize()


def test_empty_result_has_no_invented_confidence() -> None:
    session = WhisperSpeechRecognizer(model=FakeWhisper([])).open(CTX)
    session.feed(audio())
    result = session.finalize()
    assert result.text == "" and result.confidence is None and not result.calibrated


@pytest.mark.parametrize("locale", ["ko-KR", "ko_KR"])
def test_locale_is_normalized_on_first_feed(locale: str) -> None:
    fake = FakeWhisper([])
    session = WhisperSpeechRecognizer(model=fake, supported_languages={"ko"}).open(CTX)
    session.feed(audio(locale=locale))
    session.finalize()
    assert fake.kwargs["language"] == "ko"


@pytest.mark.parametrize("locale", ["und", "kor"])
def test_unsupported_locale_fails_on_first_feed(locale: str) -> None:
    session = WhisperSpeechRecognizer(model=FakeWhisper(), supported_languages={"ko", "en"}).open(CTX)
    with pytest.raises(UnsupportedFormatError):
        session.feed(audio(locale=locale))


def test_close_from_other_thread_interrupts_segment_consumption() -> None:
    entered = threading.Event()
    release = threading.Event()

    def segments():
        entered.set()
        yield SimpleNamespace(text="one", avg_logprob=-0.1, start=0, end=1)
        release.wait(2)
        yield SimpleNamespace(text="two", avg_logprob=-0.1, start=1, end=2)

    session = WhisperSpeechRecognizer(model=FakeWhisper(segments())).open(CTX)
    session.feed(audio())
    outcome = []
    worker = threading.Thread(target=lambda: _capture(outcome, session.finalize))
    worker.start()
    assert entered.wait(1)
    session.close()
    release.set()
    worker.join(2)
    assert isinstance(outcome[0], InvalidStateError)


def test_close_while_waiting_for_inference_lock_skips_transcribe() -> None:
    fake = FakeWhisper()
    engine = WhisperSpeechRecognizer(model=fake)
    session = engine.open(CTX)
    session.feed(audio())
    engine._inference_lock.acquire()
    outcome = []
    worker = threading.Thread(target=lambda: _capture(outcome, session.finalize))
    worker.start()
    try:
        # active_lock being held proves finalize has passed its entry checks.
        for _ in range(100):
            if session._active_lock.locked():
                break
            threading.Event().wait(0.01)
        assert session._active_lock.locked()
        session.close()
    finally:
        engine._inference_lock.release()
    worker.join(2)
    assert isinstance(outcome[0], InvalidStateError)
    assert fake.kwargs is None


def test_close_during_feed_releases_decoder_buffers() -> None:
    session = WhisperSpeechRecognizer(model=FakeWhisper()).open(CTX)
    entered = threading.Event()
    release = threading.Event()
    original_feed = session._decoder.feed

    def blocking_feed(chunk):
        entered.set()
        release.wait(2)
        original_feed(chunk)

    session._decoder.feed = blocking_feed
    worker = threading.Thread(target=lambda: session.feed(audio()))
    worker.start()
    assert entered.wait(1)
    session.close()
    release.set()
    worker.join(2)
    assert not worker.is_alive()
    assert session._decoder._pcm == []


def _capture(outcome, call):
    try:
        outcome.append(call())
    except BaseException as exc:
        outcome.append(exc)


def test_model_load_failure_is_contract_error(monkeypatch) -> None:
    import builtins

    original = builtins.__import__

    def fail(name, *args, **kwargs):
        if name == "ctranslate2":
            raise RuntimeError("unavailable")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail)
    with pytest.raises(ModelUnavailableError):
        WhisperSpeechRecognizer()
