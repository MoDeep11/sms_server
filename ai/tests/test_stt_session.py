import threading
import wave
from datetime import datetime, timezone
from io import BytesIO
from types import SimpleNamespace

import pytest

from app.audio_service.stt import OpenAISpeechRecognizer
from app.interfaces import (
    AudioChunkInput,
    AudioEncoding,
    InvalidInputError,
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


class FakeTranscriptions:
    def __init__(self, text=" 안녕하세요 ") -> None:
        self.text = text
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(text=self.text)


def fake_client(transcriptions: FakeTranscriptions):
    return SimpleNamespace(audio=SimpleNamespace(transcriptions=transcriptions))


def audio(sequence=1, *, encoding=AudioEncoding.PCM_S16LE, content=b"\x00\x00" * 320, domain_context=None):
    return AudioChunkInput(sequence, NOW, encoding, 16_000, 1, 20, content, "ko-KR", domain_context)


def test_protocol_request_and_lifecycle() -> None:
    api = FakeTranscriptions()
    engine = OpenAISpeechRecognizer(client=fake_client(api))
    session = engine.open(CTX)
    assert isinstance(engine, SpeechRecognizer)
    assert isinstance(session, SpeechRecognitionSession)
    session.feed(audio(domain_context="응급실"))
    result = session.finalize()
    assert (result.last_sequence, result.text, result.confidence, result.calibrated) == (1, "안녕하세요", None, False)
    request = api.calls[0]
    assert request["model"] == "gpt-4o-transcribe"
    assert request["language"] == "ko"
    assert "응급실" in request["prompt"]
    assert request["file"][0] == "input.wav"
    with wave.open(BytesIO(request["file"][1]), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 16_000)
    with pytest.raises(InvalidStateError):
        session.feed(audio(2))
    session.close()
    session.close()


def test_webm_is_forwarded_without_reencoding() -> None:
    api = FakeTranscriptions("")
    session = OpenAISpeechRecognizer(client=fake_client(api)).open(CTX)
    session.feed(audio(encoding=AudioEncoding.WEBM_OPUS, content=b"webm"))
    session.finalize()
    assert api.calls[0]["file"] == ("input.webm", b"webm")


def test_raw_opus_is_unsupported() -> None:
    session = OpenAISpeechRecognizer(client=fake_client(FakeTranscriptions())).open(CTX)
    with pytest.raises(UnsupportedFormatError):
        session.feed(audio(encoding=AudioEncoding.OPUS))


def test_changed_audio_format_is_invalid() -> None:
    session = OpenAISpeechRecognizer(client=fake_client(FakeTranscriptions())).open(CTX)
    session.feed(audio())
    changed = AudioChunkInput(2, NOW, AudioEncoding.PCM_S16LE, 8_000, 1, 20, b"\x00\x00", "ko-KR")
    with pytest.raises(InvalidInputError):
        session.feed(changed)


def test_unaligned_pcm_is_invalid_at_finalize() -> None:
    session = OpenAISpeechRecognizer(client=fake_client(FakeTranscriptions())).open(CTX)
    session.feed(audio(content=b"x"))
    with pytest.raises(InvalidInputError):
        session.finalize()


def test_close_during_api_call_discards_result() -> None:
    entered = threading.Event()
    release = threading.Event()

    class BlockingTranscriptions(FakeTranscriptions):
        def create(self, **kwargs):
            entered.set()
            release.wait(2)
            return SimpleNamespace(text="late")

    session = OpenAISpeechRecognizer(client=fake_client(BlockingTranscriptions())).open(CTX)
    session.feed(audio())
    outcome = []

    def finalize():
        try:
            outcome.append(session.finalize())
        except BaseException as exc:
            outcome.append(exc)

    worker = threading.Thread(target=finalize)
    worker.start()
    assert entered.wait(1)
    session.close()
    release.set()
    worker.join(2)
    assert isinstance(outcome[0], InvalidStateError)


def test_missing_key_is_model_unavailable(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ModelUnavailableError):
        OpenAISpeechRecognizer()
