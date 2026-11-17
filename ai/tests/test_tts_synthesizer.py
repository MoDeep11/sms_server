import wave
from io import BytesIO
from types import SimpleNamespace

import pytest

from app.audio_service.tts import OpenAISpeechSynthesizer
from app.interfaces import ModelUnavailableError, RequestContext, SpeechEncoding, SpeechSynthesizer, TranslationMode

CTX = RequestContext("s", "r", TranslationMode.SIGN_TO_SPEECH)


def wav_bytes() -> bytes:
    output = BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24_000)
        wav.writeframes(b"\x00\x00" * 2_400)
    return output.getvalue()


class FakeResponse:
    def __init__(self, audio: bytes) -> None:
        self.audio = audio

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.audio


class FakeSpeech:
    def __init__(self, audio: bytes) -> None:
        self.audio = audio
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return FakeResponse(self.audio)


def fake_client(speech: FakeSpeech):
    return SimpleNamespace(audio=SimpleNamespace(speech=SimpleNamespace(with_streaming_response=speech)))


def test_wav_response_and_request() -> None:
    api = FakeSpeech(wav_bytes())
    synthesizer = OpenAISpeechSynthesizer(client=fake_client(api))
    assert isinstance(synthesizer, SpeechSynthesizer)
    result = synthesizer.synthesize(CTX, " 안녕하세요 ")
    assert result.encoding is SpeechEncoding.WAV
    assert (result.sample_rate_hz, result.duration_ms) == (24_000, 100)
    assert api.calls[0]["model"] == "gpt-4o-mini-tts"
    assert api.calls[0]["voice"] == "coral"
    assert api.calls[0]["input"] == "안녕하세요"


def test_empty_text_is_rejected() -> None:
    synthesizer = OpenAISpeechSynthesizer(client=fake_client(FakeSpeech(wav_bytes())))
    with pytest.raises(ValueError):
        synthesizer.synthesize(CTX, "  ")


def test_invalid_wav_is_model_unavailable() -> None:
    synthesizer = OpenAISpeechSynthesizer(client=fake_client(FakeSpeech(b"invalid")))
    with pytest.raises(ModelUnavailableError):
        synthesizer.synthesize(CTX, "안녕하세요")


def test_missing_key_is_model_unavailable(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ModelUnavailableError):
        OpenAISpeechSynthesizer()
