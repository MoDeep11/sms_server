import wave
from io import BytesIO

import numpy as np
import pytest

from app.audio_service.tts import AI_DIR, DEFAULT_REFERENCE_VOICE, XttsSpeechSynthesizer
from app.interfaces import ModelUnavailableError, RequestContext, SpeechEncoding, SpeechSynthesizer, TranslationMode

CTX = RequestContext("s", "r", TranslationMode.SIGN_TO_SPEECH)


class FakeTTS:
    def tts(self, **kwargs):
        return np.zeros(2400, dtype=np.float32)


def test_wav_is_in_memory_playable_and_has_duration(tmp_path) -> None:
    voice = tmp_path / "voice.wav"
    voice.write_bytes(b"voice")
    tts = XttsSpeechSynthesizer(voice, model=FakeTTS(), sample_rate_hz=24_000)
    assert isinstance(tts, SpeechSynthesizer)
    result = tts.synthesize(CTX, " 안녕하세요 ")
    assert result.encoding is SpeechEncoding.WAV
    assert (result.sample_rate_hz, result.duration_ms) == (24_000, 100)
    with wave.open(BytesIO(result.audio), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) == (1, 2, 24_000, 2400)
    with pytest.raises(ValueError):
        tts.synthesize(CTX, "  ")


def test_missing_reference_voice_is_model_unavailable(tmp_path) -> None:
    with pytest.raises(ModelUnavailableError):
        XttsSpeechSynthesizer(tmp_path / "missing.wav", model=FakeTTS())


def test_empty_environment_uses_default_reference_voice(monkeypatch) -> None:
    monkeypatch.setenv("TTS_REFERENCE_VOICE", "")
    monkeypatch.setattr(type(DEFAULT_REFERENCE_VOICE), "is_file", lambda self: self == DEFAULT_REFERENCE_VOICE)
    synthesizer = XttsSpeechSynthesizer(model=FakeTTS())
    assert synthesizer.reference_voice == DEFAULT_REFERENCE_VOICE.resolve()


def test_relative_reference_voice_is_resolved_from_ai_directory(monkeypatch, tmp_path) -> None:
    relative = "fixtures/voice.wav"
    expected = (AI_DIR / relative).resolve()
    monkeypatch.setattr(type(expected), "is_file", lambda self: self == expected)
    synthesizer = XttsSpeechSynthesizer(relative, model=FakeTTS())
    assert synthesizer.reference_voice == expected


def test_absolute_reference_voice_is_preserved(tmp_path) -> None:
    voice = tmp_path / "absolute.wav"
    voice.write_bytes(b"voice")
    synthesizer = XttsSpeechSynthesizer(voice, model=FakeTTS())
    assert synthesizer.reference_voice == voice.resolve()
