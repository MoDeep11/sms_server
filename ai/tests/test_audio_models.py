"""Opt-in smoke tests that download/load the real models."""

from datetime import datetime, timezone
from io import BytesIO
import wave

import numpy as np
import pytest

from app.audio_service.stt import OpenAISpeechRecognizer
from app.audio_service.tts import OpenAISpeechSynthesizer
from app.interfaces import AudioChunkInput, AudioEncoding, RequestContext, TranslationMode

pytestmark = pytest.mark.model


def _recognize(engine, pcm: bytes, request_id: str):
    ctx = RequestContext("model-test", request_id, TranslationMode.SPEECH_TO_TEXT)
    session = engine.open(ctx)
    try:
        session.feed(AudioChunkInput(1, datetime.now(timezone.utc), AudioEncoding.PCM_S16LE, 16_000, 1, 1000, pcm))
        return session.finalize()
    finally:
        session.close()


def test_korean_tts_stt_round_trip() -> None:
    tts = OpenAISpeechSynthesizer()
    stt = OpenAISpeechRecognizer()
    ctx = RequestContext("model-test", "round-trip", TranslationMode.SIGN_TO_SPEECH)
    result = tts.synthesize(ctx, "응급실 접수는 어디에서 하나요")
    with wave.open(BytesIO(result.audio), "rb") as wav:
        pcm, rate = wav.readframes(wav.getnframes()), wav.getframerate()
    recognition = stt.open(RequestContext("model-test", "round-trip-stt", TranslationMode.SPEECH_TO_TEXT))
    try:
        recognition.feed(AudioChunkInput(1, datetime.now(timezone.utc), AudioEncoding.PCM_S16LE, rate, 1, result.duration_ms, pcm))
        transcript = recognition.finalize()
    finally:
        recognition.close()
    assert transcript.text.strip()


@pytest.mark.parametrize("kind", ["silence", "noise"])
def test_silence_and_white_noise_do_not_crash(kind: str) -> None:
    rng = np.random.default_rng(20)
    samples = np.zeros(16_000, dtype="<i2") if kind == "silence" else rng.integers(-100, 101, 16_000, dtype="<i2")
    result = _recognize(OpenAISpeechRecognizer(), samples.tobytes(), kind)
    assert isinstance(result.text, str)
