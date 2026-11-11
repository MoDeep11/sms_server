from datetime import datetime, timezone

import numpy as np
import pytest

from app.audio_service.audio_decode import AudioStreamDecoder, decode_pcm_s16le
from app.interfaces import AudioChunkInput, AudioEncoding, InvalidInputError, UnsupportedFormatError

NOW = datetime(2026, 11, 11, tzinfo=timezone.utc)


def chunk(content: bytes, *, encoding=AudioEncoding.PCM_S16LE, rate=16_000, channels=1, sequence=1):
    return AudioChunkInput(sequence, NOW, encoding, rate, channels, 20, content)


def test_pcm_decode_and_stereo_downmix() -> None:
    mono = decode_pcm_s16le(chunk(np.array([-32768, 0, 32767], dtype="<i2").tobytes()))
    assert mono.dtype == np.float32
    assert mono == pytest.approx([-1.0, 0.0, 32767 / 32768])
    stereo = np.array([[32767, -32768], [16384, 16384]], dtype="<i2")
    assert decode_pcm_s16le(chunk(stereo.tobytes(), channels=2)) == pytest.approx([-1 / 65536, 0.5])


def test_pcm_rejects_misalignment_and_resamples() -> None:
    with pytest.raises(InvalidInputError):
        decode_pcm_s16le(chunk(b"\x00"))
    output = decode_pcm_s16le(chunk(np.zeros(800, dtype="<i2").tobytes(), rate=8_000))
    assert output.size == 1600


def test_decoder_rejects_corrupt_webm_raw_opus_and_metadata_change() -> None:
    decoder = AudioStreamDecoder()
    with pytest.raises(InvalidInputError):
        decoder.feed(chunk(b"not webm", encoding=AudioEncoding.WEBM_OPUS))
    with pytest.raises(UnsupportedFormatError):
        AudioStreamDecoder().feed(chunk(b"opus", encoding=AudioEncoding.OPUS))
    decoder = AudioStreamDecoder()
    decoder.feed(chunk(b"\x00\x00"))
    with pytest.raises(InvalidInputError):
        decoder.feed(chunk(b"\x00\x00", rate=8_000, sequence=2))
