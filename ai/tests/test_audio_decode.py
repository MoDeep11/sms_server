from datetime import datetime, timezone

import numpy as np
import pytest

from app.audio_service.audio_decode import AudioStreamDecoder, _resample, decode_pcm_s16le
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
    decoder = AudioStreamDecoder()
    decoder.feed(chunk(np.zeros(800, dtype="<i2").tobytes(), rate=8_000))
    output = decoder.finish()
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


@pytest.mark.parametrize(("rate", "chunk_ms"), [(8_000, 10), (8_000, 20), (22_050, 10), (22_050, 20)])
def test_pcm_chunking_resamples_once_without_boundary_drift(rate: int, chunk_ms: int) -> None:
    samples = np.linspace(-0.9, 0.9, rate // 3, dtype=np.float32)
    pcm = (samples * 32767).astype("<i2")
    expected_source = pcm.astype(np.float32) / 32768.0
    expected = _resample(expected_source, rate)
    per_chunk = rate * chunk_ms // 1000
    decoder = AudioStreamDecoder()
    for sequence, offset in enumerate(range(0, pcm.size, per_chunk), 1):
        decoder.feed(chunk(pcm[offset : offset + per_chunk].tobytes(), rate=rate, sequence=sequence))
    actual = decoder.finish()
    assert actual.size == round(pcm.size * 16_000 / rate)
    assert actual == pytest.approx(expected, abs=1e-7)


def test_webm_feed_only_checks_header_and_accepts_arbitrary_boundaries() -> None:
    decoder = AudioStreamDecoder()
    decoder.feed(chunk(b"\x1a\x45\xdf\xa3" + b"partial", encoding=AudioEncoding.WEBM_OPUS))
    decoder.feed(chunk(b"packet-tail", encoding=AudioEncoding.WEBM_OPUS, sequence=2))
    with pytest.raises(InvalidInputError):
        decoder.finish()


def test_webm_arbitrary_byte_chunks_match_single_decode() -> None:
    av = pytest.importorskip("av")
    webm = _webm_sine(av)
    whole = AudioStreamDecoder()
    whole.feed(chunk(webm, encoding=AudioEncoding.WEBM_OPUS))
    expected = whole.finish()
    for size in (37, 1000, 4097):
        split = AudioStreamDecoder()
        for sequence, offset in enumerate(range(0, len(webm), size), 1):
            split.feed(chunk(webm[offset : offset + size], encoding=AudioEncoding.WEBM_OPUS, sequence=sequence))
        actual = split.finish()
        assert abs(actual.size - expected.size) <= 1
        assert actual[: min(actual.size, expected.size)] == pytest.approx(expected[: min(actual.size, expected.size)], abs=1e-6)


def _webm_sine(av) -> bytes:
    from io import BytesIO

    output = BytesIO()
    with av.open(output, "w", format="webm") as container:
        stream = container.add_stream("libopus", rate=48_000)
        stream.layout = "mono"
        samples = (np.sin(2 * np.pi * 440 * np.arange(4800) / 48_000) * 12_000).astype("<i2")
        for offset in range(0, samples.size, 960):
            frame = av.AudioFrame.from_ndarray(samples[offset : offset + 960].reshape(1, -1), format="s16", layout="mono")
            frame.sample_rate = 48_000
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return output.getvalue()
