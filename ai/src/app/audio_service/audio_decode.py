"""Streaming input-audio decoding used by the speech recognizer."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from numpy.typing import NDArray

from app.interfaces import AudioChunkInput, AudioEncoding, InvalidInputError, UnsupportedFormatError

TARGET_SAMPLE_RATE = 16_000


def _resample(samples: NDArray[np.float32], source_rate: int) -> NDArray[np.float32]:
    if source_rate == TARGET_SAMPLE_RATE or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    output_size = max(1, round(samples.size * TARGET_SAMPLE_RATE / source_rate))
    source_positions = np.arange(samples.size, dtype=np.float64)
    output_positions = np.arange(output_size, dtype=np.float64) * source_rate / TARGET_SAMPLE_RATE
    return np.interp(output_positions, source_positions, samples).astype(np.float32)


def decode_pcm_s16le(chunk: AudioChunkInput) -> NDArray[np.float32]:
    """Decode interleaved signed 16-bit PCM and normalize it to 16 kHz mono."""
    frame_width = 2 * chunk.channels
    if len(chunk.content) % frame_width:
        raise InvalidInputError("PCM_S16LE content is not aligned to its channel count")
    pcm = np.frombuffer(chunk.content, dtype="<i2")
    if chunk.channels > 1:
        pcm = pcm.reshape(-1, chunk.channels).astype(np.float32).mean(axis=1)
    else:
        pcm = pcm.astype(np.float32)
    return _resample(pcm / 32768.0, chunk.sample_rate_hz)


class AudioStreamDecoder:
    """Decode one request while enforcing invariant stream metadata.

    Raw OPUS has no framing information in the contract and is deliberately rejected.
    WEBM_OPUS is cumulatively decoded because only its first chunk contains a header;
    samples returned by earlier calls are removed from subsequent results.
    """

    def __init__(self) -> None:
        self._encoding: AudioEncoding | None = None
        self._sample_rate_hz: int | None = None
        self._channels: int | None = None
        self._webm = bytearray()
        self._webm_samples = 0

    def feed(self, chunk: AudioChunkInput) -> NDArray[np.float32]:
        metadata = (chunk.encoding, chunk.sample_rate_hz, chunk.channels)
        if self._encoding is None:
            self._encoding, self._sample_rate_hz, self._channels = metadata
        elif metadata != (self._encoding, self._sample_rate_hz, self._channels):
            raise InvalidInputError("audio encoding, sample rate, and channels must not change")

        if chunk.encoding is AudioEncoding.PCM_S16LE:
            return decode_pcm_s16le(chunk)
        if chunk.encoding is AudioEncoding.OPUS:
            raise UnsupportedFormatError("raw OPUS without a container is not supported")
        self._webm.extend(chunk.content)
        decoded = self._decode_webm()
        if decoded.size < self._webm_samples:
            raise InvalidInputError("WEBM_OPUS decoder produced inconsistent output")
        new = decoded[self._webm_samples :]
        self._webm_samples = decoded.size
        return new

    def _decode_webm(self) -> NDArray[np.float32]:
        try:
            import av  # Heavy native dependency: keep import on the real decoding path.

            chunks: list[NDArray[np.float32]] = []
            with av.open(BytesIO(self._webm), mode="r") as container:
                resampler = av.AudioResampler(format="fltp", layout="mono", rate=TARGET_SAMPLE_RATE)
                for frame in container.decode(audio=0):
                    converted = resampler.resample(frame)
                    for output in converted if isinstance(converted, list) else [converted]:
                        if output is not None:
                            chunks.append(np.asarray(output.to_ndarray(), dtype=np.float32).reshape(-1))
                flushed = resampler.resample(None)
                for output in flushed if isinstance(flushed, list) else [flushed]:
                    if output is not None:
                        chunks.append(np.asarray(output.to_ndarray(), dtype=np.float32).reshape(-1))
            return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
        except (InvalidInputError, UnsupportedFormatError):
            raise
        except Exception as exc:
            raise InvalidInputError("invalid or incomplete WEBM_OPUS audio") from exc

    def close(self) -> None:
        self._webm.clear()
