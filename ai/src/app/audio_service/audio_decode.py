"""Request-scoped audio validation, buffering, decoding, and resampling."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from numpy.typing import NDArray

from app.interfaces import AudioChunkInput, AudioEncoding, InvalidInputError, UnsupportedFormatError

TARGET_SAMPLE_RATE = 16_000
EBML_HEADER = b"\x1a\x45\xdf\xa3"


def _resample(samples: NDArray[np.float32], source_rate: int) -> NDArray[np.float32]:
    if source_rate == TARGET_SAMPLE_RATE or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    output_size = round(samples.size * TARGET_SAMPLE_RATE / source_rate)
    if output_size == 0:
        return np.empty(0, dtype=np.float32)
    source_positions = np.arange(samples.size, dtype=np.float64)
    output_positions = np.arange(output_size, dtype=np.float64) * source_rate / TARGET_SAMPLE_RATE
    return np.interp(output_positions, source_positions, samples).astype(np.float32)


def decode_pcm_s16le(chunk: AudioChunkInput) -> NDArray[np.float32]:
    """Validate and convert one PCM chunk to mono float32 at its original rate."""
    frame_width = 2 * chunk.channels
    if len(chunk.content) % frame_width:
        raise InvalidInputError("PCM_S16LE content is not aligned to its channel count")
    pcm = np.frombuffer(chunk.content, dtype="<i2")
    if chunk.channels > 1:
        pcm = pcm.reshape(-1, chunk.channels).astype(np.float32).mean(axis=1)
    else:
        pcm = pcm.astype(np.float32)
    return pcm / 32768.0


class AudioStreamDecoder:
    """Buffer a request and decode/resample it exactly once in :meth:`finish`."""

    def __init__(self) -> None:
        self._encoding: AudioEncoding | None = None
        self._sample_rate_hz: int | None = None
        self._channels: int | None = None
        self._pcm: list[NDArray[np.float32]] = []
        self._webm = bytearray()
        self._finished = False

    def feed(self, chunk: AudioChunkInput) -> None:
        if self._finished:
            raise InvalidInputError("audio decoder was already finalized")
        metadata = (chunk.encoding, chunk.sample_rate_hz, chunk.channels)
        first = self._encoding is None
        if first:
            self._encoding, self._sample_rate_hz, self._channels = metadata
        elif metadata != (self._encoding, self._sample_rate_hz, self._channels):
            raise InvalidInputError("audio encoding, sample rate, and channels must not change")

        if chunk.encoding is AudioEncoding.PCM_S16LE:
            self._pcm.append(decode_pcm_s16le(chunk))
            return
        if chunk.encoding is AudioEncoding.OPUS:
            raise UnsupportedFormatError("raw OPUS without a container is not supported")
        if first and not chunk.content.startswith(EBML_HEADER):
            raise InvalidInputError("WEBM_OPUS must start with an EBML header")
        self._webm.extend(chunk.content)

    def finish(self) -> NDArray[np.float32]:
        if self._finished:
            raise InvalidInputError("audio decoder was already finalized")
        self._finished = True
        if self._encoding is AudioEncoding.PCM_S16LE:
            samples = np.concatenate(self._pcm) if self._pcm else np.empty(0, dtype=np.float32)
            return _resample(samples, self._sample_rate_hz or TARGET_SAMPLE_RATE)
        if self._encoding is AudioEncoding.WEBM_OPUS:
            return self._decode_webm_once()
        if self._encoding is AudioEncoding.OPUS:
            raise UnsupportedFormatError("raw OPUS without a container is not supported")
        raise InvalidInputError("no audio chunks were provided")

    def _decode_webm_once(self) -> NDArray[np.float32]:
        try:
            import av  # Native dependency stays off module import paths.

            chunks: list[NDArray[np.float32]] = []
            try:
                container = av.open(BytesIO(self._webm), mode="r")
            except Exception as exc:
                raise InvalidInputError("invalid WEBM_OPUS audio") from exc
            with container:
                resampler = av.AudioResampler(format="fltp", layout="mono", rate=TARGET_SAMPLE_RATE)
                try:
                    for frame in container.decode(audio=0):
                        self._append_resampled(chunks, resampler.resample(frame))
                except Exception:
                    # A truncated final packet is usable when complete frames preceded it.
                    if not chunks:
                        raise
                try:
                    self._append_resampled(chunks, resampler.resample(None))
                except Exception:
                    if not chunks:
                        raise
            if not chunks:
                raise InvalidInputError("WEBM_OPUS contained no decodable audio frames")
            return np.concatenate(chunks).astype(np.float32, copy=False)
        except InvalidInputError:
            raise
        except Exception as exc:
            raise InvalidInputError("invalid WEBM_OPUS audio") from exc

    @staticmethod
    def _append_resampled(chunks: list[NDArray[np.float32]], outputs: object) -> None:
        if outputs is None:
            return
        for output in outputs if isinstance(outputs, list) else [outputs]:
            if output is not None:
                chunks.append(np.asarray(output.to_ndarray(), dtype=np.float32).reshape(-1))

    def close(self) -> None:
        self._pcm.clear()
        self._webm.clear()
