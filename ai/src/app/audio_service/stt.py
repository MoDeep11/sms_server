"""faster-whisper implementation of the common speech recognition contract."""

from __future__ import annotations

import math
import threading
from collections.abc import Iterable
from typing import Any

import numpy as np

from app.interfaces import (
    AudioChunkInput,
    InvalidStateError,
    ModelUnavailableError,
    RequestContext,
    Transcript,
)

from .audio_decode import AudioStreamDecoder

MEDICAL_PROMPT = (
    "응급실 접수 대화입니다. 머리, 배, 가슴, 허리, 다리, 팔, "
    "아프다, 통증, 두통, 복통, 흉통, 어지러움, 구토, 설사, 발열, 열, "
    "기침, 호흡곤란, 숨이 차다, 골절, 출혈, 화상, 알레르기, "
    "약, 처방, 주사, 수술, 혈압, 당뇨, 천식, 임신"
)


class WhisperSpeechRecognizer:
    def __init__(
        self,
        model_size: str = "small",
        device: str | None = None,
        compute_type: str | None = None,
        *,
        model: Any | None = None,
    ) -> None:
        try:
            if model is None:
                import torch
                from faster_whisper import WhisperModel

                cuda = torch.cuda.is_available()
                device = device or ("cuda" if cuda else "cpu")
                compute_type = compute_type or ("float16" if device == "cuda" else "int8")
                model = WhisperModel(model_size, device=device, compute_type=compute_type)
            self._model = model
        except Exception as exc:
            raise ModelUnavailableError(f"failed to load Whisper model: {exc}") from exc
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._inference_lock = threading.Lock()

    def open(self, ctx: RequestContext) -> "WhisperSpeechRecognitionSession":
        return WhisperSpeechRecognitionSession(self._model, self._inference_lock)


class WhisperSpeechRecognitionSession:
    def __init__(self, model: Any, inference_lock: threading.Lock) -> None:
        self._model = model
        self._inference_lock = inference_lock
        self._decoder = AudioStreamDecoder()
        self._chunks: list[np.ndarray] = []
        self._last_sequence = 0
        self._locale = "ko-KR"
        self._domain_context: str | None = None
        self._closed = threading.Event()
        self._finalized = False
        self._active_lock = threading.Lock()

    def _ensure_open(self, *, accepting_input: bool = False) -> None:
        if self._closed.is_set() or (accepting_input and self._finalized):
            raise InvalidStateError("speech recognition session is no longer active")
        if self._finalized:
            raise InvalidStateError("speech recognition session was already finalized")

    def feed(self, chunk: AudioChunkInput) -> None:
        self._ensure_open(accepting_input=True)
        with self._active_lock:
            self._ensure_open(accepting_input=True)
            samples = self._decoder.feed(chunk)
            if samples.size:
                self._chunks.append(samples)
            self._last_sequence = chunk.sequence
            self._locale = chunk.locale
            self._domain_context = chunk.domain_context

    def finalize(self) -> Transcript:
        self._ensure_open()
        with self._active_lock:
            try:
                self._ensure_open()
                self._finalized = True
                audio = np.concatenate(self._chunks).astype(np.float32, copy=False) if self._chunks else np.empty(0, np.float32)
                prompt = MEDICAL_PROMPT
                if self._domain_context:
                    prompt = f"{prompt}\n상황: {self._domain_context}"
                kwargs = {
                    "beam_size": 5,
                    "language": _whisper_language(self._locale),
                    "vad_filter": True,
                    "vad_parameters": {"min_silence_duration_ms": 500},
                    "initial_prompt": prompt,
                }
                with self._inference_lock:
                    segments, _ = self._model.transcribe(audio, **kwargs)
                    consumed = list(self._consume_segments(segments))
                text = " ".join(text for text, _, _ in consumed if text).strip()
                confidence = _confidence(consumed)
                return Transcript(self._last_sequence, text, confidence, calibrated=False)
            finally:
                if self._closed.is_set():
                    self._chunks.clear()
                    self._decoder.close()

    def _consume_segments(self, segments: Iterable[Any]):
        for segment in segments:
            if self._closed.is_set():
                raise InvalidStateError("speech recognition was cancelled")
            text = str(getattr(segment, "text", "")).strip()
            logprob = getattr(segment, "avg_logprob", None)
            duration = max(0.0, float(getattr(segment, "end", 0.0)) - float(getattr(segment, "start", 0.0)))
            yield text, logprob, duration

    def close(self) -> None:
        self._closed.set()
        # Do not wait for a running native inference. It observes the event between segments.
        if self._active_lock.acquire(blocking=False):
            try:
                self._chunks.clear()
                self._decoder.close()
            finally:
                self._active_lock.release()


def _whisper_language(locale: str) -> str:
    # Whisper accepts ISO-639-1 language codes. Region subtags are intentionally removed.
    language = locale.strip().replace("_", "-").split("-", 1)[0].lower()
    return language or "ko"


def _confidence(segments: list[tuple[str, Any, float]]) -> float | None:
    weighted = [(float(logprob), duration) for _, logprob, duration in segments if logprob is not None and duration > 0]
    if not weighted:
        return None
    mean = sum(value * weight for value, weight in weighted) / sum(weight for _, weight in weighted)
    return min(1.0, max(0.0, math.exp(mean)))
