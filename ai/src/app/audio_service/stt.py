"""faster-whisper implementation of the common speech recognition contract."""

from __future__ import annotations

import math
import threading
from collections.abc import Iterable
from typing import Any

from app.interfaces import (
    AudioChunkInput,
    InvalidStateError,
    ModelUnavailableError,
    RequestContext,
    Transcript,
    UnsupportedFormatError,
)

from .audio_decode import AudioStreamDecoder

MEDICAL_PROMPT = (
    "응급실 접수 대화입니다. 머리, 배, 가슴, 허리, 다리, 팔, "
    "아프다, 통증, 두통, 복통, 흉통, 어지러움, 구토, 설사, 발열, 열, "
    "기침, 호흡곤란, 숨이 차다, 골절, 출혈, 화상, 알레르기, "
    "약, 처방, 주사, 수술, 혈압, 당뇨, 천식, 임신"
)
DEFAULT_SUPPORTED_LANGUAGES = frozenset(
    "af am ar as az ba be bg bn bo br bs ca cs cy da de el en es et eu fa fi fo fr gl gu ha haw he hi hr ht hu hy id is it ja jw ka kk km kn ko la lb ln lo lt lv mg mi mk ml mn mr ms mt my ne nl nn no oc pa pl ps pt ro ru sa sd si sk sl sn so sq sr su sv sw ta te tg th tk tl tr tt uk ur uz vi yi yo zh".split()
)


class WhisperSpeechRecognizer:
    def __init__(
        self,
        model_size: str = "small",
        device: str | None = None,
        compute_type: str | None = None,
        *,
        model: Any | None = None,
        supported_languages: set[str] | frozenset[str] | None = None,
    ) -> None:
        try:
            if model is None:
                import ctranslate2
                from faster_whisper import WhisperModel

                cuda = ctranslate2.get_cuda_device_count() > 0
                device = device or ("cuda" if cuda else "cpu")
                compute_type = compute_type or ("float16" if device == "cuda" else "int8")
                model = WhisperModel(model_size, device=device, compute_type=compute_type)
                if supported_languages is None:
                    supported_languages = _model_languages(model)
            self._model = model
        except Exception as exc:
            raise ModelUnavailableError(f"failed to load Whisper model: {exc}") from exc
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.supported_languages = frozenset(supported_languages or DEFAULT_SUPPORTED_LANGUAGES)
        self._inference_lock = threading.Lock()

    def open(self, ctx: RequestContext) -> "WhisperSpeechRecognitionSession":
        return WhisperSpeechRecognitionSession(self._model, self._inference_lock, self.supported_languages)


class WhisperSpeechRecognitionSession:
    def __init__(self, model: Any, inference_lock: threading.Lock, supported_languages: frozenset[str]) -> None:
        self._model = model
        self._inference_lock = inference_lock
        self._decoder = AudioStreamDecoder()
        self._last_sequence = 0
        self._language: str | None = None
        self._domain_context: str | None = None
        self._supported_languages = supported_languages
        self._closed = threading.Event()
        self._finalized = False
        self._active_lock = threading.Lock()

    def _ensure_open(self) -> None:
        if self._closed.is_set() or self._finalized:
            raise InvalidStateError("speech recognition session is no longer active")

    def feed(self, chunk: AudioChunkInput) -> None:
        self._ensure_open()
        with self._active_lock:
            try:
                self._ensure_open()
                language = _whisper_language(chunk.locale)
                if language not in self._supported_languages:
                    raise UnsupportedFormatError(f"Whisper does not support locale {chunk.locale!r}")
                self._language = language
                self._decoder.feed(chunk)
                self._last_sequence = chunk.sequence
                self._domain_context = chunk.domain_context
            finally:
                if self._closed.is_set():
                    self._release_buffers()

    def finalize(self) -> Transcript:
        self._ensure_open()
        with self._active_lock:
            try:
                self._ensure_open()
                self._finalized = True
                audio = self._decoder.finish()
                prompt = MEDICAL_PROMPT
                if self._domain_context:
                    prompt = f"{prompt}\n상황: {self._domain_context}"
                kwargs = {
                    "beam_size": 5,
                    "language": self._language or "ko",
                    "vad_filter": True,
                    "vad_parameters": {"min_silence_duration_ms": 500},
                    "initial_prompt": prompt,
                }
                with self._inference_lock:
                    if self._closed.is_set():
                        raise InvalidStateError("speech recognition was cancelled")
                    segments, _ = self._model.transcribe(audio, **kwargs)
                    consumed = list(self._consume_segments(segments))
                text = " ".join(text for text, _, _ in consumed if text).strip()
                confidence = _confidence(consumed)
                return Transcript(self._last_sequence, text, confidence, calibrated=False)
            finally:
                if self._closed.is_set():
                    self._release_buffers()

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
                self._release_buffers()
            finally:
                self._active_lock.release()

    def _release_buffers(self) -> None:
        self._decoder.close()


def _whisper_language(locale: str) -> str:
    # Whisper accepts ISO-639-1 language codes. Region subtags are intentionally removed.
    language = locale.strip().replace("_", "-").split("-", 1)[0].lower()
    return language or "ko"


def _model_languages(model: Any) -> frozenset[str]:
    languages = getattr(model, "supported_languages", None)
    if languages:
        return frozenset(languages)
    from faster_whisper.tokenizer import _LANGUAGE_CODES

    return frozenset(_LANGUAGE_CODES)


def _confidence(segments: list[tuple[str, Any, float]]) -> float | None:
    weighted = [(float(logprob), duration) for _, logprob, duration in segments if logprob is not None and duration > 0]
    if not weighted:
        return None
    mean = sum(value * weight for value, weight in weighted) / sum(weight for _, weight in weighted)
    return min(1.0, max(0.0, math.exp(mean)))
