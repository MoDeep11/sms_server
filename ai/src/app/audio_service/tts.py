"""Coqui XTTS v2 implementation of the common speech synthesis contract."""

from __future__ import annotations

import os
import threading
import wave
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np

from app.interfaces import ModelUnavailableError, RequestContext, SpeechEncoding, SynthesizedAudio

DEFAULT_REFERENCE_VOICE = Path(__file__).resolve().parents[3] / "assets" / "reference_voice.wav"
AI_DIR = DEFAULT_REFERENCE_VOICE.parents[1]
XTTS_SAMPLE_RATE = 24_000


class XttsSpeechSynthesizer:
    def __init__(
        self,
        reference_voice: str | os.PathLike[str] | None = None,
        *,
        model: Any | None = None,
        sample_rate_hz: int | None = None,
    ) -> None:
        configured_voice = reference_voice or os.getenv("TTS_REFERENCE_VOICE") or DEFAULT_REFERENCE_VOICE
        self.reference_voice = Path(configured_voice)
        if not self.reference_voice.is_absolute():
            self.reference_voice = AI_DIR / self.reference_voice
        self.reference_voice = self.reference_voice.resolve()
        if not self.reference_voice.is_file():
            raise ModelUnavailableError(f"reference voice does not exist: {self.reference_voice}")
        try:
            if model is None:
                import torch
                from TTS.api import TTS

                model = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=torch.cuda.is_available())
            self._model = model
        except Exception as exc:
            raise ModelUnavailableError(f"failed to load XTTS model: {exc}") from exc
        inferred_rate = getattr(getattr(model, "synthesizer", None), "output_sample_rate", None)
        self.sample_rate_hz = int(sample_rate_hz or inferred_rate or XTTS_SAMPLE_RATE)
        self._lock = threading.Lock()

    def synthesize(self, ctx: RequestContext, text: str) -> SynthesizedAudio:
        text = text.strip()
        if not text:
            raise ValueError("text must not be empty")
        with self._lock:
            # tts() returns an in-memory waveform; no request-local temporary file is needed.
            waveform = self._model.tts(text=text, speaker_wav=[str(self.reference_voice)], language="ko")
        samples = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            raise ModelUnavailableError("XTTS returned an empty waveform")
        samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
        output = BytesIO()
        with wave.open(output, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(self.sample_rate_hz)
            wav.writeframes(pcm.tobytes())
        duration_ms = max(1, round(samples.size * 1000 / self.sample_rate_hz))
        return SynthesizedAudio(SpeechEncoding.WAV, output.getvalue(), self.sample_rate_hz, duration_ms)
