"""Model-free implementations of the AI module interfaces for local integration."""

from __future__ import annotations

import threading
import wave
from io import BytesIO
from typing import Sequence

from app.interfaces import (
    AudioChunkInput,
    FrameLandmarks,
    GeneratedSentence,
    GlossToken,
    InvalidStateError,
    JpegFrame,
    RequestContext,
    SignHypothesis,
    SpeechEncoding,
    SynthesizedAudio,
    Transcript,
    VideoChunkInput,
    ConversationTurn,
)


class _Session:
    def __init__(self) -> None:
        self._closed = threading.Event()
        self._finalized = False

    def _ensure_open(self) -> None:
        if self._closed.is_set() or self._finalized:
            raise InvalidStateError("session is no longer accepting input")

    def close(self) -> None:
        self._closed.set()


class MockLandmarkSession(_Session):
    def extract(self, chunk: VideoChunkInput) -> list[FrameLandmarks]:
        self._ensure_open()
        return [FrameLandmarks(frame.frame_index, frame.captured_at) for frame in chunk.frames]


class MockLandmarkExtractor:
    def open(self, ctx: RequestContext) -> MockLandmarkSession:
        return MockLandmarkSession()


class MockSignRecognitionSession(_Session):
    def __init__(self) -> None:
        super().__init__()
        self._last_sequence = 0
        self._first_frame: int | None = None
        self._last_frame: int | None = None

    def feed(self, sequence: int, landmarks: Sequence[FrameLandmarks]) -> None:
        self._ensure_open()
        self._last_sequence = sequence
        if landmarks:
            self._first_frame = self._first_frame or landmarks[0].frame_index
            self._last_frame = landmarks[-1].frame_index

    def finalize(self) -> SignHypothesis:
        self._ensure_open()
        self._finalized = True
        if self._first_frame is None or self._last_frame is None:
            return SignHypothesis(self._last_sequence, ())
        token = GlossToken("안녕하세요", self._first_frame, self._last_frame, 0.95, True)
        return SignHypothesis(self._last_sequence, (token,), 0.95, True)


class MockSignRecognizer:
    def open(self, ctx: RequestContext) -> MockSignRecognitionSession:
        return MockSignRecognitionSession()


class MockSpeechRecognitionSession(_Session):
    def __init__(self) -> None:
        super().__init__()
        self._last_sequence = 0
        self._content_size = 0

    def feed(self, chunk: AudioChunkInput) -> None:
        self._ensure_open()
        self._last_sequence = chunk.sequence
        self._content_size += len(chunk.content)

    def finalize(self) -> Transcript:
        self._ensure_open()
        self._finalized = True
        text = "안녕하세요" if self._content_size else ""
        confidence = 0.95 if text else None
        return Transcript(self._last_sequence, text, confidence, confidence is not None)


class MockSpeechRecognizer:
    def open(self, ctx: RequestContext) -> MockSpeechRecognitionSession:
        return MockSpeechRecognitionSession()


class MockSentenceGenerator:
    def compose(
        self,
        ctx: RequestContext,
        hypothesis: SignHypothesis,
        domain_context: str | None = None,
        *,
        history: Sequence[ConversationTurn] = (),
    ) -> GeneratedSentence:
        if not hypothesis.tokens:
            raise ValueError("at least one gloss is required")
        return GeneratedSentence("안녕하세요.", hypothesis.glosses)


class MockSpeechSynthesizer:
    def synthesize(self, ctx: RequestContext, text: str) -> SynthesizedAudio:
        if not text:
            raise ValueError("text must not be empty")
        sample_rate = 16_000
        duration_ms = 100
        output = BytesIO()
        with wave.open(output, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            wav.writeframes(b"\x00\x00" * (sample_rate * duration_ms // 1000))
        return SynthesizedAudio(SpeechEncoding.WAV, output.getvalue(), sample_rate, duration_ms)


def default_mock_modules() -> tuple[
    MockLandmarkExtractor,
    MockSignRecognizer,
    MockSpeechRecognizer,
    MockSentenceGenerator,
    MockSpeechSynthesizer,
]:
    return (
        MockLandmarkExtractor(),
        MockSignRecognizer(),
        MockSpeechRecognizer(),
        MockSentenceGenerator(),
        MockSpeechSynthesizer(),
    )
