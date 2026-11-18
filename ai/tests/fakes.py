"""공통 Protocol의 구조적 타이핑과 수명주기 예제용 가짜 구현."""

import threading

from app.interfaces import (
    AudioChunkInput,
    FrameLandmarks,
    GeneratedSentence,
    InvalidStateError,
    RequestContext,
    SignHypothesis,
    SpeechEncoding,
    SynthesizedAudio,
    Transcript,
    VideoChunkInput,
)


class _Lifecycle:
    def __init__(self) -> None:
        self.finalized = False
        self._closed = threading.Event()

    @property
    def closed(self) -> bool:
        return self._closed.is_set()

    def _ensure_open(self) -> None:
        if self.finalized or self.closed:
            raise InvalidStateError("session is no longer accepting input")

    def close(self) -> None:
        # 다른 스레드에서 진행 중인 처리와 동시에 불려도 안전하다(cancel).
        self._closed.set()


class FakeLandmarkSession(_Lifecycle):
    def extract(self, chunk: VideoChunkInput) -> list[FrameLandmarks]:
        self._ensure_open()
        return [FrameLandmarks(frame.frame_index, frame.captured_at) for frame in chunk.frames]


class FakeLandmarkExtractor:
    def open(self, ctx: RequestContext) -> FakeLandmarkSession:
        return FakeLandmarkSession()


class FakeSignRecognitionSession(_Lifecycle):
    def feed(self, sequence: int, landmarks: object) -> None:
        self._ensure_open()

    def finalize(self) -> SignHypothesis:
        self._ensure_open()
        self.finalized = True
        return SignHypothesis(last_sequence=1, tokens=())


class FakeSignRecognizer:
    def open(self, ctx: RequestContext) -> FakeSignRecognitionSession:
        return FakeSignRecognitionSession()


class FakeSpeechRecognitionSession(_Lifecycle):
    def __init__(self, release: threading.Event | None = None) -> None:
        super().__init__()
        self._release = release
        self.finalize_started = threading.Event()

    def feed(self, chunk: AudioChunkInput) -> None:
        self._ensure_open()

    def finalize(self) -> Transcript:
        self._ensure_open()
        self.finalized = True
        self.finalize_started.set()
        if self._release is not None:
            # 오래 걸리는 추론 흉내. cancel(close)이 오면 가장 이른 지점에서 멈춘다.
            while not self._release.wait(0.01):
                if self.closed:
                    raise InvalidStateError("cancelled")
        return Transcript(last_sequence=1, text="")


class FakeSpeechRecognizer:
    def open(self, ctx: RequestContext) -> FakeSpeechRecognitionSession:
        return FakeSpeechRecognitionSession()


class FakeSentenceGenerator:
    def compose(
        self,
        ctx: RequestContext,
        hypothesis: SignHypothesis,
        domain_context: str | None = None,
        *,
        history=(),
    ) -> GeneratedSentence:
        return GeneratedSentence("테스트", hypothesis.glosses)


class FakeSpeechSynthesizer:
    def synthesize(self, ctx: RequestContext, text: str) -> SynthesizedAudio:
        return SynthesizedAudio(SpeechEncoding.WAV, b"RIFF", 16_000, 1)
