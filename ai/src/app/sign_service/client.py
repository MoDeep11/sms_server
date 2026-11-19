"""Synchronous adapter from the AI pipeline to the bidirectional CV stream."""

from __future__ import annotations

from datetime import datetime, timezone
from queue import Empty, Queue
import threading
import time
from typing import Iterator

import grpc
from cv.v1 import cv_service_pb2 as pb
from cv.v1 import cv_service_pb2_grpc as rpc

from app.interfaces import (
    GlossToken,
    InvalidInputError,
    InvalidStateError,
    ModelUnavailableError,
    ProcessingTimeoutError,
    RequestContext,
    SignFallbackReason,
    SignHypothesis,
    UnsupportedFormatError,
    VideoChunkInput,
)
from .settings import CvSettings


_STOP = object()


class CvSignRecognizer:
    def __init__(self, settings: CvSettings, channel: grpc.Channel | None = None) -> None:
        self.settings = settings
        self._channel = channel or grpc.insecure_channel(settings.target)

    def open(self, ctx: RequestContext) -> "CvSignSession":
        return CvSignSession(ctx, self.settings, rpc.CvServiceStub(self._channel))


class CvSignSession:
    def __init__(self, ctx: RequestContext, settings: CvSettings, stub: rpc.CvServiceStub) -> None:
        self.ctx, self.settings = ctx, settings
        self._requests: Queue[object] = Queue()
        self._events: dict[int, Queue[object]] = {}
        self._events_lock = threading.Lock()
        self._stream_error: BaseException | None = None
        self._stream_done = threading.Event()
        self._call_ready = threading.Event()
        self._call: object | None = None
        self._closed = threading.Event()
        self._finalized = False
        self._request_sequence = 0
        self._last_sequence = 0
        self._last_frame_index = 0
        self._last_sign_request = 0
        self._captured_first: datetime | None = None
        self._captured_last: datetime | None = None
        self._reader = threading.Thread(target=self._read, args=(stub,), daemon=True, name="cv-grpc-reader")
        self._reader.start()
        try:
            event = self._exchange(start_session=pb.StartSession(), timeout=5.0)
            if event.type != pb.SESSION_READY:
                raise ModelUnavailableError("CV session did not become ready")
        except BaseException:
            self.close()
            raise

    def _request_iter(self) -> Iterator[pb.CvRequest]:
        while True:
            item = self._requests.get()
            if item is _STOP:
                return
            yield item  # type: ignore[misc]

    def _read(self, stub: rpc.CvServiceStub) -> None:
        try:
            call = stub.Stream(self._request_iter())
            self._call = call
            self._call_ready.set()
            for event in call:
                with self._events_lock:
                    queue = self._events.get(event.request_sequence)
                if queue is not None:
                    queue.put(event)
        except BaseException as exc:
            self._stream_error = exc
        finally:
            self._call_ready.set()
            self._stream_done.set()
            with self._events_lock:
                queues = tuple(self._events.values())
            for queue in queues:
                queue.put(_STOP)  # type: ignore[arg-type]

    def _exchange(self, timeout: float = 5.0, **command: object) -> pb.CvEvent:
        if self._closed.is_set():
            raise InvalidStateError("CV session is closed")
        if self._stream_done.is_set():
            _raise_grpc(self._stream_error or RuntimeError("CV stream ended"))
        self._request_sequence += 1
        sequence = self._request_sequence
        request = pb.CvRequest(
            api_version=1,
            session_id=self.ctx.request_id,
            request_sequence=sequence,
            timestamp=_timestamp(datetime.now(timezone.utc)),
            **command,
        )
        queue: Queue[object] = Queue()
        with self._events_lock:
            self._events[sequence] = queue
        self._requests.put(request)
        deadline = time.monotonic() + timeout
        try:
            while True:
                try:
                    event = queue.get_nowait()
                    break
                except Empty:
                    pass
                if self._stream_error is not None:
                    _raise_grpc(self._stream_error)
                if self._stream_done.is_set():
                    _raise_grpc(RuntimeError("CV stream ended"))
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ProcessingTimeoutError("CV response timed out")
                try:
                    event = queue.get(timeout=min(remaining, 0.05))
                    break
                except Empty:
                    continue
            if event is _STOP:
                _raise_grpc(self._stream_error or RuntimeError("CV stream ended"))
            assert isinstance(event, pb.CvEvent)
            if event.type == pb.ERROR:
                _raise_cv_error(event.error)
            return event
        finally:
            with self._events_lock:
                self._events.pop(sequence, None)

    def feed(self, chunk: VideoChunkInput) -> None:
        if self._finalized or self._closed.is_set():
            raise InvalidStateError("CV session is no longer accepting input")
        if chunk.fps != 15:
            raise UnsupportedFormatError("CV supports declared fps=15 only")
        if self._last_frame_index + len(chunk.frames) > 450:
            raise InvalidInputError("CV utterance exceeds 450 frames")
        self._last_sequence = chunk.sequence
        for offset in range(0, len(chunk.frames), 3):
            source = chunk.frames[offset : offset + 3]
            frames = []
            for frame in source:
                self._last_frame_index += 1
                self._captured_first = self._captured_first or frame.captured_at
                self._captured_last = frame.captured_at
                frames.append(pb.Frame(
                    frame_index=self._last_frame_index,
                    captured_at=_timestamp(frame.captured_at),
                    jpeg=frame.jpeg,
                ))
            if self._captured_first and self._captured_last:
                if (self._captured_last - self._captured_first).total_seconds() > 30:
                    raise InvalidInputError("CV utterance exceeds 30 seconds")
            event = self._exchange(sign_frame=pb.SignFrame(
                utterance_id=self.ctx.request_id,
                frames=frames,
                width=chunk.width,
                height=chunk.height,
                fps=15,
                non_manual_features_enabled=chunk.non_manual_features_enabled,
            ))
            self._last_sign_request = event.request_sequence
            pending = event.status.pending_frames if event.type == pb.STATUS else 0
            wait = 0.02
            backpressure_deadline = time.monotonic() + self.settings.backpressure_timeout_seconds
            while pending > self.settings.pending_frame_limit:
                remaining = backpressure_deadline - time.monotonic()
                if remaining <= 0:
                    raise ProcessingTimeoutError("CV backpressure did not clear")
                time.sleep(min(wait, remaining))
                status = self._exchange(
                    timeout=min(1.0, max(0.05, remaining)),
                    get_status=pb.GetStatus(utterance_id=self.ctx.request_id),
                )
                pending = status.status.pending_frames if status.type == pb.STATUS else 0
                wait = min(wait * 2.0, 0.25)

    def finalize(self) -> SignHypothesis:
        if self._finalized or self._closed.is_set():
            raise InvalidStateError("CV session cannot be finalized")
        self._finalized = True
        event = self._exchange(
            timeout=self.settings.final_timeout_seconds,
            control=pb.Control(
                action=pb.FLUSH,
                utterance_id=self.ctx.request_id,
                last_frame_index=self._last_frame_index,
                last_sign_request_sequence=self._last_sign_request,
            ),
        )
        if event.type == pb.FALLBACK:
            reason = (SignFallbackReason.LOW_CONFIDENCE
                      if event.fallback.reason == pb.LOW_CONFIDENCE
                      else SignFallbackReason.POOR_INPUT_QUALITY)
            confidence = event.fallback.observed_confidence if event.fallback.HasField("observed_confidence") else None
            return SignHypothesis(
                self._last_sequence,
                (),
                confidence=confidence,
                fallback_reason=reason,
                fallback_retryable=event.fallback.retryable,
            )
        if event.type != pb.CV_RESULT:
            raise InvalidStateError(f"unexpected CV final event: {event.type}")
        result = event.result
        calibrated = result.calibration_status in (pb.CALIBRATED_NATIVE15, pb.CALIBRATED_OPENPOSE15)
        confidence = result.confidence if result.HasField("confidence") else None
        tokens = tuple(_token(item) for item in result.token_confidences)
        if not tokens:
            tokens = tuple(GlossToken(gloss, index, index) for index, gloss in enumerate(result.glosses, 1))
        is_question = result.is_question if result.HasField("is_question") else None
        return SignHypothesis(self._last_sequence, tokens, confidence, calibrated, is_question)

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        self._requests.put(_STOP)
        self._call_ready.wait(timeout=0.2)
        call = self._call
        cancel = getattr(call, "cancel", None)
        if callable(cancel):
            cancel()
        self._reader.join(timeout=1.0)


def _token(item: pb.GlossOccurrence) -> GlossToken:
    start = max(1, item.emission_start_model_frame)
    end = max(start, item.emission_end_model_frame)
    confidence = item.confidence if item.HasField("confidence") else None
    return GlossToken(item.gloss, start, end, confidence, calibrated=False)


def _timestamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _raise_cv_error(error: pb.CvError) -> None:
    if error.code == pb.INVALID_MEDIA:
        raise InvalidInputError(error.message)
    if error.code in (pb.RESOURCE_EXHAUSTED, pb.SESSION_EXPIRED):
        raise ModelUnavailableError(error.message)
    if error.code == pb.PROCESSING_TIMEOUT:
        raise ProcessingTimeoutError(error.message)
    raise InvalidStateError(error.message)


def _raise_grpc(exc: BaseException) -> None:
    if isinstance(exc, grpc.RpcError):
        if exc.code() == grpc.StatusCode.DEADLINE_EXCEEDED:
            raise ProcessingTimeoutError("CV gRPC deadline exceeded") from exc
        if exc.code() in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.RESOURCE_EXHAUSTED):
            raise ModelUnavailableError("CV service is unavailable") from exc
    raise ModelUnavailableError("CV connection failed") from exc
