from __future__ import annotations

from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor
import threading
import time

import grpc
import pytest
from cv.v1 import cv_service_pb2 as pb
from cv.v1 import cv_service_pb2_grpc as rpc

from app.interfaces import AiModuleError, JpegFrame, ModelUnavailableError, RequestContext, SignFallbackReason, TranslationMode, VideoChunkInput
from app.sign_service.client import CvSignRecognizer, CvSignSession
from app.sign_service.settings import CvSettings


class _Stub:
    def __init__(self, final: str = "result", pending_once: bool = False, pending_forever: bool = False) -> None:
        self.final = final
        self.pending_once = pending_once
        self.pending_forever = pending_forever
        self.requests: list[pb.CvRequest] = []

    def Stream(self, requests):
        for request in requests:
            self.requests.append(request)
            command = request.WhichOneof("command")
            common = dict(api_version=1, session_id=request.session_id, request_sequence=request.request_sequence)
            if command == "start_session":
                yield pb.CvEvent(type=pb.SESSION_READY, ready=pb.Capabilities(), **common)
            elif command == "sign_frame":
                pending = 25 if self.pending_once or self.pending_forever else 0
                self.pending_once = False
                yield pb.CvEvent(type=pb.STATUS, status=pb.Status(pending_frames=pending), **common)
            elif command == "get_status":
                pending = 25 if self.pending_forever else 24
                yield pb.CvEvent(type=pb.STATUS, status=pb.Status(pending_frames=pending), **common)
            elif command == "control":
                if self.final == "fallback":
                    yield pb.CvEvent(
                        type=pb.FALLBACK,
                        fallback=pb.Fallback(reason=pb.LOW_CONFIDENCE, observed_confidence=.2, retryable=False),
                        **common,
                    )
                elif self.final == "error":
                    yield pb.CvEvent(
                        type=pb.ERROR,
                        error=pb.CvError(code=pb.PROCESSING_TIMEOUT, message="late"),
                        **common,
                    )
                else:
                    yield pb.CvEvent(
                        type=pb.CV_RESULT,
                        result=pb.CvResult(
                            glosses=["안녕"], confidence=.9,
                            calibration_status=pb.CALIBRATED_NATIVE15,
                        ),
                        **common,
                    )


def _session(stub: _Stub) -> CvSignSession:
    ctx = RequestContext("session", "123e4567-e89b-12d3-a456-426614174000", TranslationMode.SIGN_TO_SPEECH)
    return CvSignSession(ctx, CvSettings(target="unused"), stub)


def _chunk(frame_indexes=(41, 43, 99, 120), fps=15) -> VideoChunkInput:
    now = datetime.now(timezone.utc)
    frames = tuple(JpegFrame(value, now + timedelta(seconds=i / 15), b"jpeg") for i, value in enumerate(frame_indexes))
    return VideoChunkInput(1, 640, 480, fps, frames)


def test_cv_client_reindexes_splits_throttles_and_converts_result() -> None:
    stub = _Stub(pending_once=True)
    session = _session(stub)
    session.feed(_chunk())
    result = session.finalize()
    session.close()

    sign_requests = [request for request in stub.requests if request.HasField("sign_frame")]
    assert [len(request.sign_frame.frames) for request in sign_requests] == [3, 1]
    assert [frame.frame_index for request in sign_requests for frame in request.sign_frame.frames] == [1, 2, 3, 4]
    assert any(request.HasField("get_status") for request in stub.requests)
    assert result.glosses == ("안녕",)
    assert result.confidence == pytest.approx(.9)
    assert result.calibrated is True


def test_cv_fallback_is_explicit_and_has_no_tokens() -> None:
    session = _session(_Stub(final="fallback"))
    session.feed(_chunk((1,)))
    result = session.finalize()
    session.close()
    assert result.fallback_reason is SignFallbackReason.LOW_CONFIDENCE
    assert result.tokens == ()
    assert result.confidence == pytest.approx(.2)
    assert result.fallback_retryable is False


def test_cv_processing_timeout_is_mapped() -> None:
    from app.interfaces import ProcessingTimeoutError

    session = _session(_Stub(final="error"))
    session.feed(_chunk((1,)))
    with pytest.raises(ProcessingTimeoutError):
        session.finalize()
    session.close()


def test_cv_rejects_non_15_fps_before_sending_frames() -> None:
    from app.interfaces import UnsupportedFormatError

    stub = _Stub()
    session = _session(stub)
    with pytest.raises(UnsupportedFormatError):
        session.feed(_chunk((1,), fps=30))
    session.close()
    assert not any(request.HasField("sign_frame") for request in stub.requests)


def test_cv_backpressure_polling_has_backoff_and_deadline() -> None:
    from app.interfaces import ProcessingTimeoutError

    stub = _Stub(pending_forever=True)
    ctx = RequestContext("session", "request", TranslationMode.SIGN_TO_SPEECH)
    session = CvSignSession(
        ctx,
        CvSettings(target="unused", backpressure_timeout_seconds=.08),
        stub,
    )
    with pytest.raises(ProcessingTimeoutError, match="backpressure"):
        session.feed(_chunk((1,)))
    session.close()
    status_requests = [request for request in stub.requests if request.HasField("get_status")]
    assert len(status_requests) <= 3


class _TrackedServicer(rpc.CvServiceServicer):
    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.active = 0
        self.entered = threading.Event()
        self.cancelled = threading.Event()
        self.lock = threading.Lock()

    def Stream(self, requests, context):
        with self.lock:
            self.active += 1
        self.entered.set()
        try:
            request = next(requests)
            common = dict(api_version=1, session_id=request.session_id, request_sequence=request.request_sequence)
            if self.mode == "end":
                return
            if self.mode == "error":
                yield pb.CvEvent(
                    type=pb.ERROR,
                    error=pb.CvError(code=pb.INVALID_STATE, message="rejected"),
                    **common,
                )
            else:
                yield pb.CvEvent(type=pb.SESSION_READY, ready=pb.Capabilities(), **common)
            while context.is_active():
                time.sleep(.01)
            self.cancelled.set()
        finally:
            with self.lock:
                self.active -= 1


def _real_server(servicer: _TrackedServicer):
    server = grpc.server(ThreadPoolExecutor(max_workers=2))
    rpc.add_CvServiceServicer_to_server(servicer, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    return server, f"127.0.0.1:{port}"


def _wait_for_cleanup(servicer: _TrackedServicer) -> None:
    assert servicer.cancelled.wait(1.0)
    deadline = time.monotonic() + 1.0
    while servicer.active and time.monotonic() < deadline:
        time.sleep(.01)
    assert servicer.active == 0


def test_start_error_cancels_real_grpc_stream() -> None:
    servicer = _TrackedServicer("error")
    server, target = _real_server(servicer)
    recognizer = CvSignRecognizer(CvSettings(target=target))
    try:
        with pytest.raises(AiModuleError):
            recognizer.open(RequestContext("s", "request", TranslationMode.SIGN_TO_SPEECH))
        _wait_for_cleanup(servicer)
    finally:
        server.stop(0).wait()


def test_close_cancels_blocked_real_grpc_stream() -> None:
    servicer = _TrackedServicer("ready")
    server, target = _real_server(servicer)
    recognizer = CvSignRecognizer(CvSettings(target=target))
    try:
        session = recognizer.open(RequestContext("s", "request", TranslationMode.SIGN_TO_SPEECH))
        session.close()
        _wait_for_cleanup(servicer)
        assert not session._reader.is_alive()
    finally:
        server.stop(0).wait()


def test_clean_stream_end_is_model_unavailable_without_waiting_for_timeout() -> None:
    servicer = _TrackedServicer("end")
    server, target = _real_server(servicer)
    recognizer = CvSignRecognizer(CvSettings(target=target))
    started = time.monotonic()
    try:
        with pytest.raises(ModelUnavailableError):
            recognizer.open(RequestContext("s", "request", TranslationMode.SIGN_TO_SPEECH))
        assert time.monotonic() - started < 1.0
    finally:
        server.stop(0).wait()
