import os
import subprocess
import sys
import threading
from dataclasses import FrozenInstanceError
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from app.interfaces import (
    TRANSLATION_ERROR_CODES,
    TRANSLATION_ERROR_RETRYABLE,
    AiModuleError,
    AudioChunkInput,
    AudioEncoding,
    FrameLandmarks,
    GlossToken,
    InvalidInputError,
    InvalidStateError,
    JpegFrame,
    LandmarkExtractor,
    LandmarkSession,
    ModelUnavailableError,
    ProcessingTimeoutError,
    RequestContext,
    SentenceGenerator,
    SignHypothesis,
    SignRecognitionSession,
    SignRecognizer,
    SpeechEncoding,
    SpeechRecognitionSession,
    SpeechRecognizer,
    SpeechSynthesizer,
    Transcript,
    TranslationMode,
    UnsupportedFormatError,
    VideoChunkInput,
)
from fakes import (
    FakeSpeechRecognitionSession as _BlockingSpeechSession,
    FakeLandmarkExtractor,
    FakeLandmarkSession,
    FakeSentenceGenerator,
    FakeSignRecognitionSession,
    FakeSignRecognizer,
    FakeSpeechRecognitionSession,
    FakeSpeechRecognizer,
    FakeSpeechSynthesizer,
)

UTC_NOW = datetime(2026, 11, 4, tzinfo=timezone.utc)


def test_input_dataclasses_validate_values_and_are_frozen() -> None:
    frame = JpegFrame(1, UTC_NOW, b"jpeg")
    chunk = VideoChunkInput(1, 640, 480, 15, (frame,))
    with pytest.raises(FrozenInstanceError):
        chunk.sequence = 2  # type: ignore[misc]
    with pytest.raises(ValueError, match="at least 1"):
        JpegFrame(0, UTC_NOW, b"jpeg")
    with pytest.raises(ValueError, match="timezone-aware"):
        JpegFrame(1, datetime(2026, 11, 4), b"jpeg")
    with pytest.raises(ValueError, match="non-empty bytes"):
        JpegFrame(1, UTC_NOW, b"")
    with pytest.raises(ValueError, match="strictly increasing"):
        VideoChunkInput(1, 1, 1, 1, (frame, frame))


def test_optional_confidence_and_calibration_rules() -> None:
    token = GlossToken("안녕", 1, 2)
    assert token.confidence is None
    assert not token.calibrated
    with pytest.raises(ValueError, match="confidence"):
        GlossToken("안녕", 1, 2, confidence=1.1)
    with pytest.raises(ValueError, match="calibrated"):
        GlossToken("안녕", 1, 2, confidence=None, calibrated=True)
    hypothesis = SignHypothesis(1, (token,), confidence=0.0, calibrated=True)
    assert hypothesis.confidence == 0.0
    assert hypothesis.calibrated
    transcript = Transcript(1, "")
    assert transcript.text == ""
    assert transcript.confidence is None
    with pytest.raises(ValueError, match="calibrated"):
        Transcript(1, "", calibrated=True)


def test_audio_and_landmark_shapes_are_validated() -> None:
    with pytest.raises(ValueError, match="non-empty bytes"):
        AudioChunkInput(1, UTC_NOW, AudioEncoding.OPUS, 16_000, 1, 1000, b"")
    with pytest.raises(ValueError, match="shape"):
        FrameLandmarks(1, UTC_NOW, pose=np.zeros((32, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="float32"):
        FrameLandmarks(1, UTC_NOW, left_hand=np.zeros((21, 3), dtype=np.float64))
    with pytest.raises(ValueError, match="shape"):
        FrameLandmarks(1, UTC_NOW, pose=np.zeros((33, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        FrameLandmarks(1, UTC_NOW, face=np.zeros((470, 3), dtype=np.float32))
    for points in (468, 478):  # 기본 메시, refine_face_landmarks=True(홍채 10점 포함)
        valid = FrameLandmarks(1, UTC_NOW, face=np.zeros((points, 3), dtype=np.float32))
        assert valid.face is not None
    with pytest.raises(ValueError, match="locale"):
        AudioChunkInput(1, UTC_NOW, AudioEncoding.OPUS, 16_000, 1, 1000, b"audio", locale="")


def test_chunk_level_locale_and_domain_context_follow_proto() -> None:
    audio = AudioChunkInput(1, UTC_NOW, AudioEncoding.PCM_S16LE, 16_000, 1, 1000, b"audio")
    assert (audio.locale, audio.domain_context) == ("ko-KR", None)
    video = VideoChunkInput(1, 640, 480, 15, (JpegFrame(1, UTC_NOW, b"jpeg"),), domain_context="병원")
    assert video.domain_context == "병원"
    # 첫 청크 값으로 고정하는 규칙은 오케스트레이터 몫이라 후속 이슈의 서버 테스트에서 검증한다.


def test_protocols_accept_structurally_compatible_fakes() -> None:
    assert isinstance(FakeLandmarkExtractor(), LandmarkExtractor)
    assert isinstance(FakeLandmarkSession(), LandmarkSession)
    assert isinstance(FakeSignRecognizer(), SignRecognizer)
    assert isinstance(FakeSignRecognitionSession(), SignRecognitionSession)
    assert isinstance(FakeSpeechRecognizer(), SpeechRecognizer)
    assert isinstance(FakeSpeechRecognitionSession(), SpeechRecognitionSession)
    assert isinstance(FakeSentenceGenerator(), SentenceGenerator)
    assert isinstance(FakeSpeechSynthesizer(), SpeechSynthesizer)


def test_fake_session_enforces_lifecycle_and_idempotent_close() -> None:
    ctx = RequestContext("session", "request", TranslationMode.SPEECH_TO_TEXT)
    session = FakeSpeechRecognizer().open(ctx)
    assert session.feed(AudioChunkInput(1, UTC_NOW, AudioEncoding.OPUS, 16_000, 1, 1000, b"audio")) is None
    result = session.finalize()
    assert result.last_sequence == 1
    with pytest.raises(InvalidStateError):
        session.feed(AudioChunkInput(1, UTC_NOW, AudioEncoding.OPUS, 16_000, 1, 1000, b"audio"))
    session.close()
    session.close()


def test_cancel_closes_session_without_finalize() -> None:
    ctx = RequestContext("session", "request", TranslationMode.SPEECH_TO_TEXT)
    session = FakeSpeechRecognizer().open(ctx)
    session.feed(AudioChunkInput(1, UTC_NOW, AudioEncoding.OPUS, 16_000, 1, 1000, b"audio"))
    session.close()
    session.close()
    with pytest.raises(InvalidStateError):
        session.feed(AudioChunkInput(2, UTC_NOW, AudioEncoding.OPUS, 16_000, 1, 1000, b"audio"))


def test_fake_close_from_another_thread_cancels_blocking_finalize() -> None:
    """가짜 구현으로 보여 주는 cancel 흐름 예시다. 실제 모듈 구현을 검증하지는 않는다."""
    release = threading.Event()
    session = _BlockingSpeechSession(release=release)
    session.feed(AudioChunkInput(1, UTC_NOW, AudioEncoding.OPUS, 16_000, 1, 1000, b"audio"))
    outcome: list[BaseException | object] = []
    worker = threading.Thread(target=lambda: _capture(outcome, session.finalize))
    worker.start()
    # finalize가 실제로 블로킹 구간에 들어간 뒤에 cancel한다. 이 신호 없이 close가 먼저 실행되면
    # 진입 검사에서 바로 실패해, 블로킹 중 취소를 확인하지 못한 채 통과할 수 있다.
    assert session.finalize_started.wait(timeout=2)
    session.close()  # cancel: finalize가 끝나기를 기다리지 않고 다른 스레드에서 호출
    worker.join(timeout=2)
    assert not worker.is_alive()
    assert isinstance(outcome[0], InvalidStateError)
    session.close()


def _capture(outcome: list[BaseException | object], call) -> None:
    try:
        outcome.append(call())
    except BaseException as error:  # noqa: BLE001 - 결과를 검사용으로 모은다
        outcome.append(error)


def test_module_error_codes_are_contract_codes() -> None:
    assert TRANSLATION_ERROR_CODES == frozenset(
        {
            "INVALID_MESSAGE",
            "INVALID_MEDIA",
            "UNSUPPORTED_MEDIA_FORMAT",
            "MODE_INPUT_MISMATCH",
            "MODEL_UNAVAILABLE",
            "PROCESSING_TIMEOUT",
            "INTERNAL_ERROR",
        }
    )
    error_types = (
        AiModuleError,
        InvalidInputError,
        UnsupportedFormatError,
        ModelUnavailableError,
        ProcessingTimeoutError,
        InvalidStateError,
    )
    assert {error.code for error in error_types} <= TRANSLATION_ERROR_CODES
    # contracts/README.md 오류 표의 retryable 값과 예외 클래스가 일치해야 한다.
    for error in error_types:
        assert error.retryable is TRANSLATION_ERROR_RETRYABLE[error.code], error.__name__


def test_interfaces_import_does_not_load_model_frameworks() -> None:
    ai_dir = Path(__file__).resolve().parents[1]
    script = (
        "import app.interfaces, sys; "
        "heavy={'torch','mediapipe','faster_whisper','TTS','openai','pydantic','av'}; "
        "loaded={name.split('.',1)[0] for name in sys.modules}; "
        "assert heavy.isdisjoint(loaded), heavy & loaded"
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = "src"
    subprocess.run([sys.executable, "-c", script], cwd=ai_dir, env=environment, check=True)


def test_sign_hypothesis_exposes_glosses() -> None:
    token = GlossToken("안녕", 1, 3, confidence=0.9, calibrated=True)
    hypothesis = SignHypothesis(1, (token,), confidence=0.9, calibrated=True)
    assert hypothesis.glosses == ("안녕",)


def test_contract_enum_order_and_wav_only_output() -> None:
    assert tuple(TranslationMode) == (TranslationMode.SIGN_TO_SPEECH, TranslationMode.SPEECH_TO_TEXT)
    assert tuple(AudioEncoding) == (AudioEncoding.WEBM_OPUS, AudioEncoding.OPUS, AudioEncoding.PCM_S16LE)
    assert tuple(SpeechEncoding) == (SpeechEncoding.WAV,)
