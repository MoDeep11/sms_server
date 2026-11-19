"""AI 번역 파이프라인의 모델 독립 공통 인터페이스.

모든 메서드는 동기 블로킹 ``def``이며 구현체가 이벤트 루프를 만들거나 사용하지
않는다. 후속 ``grpc.aio`` 오케스트레이터가 필요할 때 executor에서 호출한다.

Engine은 프로세스당 하나로 모델을 소유하고 여러 입력 요청에서 공유되므로
thread-safe해야 한다. 모델은 모듈 import 시점이 아니라 Engine 생성자에서 로드한다.
``open(ctx)``은 입력 요청마다 상태를 갖는 Session을 만든다.

Session 수명주기는 client-streaming RPC 하나와 같다. ``open``은 start_request,
``feed``/``extract``는 청크, ``finalize``는 commit, ``close``는 스트림 종료 또는 cancel에
대응한다. ``open``에 필요한 값은 StartRequest에 있는 것(session_id, request_id, mode)
뿐이며, locale·domain_context처럼 청크에 실려 오는 값은 청크 입력 타입으로 전달한다.
이 두 값은 오케스트레이터 한 곳에서 입력 요청 첫 청크의 값으로 고정한다. 이후 청크에
다른 값이 오면 오류로 보지 않고 경고 로그를 남긴 뒤 첫 값으로 덮어써서 넘긴다.

스레드 규칙:

- ``open``/``feed``/``extract``/``finalize``는 오케스트레이터가 한 번에 한 스레드에서만
  호출한다.
- ``close``만 예외다. cancel 시 오케스트레이터는 진행 중인 ``feed``나 ``finalize``가
  끝나기를 기다리지 않고 **다른 스레드에서** ``close``를 부를 수 있다. 구현체는
  ``close``를 thread-safe하게 만들고, 진행 중인 처리는 가능한 가장 이른 지점에서
  멈추거나 끝까지 진행해도 된다. 진행 중인 호출이 쓰고 있는 자원(예: MediaPipe
  Holistic 같은 네이티브 객체)은 ``close``에서 바로 해제하지 말고, 그 호출이 끝난 뒤에
  해제한다. cancel 뒤에 나온 결과와 예외는 오케스트레이터가 버린다.
- ``close``는 항상 호출되며 여러 번 불러도 안전해야 한다. ``close`` 뒤의
  ``feed``/``extract``/``finalize``, ``finalize`` 뒤의 ``feed``는 :class:`InvalidStateError`다.

청크 중복과 누락은 오케스트레이터가 검사해 Session에는 정렬된 입력만 전달한다.
COMMIT 이후 지연을 줄이기 위해 feed에서 입력을 버퍼링하는 데 그치지 않고 가능한
처리를 미리 수행하는 방식을 권장한다.

신뢰도는 선택값이며 없으면 ``None``이다. BE는 신뢰도를 지어내지 않으며, 보정되지
않은 값은 ``calibrated=False``로 표시한다. 낮은 신뢰도와 빈 결과는 정상 결과이며
fallback 판정은 오케스트레이터 책임이다. WEBM_OPUS는 헤더가 첫 청크에만 있으므로
Session이 입력 요청 안의 청크를 이어서 디코딩한다. 모든 datetime은 timezone-aware
UTC다. 알려진 모듈 오류의 code는 proto ``TranslationError.code`` 문자열로 그대로
쓰며 그 밖의 예외는 오케스트레이터가 INTERNAL_ERROR로 바꾼다.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from types import MappingProxyType
from typing import ClassVar, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np
from numpy.typing import NDArray


def _require_positive(name: str, value: int) -> None:
    if value < 1:
        raise ValueError(f"{name} must be at least 1")


def _require_confidence(value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError("confidence must be between 0.0 and 1.0")


def _validate_optional_confidence(value: float | None, calibrated: bool) -> None:
    if value is None:
        if calibrated:
            raise ValueError("calibrated must be false when confidence is not provided")
        return
    _require_confidence(value)


def _require_utc(name: str, value: datetime) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    if value.utcoffset() != timezone.utc.utcoffset(value):
        raise ValueError(f"{name} must use UTC")


def _require_bytes(name: str, value: bytes) -> None:
    if not isinstance(value, bytes) or not value:
        raise ValueError(f"{name} must be non-empty bytes")


class TranslationMode(Enum):
    """입력 요청(StartRequest.mode)의 번역 방향."""

    SIGN_TO_SPEECH = "sign_to_speech"
    SPEECH_TO_TEXT = "speech_to_text"


class AudioEncoding(Enum):
    """입력 음성 인코딩."""

    WEBM_OPUS = "webm_opus"
    OPUS = "opus"
    PCM_S16LE = "pcm_s16le"


class SpeechEncoding(Enum):
    """합성 음성 인코딩. BE–AI 계약은 WAV만 허용한다."""

    WAV = "wav"


class SignFallbackReason(Enum):
    """수어 인식기가 정상 결과 대신 요청한 downstream 중단 사유."""

    LOW_CONFIDENCE = "low_confidence"
    POOR_INPUT_QUALITY = "poor_input_quality"


@dataclass(frozen=True, slots=True)
class RequestContext:
    """입력 요청 하나에서 모든 모듈이 공유하는 문맥. StartRequest에 있는 값만 담는다."""

    session_id: str
    request_id: str
    mode: TranslationMode

    def __post_init__(self) -> None:
        if not self.session_id or not self.request_id:
            raise ValueError("session_id and request_id must not be empty")


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    """세션 맥락에 저장되는 TTS까지 생성 완료된 수어→문장 변환 한 건."""

    request_id: str
    glosses: tuple[str, ...]
    sentence: str
    timestamp: datetime

    def __post_init__(self) -> None:
        if not self.request_id or not self.sentence:
            raise ValueError("request_id and sentence must not be empty")
        _require_utc("timestamp", self.timestamp)


@dataclass(frozen=True, slots=True)
class JpegFrame:
    """촬영 시각과 1 기반 번호가 붙은 JPEG 프레임."""

    frame_index: int
    captured_at: datetime
    jpeg: bytes

    def __post_init__(self) -> None:
        _require_positive("frame_index", self.frame_index)
        _require_utc("captured_at", self.captured_at)
        _require_bytes("jpeg", self.jpeg)


@dataclass(frozen=True, slots=True)
class VideoChunkInput:
    """랜드마크 추출기에 전달하는 순서화된 영상 청크.

    domain_context는 proto처럼 청크마다 오지만, 오케스트레이터가 입력 요청 첫 청크의 값으로
    덮어써서 넘긴다. 그래서 Session은 같은 입력 요청 안에서 항상 같은 값을 받으며
    이 규칙을 따로 구현하지 않는다.
    """

    sequence: int
    width: int
    height: int
    fps: int
    frames: tuple[JpegFrame, ...]
    non_manual_features_enabled: bool = True
    domain_context: str | None = None

    def __post_init__(self) -> None:
        for name in ("sequence", "width", "height", "fps"):
            _require_positive(name, getattr(self, name))
        if not self.frames:
            raise ValueError("frames must not be empty")
        indexes = tuple(frame.frame_index for frame in self.frames)
        if any(current >= following for current, following in zip(indexes, indexes[1:])):
            raise ValueError("frame_index values must be strictly increasing")


@dataclass(frozen=True, slots=True)
class AudioChunkInput:
    """음성 인식기에 전달하는 순서화된 오디오 청크.

    locale·domain_context는 proto처럼 청크마다 오지만, 오케스트레이터가 입력 요청 첫 청크의 값으로
    덮어써서 넘긴다. 그래서 Session은 같은 입력 요청 안에서 항상 같은 값을 받으며
    이 규칙을 따로 구현하지 않는다.
    """

    sequence: int
    captured_at: datetime
    encoding: AudioEncoding
    sample_rate_hz: int
    channels: int
    duration_ms: int
    content: bytes
    locale: str = "ko-KR"
    domain_context: str | None = None

    def __post_init__(self) -> None:
        for name in ("sequence", "sample_rate_hz", "channels", "duration_ms"):
            _require_positive(name, getattr(self, name))
        _require_utc("captured_at", self.captured_at)
        _require_bytes("content", self.content)
        if not self.locale:
            raise ValueError("locale must not be empty")


Float32Array = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class FrameLandmarks:
    """한 영상 프레임에서 검출한 MediaPipe Holistic 좌표. None은 미검출을 뜻한다.

    좌표는 MediaPipe 출력 그대로의 **정규화 값**이다. x·y는 이미지 너비·높이에 대한
    0.0~1.0 비율이고 z는 MediaPipe 상대 깊이다. 픽셀 좌표가 필요한 모델은 어댑터에서
    width·height를 곱한다. 모든 배열은 float32다.

    - pose: (33, 4) — 열은 x, y, z, visibility(0.0~1.0)
    - left_hand, right_hand: (21, 3) — 열은 x, y, z
    - face: (468, 3) 또는 refine_face_landmarks=True의 (478, 3) — 열은 x, y, z.
      478점은 앞 468점이 기본 메시, 뒤 10점이 홍채다.
    """

    frame_index: int
    captured_at: datetime
    pose: Float32Array | None = None
    left_hand: Float32Array | None = None
    right_hand: Float32Array | None = None
    face: Float32Array | None = None

    _SHAPES: ClassVar[dict[str, tuple[tuple[int, int], ...]]] = {
        "pose": ((33, 4),),
        "left_hand": ((21, 3),),
        "right_hand": ((21, 3),),
        "face": ((468, 3), (478, 3)),
    }

    def __post_init__(self) -> None:
        _require_positive("frame_index", self.frame_index)
        _require_utc("captured_at", self.captured_at)
        for name, shapes in self._SHAPES.items():
            value = getattr(self, name)
            if value is not None and (value.shape not in shapes or value.dtype != np.float32):
                allowed = " or ".join(str(shape) for shape in shapes)
                raise ValueError(f"{name} must have shape {allowed} and dtype float32")


@dataclass(frozen=True, slots=True)
class GlossToken:
    """CV가 인식한 단일 gloss와 해당 프레임 범위."""

    gloss: str
    start_frame_index: int
    end_frame_index: int
    confidence: float | None = None
    calibrated: bool = False

    def __post_init__(self) -> None:
        if not self.gloss:
            raise ValueError("gloss must not be empty")
        _require_positive("start_frame_index", self.start_frame_index)
        if self.end_frame_index < self.start_frame_index:
            raise ValueError("end_frame_index must not precede start_frame_index")
        _validate_optional_confidence(self.confidence, self.calibrated)


@dataclass(frozen=True, slots=True)
class SignHypothesis:
    """수어 인식기가 finalize에서 반환하는 최종 가설."""

    last_sequence: int
    tokens: tuple[GlossToken, ...]
    confidence: float | None = None
    calibrated: bool = False
    is_question: bool | None = None
    fallback_reason: SignFallbackReason | None = None
    fallback_retryable: bool | None = None

    def __post_init__(self) -> None:
        _require_positive("last_sequence", self.last_sequence)
        _validate_optional_confidence(self.confidence, self.calibrated)
        if self.fallback_reason is not None and self.tokens:
            raise ValueError("fallback hypothesis must not contain tokens")
        if self.fallback_retryable is not None and self.fallback_reason is None:
            raise ValueError("fallback_retryable requires fallback_reason")

    @property
    def glosses(self) -> tuple[str, ...]:
        """토큰의 gloss 문자열만 입력 순서대로 반환한다."""

        return tuple(token.gloss for token in self.tokens)


@dataclass(frozen=True, slots=True)
class Transcript:
    """음성 인식기가 finalize에서 반환하는 최종 텍스트."""

    last_sequence: int
    text: str
    confidence: float | None = None
    calibrated: bool = False

    def __post_init__(self) -> None:
        _require_positive("last_sequence", self.last_sequence)
        _validate_optional_confidence(self.confidence, self.calibrated)


@dataclass(frozen=True, slots=True)
class GeneratedSentence:
    """LLM이 CV의 gloss를 입력으로 받아 구성한 클라이언트용 자연어 문장."""

    text: str
    source_glosses: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.text:
            raise ValueError("text must not be empty")


@dataclass(frozen=True, slots=True)
class SynthesizedAudio:
    """TTS가 자연어 문장으로부터 만든 WAV 원본 바이트와 재생 정보."""

    encoding: SpeechEncoding
    audio: bytes
    sample_rate_hz: int
    duration_ms: int

    def __post_init__(self) -> None:
        if self.encoding is not SpeechEncoding.WAV:
            raise ValueError("TTS output encoding must be WAV")
        _require_bytes("audio", self.audio)
        _require_positive("sample_rate_hz", self.sample_rate_hz)
        _require_positive("duration_ms", self.duration_ms)


TRANSLATION_ERROR_RETRYABLE: Mapping[str, bool] = MappingProxyType(
    {
        "INVALID_MESSAGE": True,
        "INVALID_MEDIA": False,
        "UNSUPPORTED_MEDIA_FORMAT": False,
        "MODE_INPUT_MISMATCH": False,
        "MODEL_UNAVAILABLE": True,
        "PROCESSING_TIMEOUT": True,
        "INTERNAL_ERROR": False,
    }
)
"""``TranslationError.code`` 7종과 retryable 값. contracts/README.md 오류 표와 같다."""

TRANSLATION_ERROR_CODES: frozenset[str] = frozenset(TRANSLATION_ERROR_RETRYABLE)


class AiModuleError(Exception):
    """오케스트레이터가 proto TranslationError로 변환하는 알려진 모듈 오류."""

    code: ClassVar[str] = "INTERNAL_ERROR"
    retryable: ClassVar[bool] = False


class InvalidInputError(AiModuleError):
    """손상된 JPEG 또는 오디오 입력."""

    code = "INVALID_MEDIA"


class UnsupportedFormatError(AiModuleError):
    """구현체가 지원하지 않는 미디어 형식."""

    code = "UNSUPPORTED_MEDIA_FORMAT"


class ModelUnavailableError(AiModuleError):
    """모델 로드 실패 또는 외부 모델 API 장애."""

    code = "MODEL_UNAVAILABLE"
    retryable = True


class ProcessingTimeoutError(AiModuleError):
    """모듈 자체 제한 시간 초과. 입력 요청 전체 제한 시간은 BE가 RPC cancel로 처리한다."""

    code = "PROCESSING_TIMEOUT"
    retryable = True


class InvalidStateError(AiModuleError):
    """호출 측의 Session 수명주기 위반."""


@runtime_checkable
class LandmarkSession(Protocol):
    """입력 요청별 랜드마크 추출 상태. close 외에는 한 스레드에서만 호출한다."""

    def extract(self, chunk: VideoChunkInput) -> list[FrameLandmarks]:
        """각 입력 프레임의 랜드마크를 같은 순서로 반환한다.

        Args: chunk: 순서 검사가 끝난 영상 청크.
        Returns: 입력 프레임 수와 같은 랜드마크 목록.
        Raises: InvalidInputError, UnsupportedFormatError, ModelUnavailableError,
            ProcessingTimeoutError 또는 수명주기 위반 시 InvalidStateError.
        이 동기 호출은 청크 전체 추론 시간 동안 블로킹될 수 있다.
        """
        ...

    def close(self) -> None:
        """자원을 해제한다. 여러 번, 진행 중인 extract와 동시에 다른 스레드에서 불러도 안전해야 한다."""
        ...


@runtime_checkable
class LandmarkExtractor(Protocol):
    """프로세스 공유 랜드마크 Engine. 모든 메서드는 thread-safe해야 한다."""

    def open(self, ctx: RequestContext) -> LandmarkSession:
        """요청 Session을 만든다. 모델 준비 동안 블로킹되거나 ModelUnavailableError가 날 수 있다."""
        ...


@runtime_checkable
class SignRecognitionSession(Protocol):
    """입력 요청별 수어 인식 상태. open→feed*→finalize→close 순서로 호출한다."""

    def feed(self, sequence: int, landmarks: Sequence[FrameLandmarks]) -> None:
        """랜드마크를 버퍼링하거나 미리 처리한다. 결과는 finalize에서만 만든다."""
        ...

    def finalize(self) -> SignHypothesis:
        """Commit의 입력을 확정하고 최종 가설 하나를 반환한다. 완료까지 블로킹될 수 있다."""
        ...

    def close(self) -> None:
        """자원을 해제한다. 여러 번, 진행 중인 feed·finalize와 동시에 다른 스레드에서 불러도 안전해야 한다."""
        ...


@runtime_checkable
class SignRecognizer(Protocol):
    """프로세스 공유 수어 인식 Engine. open은 thread-safe해야 한다."""

    def open(self, ctx: RequestContext) -> SignRecognitionSession:
        """요청 Session을 만들며 모델 준비 중 ModelUnavailableError가 날 수 있다."""
        ...


@runtime_checkable
class VideoSignRecognitionSession(Protocol):
    """랜드마크 변환 없이 원본 영상 청크를 받는 외부 CV 세션."""

    def feed(self, chunk: VideoChunkInput) -> None: ...

    def finalize(self) -> SignHypothesis: ...

    def close(self) -> None: ...


@runtime_checkable
class VideoSignRecognizer(Protocol):
    """원본 JPEG를 직접 처리하는 수어 인식 Engine."""

    def open(self, ctx: RequestContext) -> VideoSignRecognitionSession: ...


@runtime_checkable
class SpeechRecognitionSession(Protocol):
    """입력 요청별 STT 상태. open→feed*→finalize→close 순서로 호출한다."""

    def feed(self, chunk: AudioChunkInput) -> None:
        """음성 청크를 버퍼링하거나 미리 처리한다. 결과는 finalize에서만 만든다."""
        ...

    def finalize(self) -> Transcript:
        """Commit의 입력을 확정하고 최종 Transcript 하나를 반환한다. 완료까지 블로킹될 수 있다."""
        ...

    def close(self) -> None:
        """자원을 해제한다. 여러 번, 진행 중인 feed·finalize와 동시에 다른 스레드에서 불러도 안전해야 한다."""
        ...


@runtime_checkable
class SpeechRecognizer(Protocol):
    """프로세스 공유 STT Engine. open은 thread-safe해야 한다."""

    def open(self, ctx: RequestContext) -> SpeechRecognitionSession:
        """요청 Session을 만들며 모델 준비 중 ModelUnavailableError가 날 수 있다."""
        ...


@runtime_checkable
class SentenceGenerator(Protocol):
    """상태가 없고 thread-safe한 CV gloss→클라이언트용 자연어 문장 변환기."""

    def compose(
        self,
        ctx: RequestContext,
        hypothesis: SignHypothesis,
        domain_context: str | None = None,
        *,
        history: Sequence[ConversationTurn] = (),
    ) -> GeneratedSentence:
        """최종 가설을 동기 변환한다.

        domain_context는 오케스트레이터가 고정한 입력 요청 첫 VideoChunk의 값이다(없으면 None).
        hypothesis.tokens가 비어 있으면 호출하지 않는 것이 전제이며, 위반 시 구현체는
        ValueError를 낸다. 외부 API 동안 블로킹되며 알려진 모듈 오류를 낼 수 있다.
        """
        ...


@runtime_checkable
class ConversationContextStore(Protocol):
    """세션별 최근 대화를 보관하는 동기 thread-safe 저장소."""

    def load(self, session_id: str) -> tuple[ConversationTurn, ...]: ...

    def append(self, session_id: str, turn: ConversationTurn) -> None: ...

    def clear(self, session_id: str) -> None: ...


@runtime_checkable
class SpeechSynthesizer(Protocol):
    """상태가 없고 thread-safe하며 WAV만 반환하는 TTS 구현 계약."""

    def synthesize(self, ctx: RequestContext, text: str) -> SynthesizedAudio:
        """빈 값이 아닌 text를 동기 합성한다. 추론 동안 블로킹되며 알려진 모듈 오류를 낼 수 있다."""
        ...
