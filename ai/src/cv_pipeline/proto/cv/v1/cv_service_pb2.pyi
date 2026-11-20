from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from typing import ClassVar as _ClassVar, Iterable as _Iterable, Mapping as _Mapping, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class ControlAction(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    CONTROL_ACTION_UNSPECIFIED: _ClassVar[ControlAction]
    FLUSH: _ClassVar[ControlAction]
    CANCEL: _ClassVar[ControlAction]
    PAUSE: _ClassVar[ControlAction]
    RESUME: _ClassVar[ControlAction]

class EndAction(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    END_ACTION_UNSPECIFIED: _ClassVar[EndAction]
    FLUSH_PENDING: _ClassVar[EndAction]
    CANCEL_PENDING: _ClassVar[EndAction]

class EventType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    EVENT_TYPE_UNSPECIFIED: _ClassVar[EventType]
    SESSION_READY: _ClassVar[EventType]
    STATUS: _ClassVar[EventType]
    PARTIAL_RESULT: _ClassVar[EventType]
    CV_RESULT: _ClassVar[EventType]
    FALLBACK: _ClassVar[EventType]
    ERROR: _ClassVar[EventType]
    SESSION_ENDED: _ClassVar[EventType]

class UtteranceState(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    UTTERANCE_STATE_UNSPECIFIED: _ClassVar[UtteranceState]
    RECEIVING: _ClassVar[UtteranceState]
    FINALIZING: _ClassVar[UtteranceState]
    FINALIZED: _ClassVar[UtteranceState]
    CANCELLED: _ClassVar[UtteranceState]
    FAILED: _ClassVar[UtteranceState]

class CalibrationStatus(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    CALIBRATION_STATUS_UNSPECIFIED: _ClassVar[CalibrationStatus]
    CALIBRATED_OPENPOSE15: _ClassVar[CalibrationStatus]
    OUT_OF_DOMAIN: _ClassVar[CalibrationStatus]
    INPUT_REJECTED: _ClassVar[CalibrationStatus]
    INSUFFICIENT_CALIBRATION_DATA: _ClassVar[CalibrationStatus]
    PARTIAL_NOT_CALIBRATED: _ClassVar[CalibrationStatus]
    TRANSFERRED_OPENPOSE15_UNVALIDATED: _ClassVar[CalibrationStatus]
    CALIBRATED_NATIVE15: _ClassVar[CalibrationStatus]
    TRANSFERRED_DWPOSE15_UNVALIDATED: _ClassVar[CalibrationStatus]

class QuestionStatus(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    QUESTION_STATUS_UNSPECIFIED: _ClassVar[QuestionStatus]
    QUESTION_OK: _ClassVar[QuestionStatus]
    INSUFFICIENT_FACE_DATA: _ClassVar[QuestionStatus]
    EXPERIMENTAL_DOMAIN_TRANSFER: _ClassVar[QuestionStatus]
    QUESTION_DISABLED: _ClassVar[QuestionStatus]
    QUESTION_INPUT_REJECTED: _ClassVar[QuestionStatus]

class QualityStatus(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    QUALITY_STATUS_UNSPECIFIED: _ClassVar[QualityStatus]
    OK: _ClassVar[QualityStatus]
    NEEDS_REVIEW: _ClassVar[QualityStatus]
    INVALID_INPUT: _ClassVar[QualityStatus]

class FallbackReason(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    FALLBACK_REASON_UNSPECIFIED: _ClassVar[FallbackReason]
    INSUFFICIENT_LANDMARKS: _ClassVar[FallbackReason]
    EMPTY_RECOGNITION: _ClassVar[FallbackReason]
    LOW_CONFIDENCE: _ClassVar[FallbackReason]
    UNCALIBRATED_DOMAIN: _ClassVar[FallbackReason]
    INVALID_TIMING: _ClassVar[FallbackReason]

class ErrorCode(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    ERROR_CODE_UNSPECIFIED: _ClassVar[ErrorCode]
    INVALID_MESSAGE: _ClassVar[ErrorCode]
    INVALID_MEDIA: _ClassVar[ErrorCode]
    SESSION_NOT_FOUND: _ClassVar[ErrorCode]
    SESSION_CONFLICT: _ClassVar[ErrorCode]
    SEQUENCE_CONFLICT: _ClassVar[ErrorCode]
    SEQUENCE_GAP: _ClassVar[ErrorCode]
    UTTERANCE_CLOSED: _ClassVar[ErrorCode]
    INVALID_STATE: _ClassVar[ErrorCode]
    RESOURCE_EXHAUSTED: _ClassVar[ErrorCode]
    PROCESSING_TIMEOUT: _ClassVar[ErrorCode]
    PROCESSING_CANCELLED: _ClassVar[ErrorCode]
    INTERNAL_ERROR: _ClassVar[ErrorCode]
    SESSION_EXPIRED: _ClassVar[ErrorCode]
CONTROL_ACTION_UNSPECIFIED: ControlAction
FLUSH: ControlAction
CANCEL: ControlAction
PAUSE: ControlAction
RESUME: ControlAction
END_ACTION_UNSPECIFIED: EndAction
FLUSH_PENDING: EndAction
CANCEL_PENDING: EndAction
EVENT_TYPE_UNSPECIFIED: EventType
SESSION_READY: EventType
STATUS: EventType
PARTIAL_RESULT: EventType
CV_RESULT: EventType
FALLBACK: EventType
ERROR: EventType
SESSION_ENDED: EventType
UTTERANCE_STATE_UNSPECIFIED: UtteranceState
RECEIVING: UtteranceState
FINALIZING: UtteranceState
FINALIZED: UtteranceState
CANCELLED: UtteranceState
FAILED: UtteranceState
CALIBRATION_STATUS_UNSPECIFIED: CalibrationStatus
CALIBRATED_OPENPOSE15: CalibrationStatus
OUT_OF_DOMAIN: CalibrationStatus
INPUT_REJECTED: CalibrationStatus
INSUFFICIENT_CALIBRATION_DATA: CalibrationStatus
PARTIAL_NOT_CALIBRATED: CalibrationStatus
TRANSFERRED_OPENPOSE15_UNVALIDATED: CalibrationStatus
CALIBRATED_NATIVE15: CalibrationStatus
TRANSFERRED_DWPOSE15_UNVALIDATED: CalibrationStatus
QUESTION_STATUS_UNSPECIFIED: QuestionStatus
QUESTION_OK: QuestionStatus
INSUFFICIENT_FACE_DATA: QuestionStatus
EXPERIMENTAL_DOMAIN_TRANSFER: QuestionStatus
QUESTION_DISABLED: QuestionStatus
QUESTION_INPUT_REJECTED: QuestionStatus
QUALITY_STATUS_UNSPECIFIED: QualityStatus
OK: QualityStatus
NEEDS_REVIEW: QualityStatus
INVALID_INPUT: QualityStatus
FALLBACK_REASON_UNSPECIFIED: FallbackReason
INSUFFICIENT_LANDMARKS: FallbackReason
EMPTY_RECOGNITION: FallbackReason
LOW_CONFIDENCE: FallbackReason
UNCALIBRATED_DOMAIN: FallbackReason
INVALID_TIMING: FallbackReason
ERROR_CODE_UNSPECIFIED: ErrorCode
INVALID_MESSAGE: ErrorCode
INVALID_MEDIA: ErrorCode
SESSION_NOT_FOUND: ErrorCode
SESSION_CONFLICT: ErrorCode
SEQUENCE_CONFLICT: ErrorCode
SEQUENCE_GAP: ErrorCode
UTTERANCE_CLOSED: ErrorCode
INVALID_STATE: ErrorCode
RESOURCE_EXHAUSTED: ErrorCode
PROCESSING_TIMEOUT: ErrorCode
PROCESSING_CANCELLED: ErrorCode
INTERNAL_ERROR: ErrorCode
SESSION_EXPIRED: ErrorCode

class HealthRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class HealthResponse(_message.Message):
    __slots__ = ("ready", "model_version", "checkpoint_sha256", "profile_sha256", "contract_version")
    READY_FIELD_NUMBER: _ClassVar[int]
    MODEL_VERSION_FIELD_NUMBER: _ClassVar[int]
    CHECKPOINT_SHA256_FIELD_NUMBER: _ClassVar[int]
    PROFILE_SHA256_FIELD_NUMBER: _ClassVar[int]
    CONTRACT_VERSION_FIELD_NUMBER: _ClassVar[int]
    ready: bool
    model_version: str
    checkpoint_sha256: str
    profile_sha256: str
    contract_version: str
    def __init__(self, ready: bool = ..., model_version: _Optional[str] = ..., checkpoint_sha256: _Optional[str] = ..., profile_sha256: _Optional[str] = ..., contract_version: _Optional[str] = ...) -> None: ...

class CvRequest(_message.Message):
    __slots__ = ("api_version", "session_id", "request_sequence", "timestamp", "start_session", "sign_frame", "control", "end_session", "get_status", "preview")
    API_VERSION_FIELD_NUMBER: _ClassVar[int]
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    REQUEST_SEQUENCE_FIELD_NUMBER: _ClassVar[int]
    TIMESTAMP_FIELD_NUMBER: _ClassVar[int]
    START_SESSION_FIELD_NUMBER: _ClassVar[int]
    SIGN_FRAME_FIELD_NUMBER: _ClassVar[int]
    CONTROL_FIELD_NUMBER: _ClassVar[int]
    END_SESSION_FIELD_NUMBER: _ClassVar[int]
    GET_STATUS_FIELD_NUMBER: _ClassVar[int]
    PREVIEW_FIELD_NUMBER: _ClassVar[int]
    api_version: int
    session_id: str
    request_sequence: int
    timestamp: str
    start_session: StartSession
    sign_frame: SignFrame
    control: Control
    end_session: EndSession
    get_status: GetStatus
    preview: Preview
    def __init__(self, api_version: _Optional[int] = ..., session_id: _Optional[str] = ..., request_sequence: _Optional[int] = ..., timestamp: _Optional[str] = ..., start_session: _Optional[_Union[StartSession, _Mapping]] = ..., sign_frame: _Optional[_Union[SignFrame, _Mapping]] = ..., control: _Optional[_Union[Control, _Mapping]] = ..., end_session: _Optional[_Union[EndSession, _Mapping]] = ..., get_status: _Optional[_Union[GetStatus, _Mapping]] = ..., preview: _Optional[_Union[Preview, _Mapping]] = ...) -> None: ...

class StartSession(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class Frame(_message.Message):
    __slots__ = ("frame_index", "captured_at", "jpeg")
    FRAME_INDEX_FIELD_NUMBER: _ClassVar[int]
    CAPTURED_AT_FIELD_NUMBER: _ClassVar[int]
    JPEG_FIELD_NUMBER: _ClassVar[int]
    frame_index: int
    captured_at: str
    jpeg: bytes
    def __init__(self, frame_index: _Optional[int] = ..., captured_at: _Optional[str] = ..., jpeg: _Optional[bytes] = ...) -> None: ...

class SignFrame(_message.Message):
    __slots__ = ("utterance_id", "frames", "width", "height", "fps", "non_manual_features_enabled", "domain_context")
    UTTERANCE_ID_FIELD_NUMBER: _ClassVar[int]
    FRAMES_FIELD_NUMBER: _ClassVar[int]
    WIDTH_FIELD_NUMBER: _ClassVar[int]
    HEIGHT_FIELD_NUMBER: _ClassVar[int]
    FPS_FIELD_NUMBER: _ClassVar[int]
    NON_MANUAL_FEATURES_ENABLED_FIELD_NUMBER: _ClassVar[int]
    DOMAIN_CONTEXT_FIELD_NUMBER: _ClassVar[int]
    utterance_id: str
    frames: _containers.RepeatedCompositeFieldContainer[Frame]
    width: int
    height: int
    fps: int
    non_manual_features_enabled: bool
    domain_context: str
    def __init__(self, utterance_id: _Optional[str] = ..., frames: _Optional[_Iterable[_Union[Frame, _Mapping]]] = ..., width: _Optional[int] = ..., height: _Optional[int] = ..., fps: _Optional[int] = ..., non_manual_features_enabled: bool = ..., domain_context: _Optional[str] = ...) -> None: ...

class Control(_message.Message):
    __slots__ = ("action", "utterance_id", "last_frame_index", "last_sign_request_sequence")
    ACTION_FIELD_NUMBER: _ClassVar[int]
    UTTERANCE_ID_FIELD_NUMBER: _ClassVar[int]
    LAST_FRAME_INDEX_FIELD_NUMBER: _ClassVar[int]
    LAST_SIGN_REQUEST_SEQUENCE_FIELD_NUMBER: _ClassVar[int]
    action: ControlAction
    utterance_id: str
    last_frame_index: int
    last_sign_request_sequence: int
    def __init__(self, action: _Optional[_Union[ControlAction, str]] = ..., utterance_id: _Optional[str] = ..., last_frame_index: _Optional[int] = ..., last_sign_request_sequence: _Optional[int] = ...) -> None: ...

class EndSession(_message.Message):
    __slots__ = ("action", "utterance_id", "last_frame_index", "last_sign_request_sequence")
    ACTION_FIELD_NUMBER: _ClassVar[int]
    UTTERANCE_ID_FIELD_NUMBER: _ClassVar[int]
    LAST_FRAME_INDEX_FIELD_NUMBER: _ClassVar[int]
    LAST_SIGN_REQUEST_SEQUENCE_FIELD_NUMBER: _ClassVar[int]
    action: EndAction
    utterance_id: str
    last_frame_index: int
    last_sign_request_sequence: int
    def __init__(self, action: _Optional[_Union[EndAction, str]] = ..., utterance_id: _Optional[str] = ..., last_frame_index: _Optional[int] = ..., last_sign_request_sequence: _Optional[int] = ...) -> None: ...

class GetStatus(_message.Message):
    __slots__ = ("utterance_id",)
    UTTERANCE_ID_FIELD_NUMBER: _ClassVar[int]
    utterance_id: str
    def __init__(self, utterance_id: _Optional[str] = ...) -> None: ...

class Preview(_message.Message):
    __slots__ = ("utterance_id",)
    UTTERANCE_ID_FIELD_NUMBER: _ClassVar[int]
    utterance_id: str
    def __init__(self, utterance_id: _Optional[str] = ...) -> None: ...

class Capabilities(_message.Message):
    __slots__ = ("video_fps", "max_frames_per_chunk", "personal_expression_calibration", "preview_enabled", "camera_confidence_calibrated", "automatic_camera_finalization", "max_frames_per_utterance", "max_message_bytes", "idle_timeout_sec", "max_width", "max_height", "max_pixels", "max_jpeg_bytes", "max_utterance_bytes", "max_pending_frames", "max_pending_image_bytes", "max_utterance_duration_sec", "final_timeout_ms")
    VIDEO_FPS_FIELD_NUMBER: _ClassVar[int]
    MAX_FRAMES_PER_CHUNK_FIELD_NUMBER: _ClassVar[int]
    PERSONAL_EXPRESSION_CALIBRATION_FIELD_NUMBER: _ClassVar[int]
    PREVIEW_ENABLED_FIELD_NUMBER: _ClassVar[int]
    CAMERA_CONFIDENCE_CALIBRATED_FIELD_NUMBER: _ClassVar[int]
    AUTOMATIC_CAMERA_FINALIZATION_FIELD_NUMBER: _ClassVar[int]
    MAX_FRAMES_PER_UTTERANCE_FIELD_NUMBER: _ClassVar[int]
    MAX_MESSAGE_BYTES_FIELD_NUMBER: _ClassVar[int]
    IDLE_TIMEOUT_SEC_FIELD_NUMBER: _ClassVar[int]
    MAX_WIDTH_FIELD_NUMBER: _ClassVar[int]
    MAX_HEIGHT_FIELD_NUMBER: _ClassVar[int]
    MAX_PIXELS_FIELD_NUMBER: _ClassVar[int]
    MAX_JPEG_BYTES_FIELD_NUMBER: _ClassVar[int]
    MAX_UTTERANCE_BYTES_FIELD_NUMBER: _ClassVar[int]
    MAX_PENDING_FRAMES_FIELD_NUMBER: _ClassVar[int]
    MAX_PENDING_IMAGE_BYTES_FIELD_NUMBER: _ClassVar[int]
    MAX_UTTERANCE_DURATION_SEC_FIELD_NUMBER: _ClassVar[int]
    FINAL_TIMEOUT_MS_FIELD_NUMBER: _ClassVar[int]
    video_fps: int
    max_frames_per_chunk: int
    personal_expression_calibration: bool
    preview_enabled: bool
    camera_confidence_calibrated: bool
    automatic_camera_finalization: bool
    max_frames_per_utterance: int
    max_message_bytes: int
    idle_timeout_sec: int
    max_width: int
    max_height: int
    max_pixels: int
    max_jpeg_bytes: int
    max_utterance_bytes: int
    max_pending_frames: int
    max_pending_image_bytes: int
    max_utterance_duration_sec: int
    final_timeout_ms: int
    def __init__(self, video_fps: _Optional[int] = ..., max_frames_per_chunk: _Optional[int] = ..., personal_expression_calibration: bool = ..., preview_enabled: bool = ..., camera_confidence_calibrated: bool = ..., automatic_camera_finalization: bool = ..., max_frames_per_utterance: _Optional[int] = ..., max_message_bytes: _Optional[int] = ..., idle_timeout_sec: _Optional[int] = ..., max_width: _Optional[int] = ..., max_height: _Optional[int] = ..., max_pixels: _Optional[int] = ..., max_jpeg_bytes: _Optional[int] = ..., max_utterance_bytes: _Optional[int] = ..., max_pending_frames: _Optional[int] = ..., max_pending_image_bytes: _Optional[int] = ..., max_utterance_duration_sec: _Optional[int] = ..., final_timeout_ms: _Optional[int] = ...) -> None: ...

class Status(_message.Message):
    __slots__ = ("state", "accepted_frame_index", "processed_frame_index", "processed_request_sequence", "pending_frames", "missing_frame_indices", "observed_fps", "paused", "duplicate", "detail", "extraction_latency_ms_total")
    STATE_FIELD_NUMBER: _ClassVar[int]
    ACCEPTED_FRAME_INDEX_FIELD_NUMBER: _ClassVar[int]
    PROCESSED_FRAME_INDEX_FIELD_NUMBER: _ClassVar[int]
    PROCESSED_REQUEST_SEQUENCE_FIELD_NUMBER: _ClassVar[int]
    PENDING_FRAMES_FIELD_NUMBER: _ClassVar[int]
    MISSING_FRAME_INDICES_FIELD_NUMBER: _ClassVar[int]
    OBSERVED_FPS_FIELD_NUMBER: _ClassVar[int]
    PAUSED_FIELD_NUMBER: _ClassVar[int]
    DUPLICATE_FIELD_NUMBER: _ClassVar[int]
    DETAIL_FIELD_NUMBER: _ClassVar[int]
    EXTRACTION_LATENCY_MS_TOTAL_FIELD_NUMBER: _ClassVar[int]
    state: UtteranceState
    accepted_frame_index: int
    processed_frame_index: int
    processed_request_sequence: int
    pending_frames: int
    missing_frame_indices: _containers.RepeatedScalarFieldContainer[int]
    observed_fps: float
    paused: bool
    duplicate: bool
    detail: str
    extraction_latency_ms_total: float
    def __init__(self, state: _Optional[_Union[UtteranceState, str]] = ..., accepted_frame_index: _Optional[int] = ..., processed_frame_index: _Optional[int] = ..., processed_request_sequence: _Optional[int] = ..., pending_frames: _Optional[int] = ..., missing_frame_indices: _Optional[_Iterable[int]] = ..., observed_fps: _Optional[float] = ..., paused: bool = ..., duplicate: bool = ..., detail: _Optional[str] = ..., extraction_latency_ms_total: _Optional[float] = ...) -> None: ...

class GlossOccurrence(_message.Message):
    __slots__ = ("index", "gloss", "raw_score", "confidence", "emission_start_model_frame", "emission_end_model_frame", "emission_start_sec", "emission_end_sec")
    INDEX_FIELD_NUMBER: _ClassVar[int]
    GLOSS_FIELD_NUMBER: _ClassVar[int]
    RAW_SCORE_FIELD_NUMBER: _ClassVar[int]
    CONFIDENCE_FIELD_NUMBER: _ClassVar[int]
    EMISSION_START_MODEL_FRAME_FIELD_NUMBER: _ClassVar[int]
    EMISSION_END_MODEL_FRAME_FIELD_NUMBER: _ClassVar[int]
    EMISSION_START_SEC_FIELD_NUMBER: _ClassVar[int]
    EMISSION_END_SEC_FIELD_NUMBER: _ClassVar[int]
    index: int
    gloss: str
    raw_score: float
    confidence: float
    emission_start_model_frame: int
    emission_end_model_frame: int
    emission_start_sec: float
    emission_end_sec: float
    def __init__(self, index: _Optional[int] = ..., gloss: _Optional[str] = ..., raw_score: _Optional[float] = ..., confidence: _Optional[float] = ..., emission_start_model_frame: _Optional[int] = ..., emission_end_model_frame: _Optional[int] = ..., emission_start_sec: _Optional[float] = ..., emission_end_sec: _Optional[float] = ...) -> None: ...

class CvResult(_message.Message):
    __slots__ = ("utterance_id", "processed_request_sequence", "is_final", "revision", "glosses", "token_confidences", "confidence", "confidence_scope", "is_question", "question_confidence", "question_score", "raw_score", "calibration_status", "question_status", "quality_status", "input_source", "model_version", "profile_sha256", "feature_version", "mapping_version", "time_policy", "input_frames", "model_frames", "observed_fps", "model_timebase_fps", "inference_latency_ms", "queue_wait_ms", "cv_finalize_latency_ms", "domain_context", "ctc_time_origin", "extraction_latency_ms_total")
    UTTERANCE_ID_FIELD_NUMBER: _ClassVar[int]
    PROCESSED_REQUEST_SEQUENCE_FIELD_NUMBER: _ClassVar[int]
    IS_FINAL_FIELD_NUMBER: _ClassVar[int]
    REVISION_FIELD_NUMBER: _ClassVar[int]
    GLOSSES_FIELD_NUMBER: _ClassVar[int]
    TOKEN_CONFIDENCES_FIELD_NUMBER: _ClassVar[int]
    CONFIDENCE_FIELD_NUMBER: _ClassVar[int]
    CONFIDENCE_SCOPE_FIELD_NUMBER: _ClassVar[int]
    IS_QUESTION_FIELD_NUMBER: _ClassVar[int]
    QUESTION_CONFIDENCE_FIELD_NUMBER: _ClassVar[int]
    QUESTION_SCORE_FIELD_NUMBER: _ClassVar[int]
    RAW_SCORE_FIELD_NUMBER: _ClassVar[int]
    CALIBRATION_STATUS_FIELD_NUMBER: _ClassVar[int]
    QUESTION_STATUS_FIELD_NUMBER: _ClassVar[int]
    QUALITY_STATUS_FIELD_NUMBER: _ClassVar[int]
    INPUT_SOURCE_FIELD_NUMBER: _ClassVar[int]
    MODEL_VERSION_FIELD_NUMBER: _ClassVar[int]
    PROFILE_SHA256_FIELD_NUMBER: _ClassVar[int]
    FEATURE_VERSION_FIELD_NUMBER: _ClassVar[int]
    MAPPING_VERSION_FIELD_NUMBER: _ClassVar[int]
    TIME_POLICY_FIELD_NUMBER: _ClassVar[int]
    INPUT_FRAMES_FIELD_NUMBER: _ClassVar[int]
    MODEL_FRAMES_FIELD_NUMBER: _ClassVar[int]
    OBSERVED_FPS_FIELD_NUMBER: _ClassVar[int]
    MODEL_TIMEBASE_FPS_FIELD_NUMBER: _ClassVar[int]
    INFERENCE_LATENCY_MS_FIELD_NUMBER: _ClassVar[int]
    QUEUE_WAIT_MS_FIELD_NUMBER: _ClassVar[int]
    CV_FINALIZE_LATENCY_MS_FIELD_NUMBER: _ClassVar[int]
    DOMAIN_CONTEXT_FIELD_NUMBER: _ClassVar[int]
    CTC_TIME_ORIGIN_FIELD_NUMBER: _ClassVar[int]
    EXTRACTION_LATENCY_MS_TOTAL_FIELD_NUMBER: _ClassVar[int]
    utterance_id: str
    processed_request_sequence: int
    is_final: bool
    revision: int
    glosses: _containers.RepeatedScalarFieldContainer[str]
    token_confidences: _containers.RepeatedCompositeFieldContainer[GlossOccurrence]
    confidence: float
    confidence_scope: str
    is_question: bool
    question_confidence: float
    question_score: float
    raw_score: float
    calibration_status: CalibrationStatus
    question_status: QuestionStatus
    quality_status: QualityStatus
    input_source: str
    model_version: str
    profile_sha256: str
    feature_version: str
    mapping_version: str
    time_policy: str
    input_frames: int
    model_frames: int
    observed_fps: float
    model_timebase_fps: float
    inference_latency_ms: float
    queue_wait_ms: float
    cv_finalize_latency_ms: float
    domain_context: str
    ctc_time_origin: str
    extraction_latency_ms_total: float
    def __init__(self, utterance_id: _Optional[str] = ..., processed_request_sequence: _Optional[int] = ..., is_final: bool = ..., revision: _Optional[int] = ..., glosses: _Optional[_Iterable[str]] = ..., token_confidences: _Optional[_Iterable[_Union[GlossOccurrence, _Mapping]]] = ..., confidence: _Optional[float] = ..., confidence_scope: _Optional[str] = ..., is_question: bool = ..., question_confidence: _Optional[float] = ..., question_score: _Optional[float] = ..., raw_score: _Optional[float] = ..., calibration_status: _Optional[_Union[CalibrationStatus, str]] = ..., question_status: _Optional[_Union[QuestionStatus, str]] = ..., quality_status: _Optional[_Union[QualityStatus, str]] = ..., input_source: _Optional[str] = ..., model_version: _Optional[str] = ..., profile_sha256: _Optional[str] = ..., feature_version: _Optional[str] = ..., mapping_version: _Optional[str] = ..., time_policy: _Optional[str] = ..., input_frames: _Optional[int] = ..., model_frames: _Optional[int] = ..., observed_fps: _Optional[float] = ..., model_timebase_fps: _Optional[float] = ..., inference_latency_ms: _Optional[float] = ..., queue_wait_ms: _Optional[float] = ..., cv_finalize_latency_ms: _Optional[float] = ..., domain_context: _Optional[str] = ..., ctc_time_origin: _Optional[str] = ..., extraction_latency_ms_total: _Optional[float] = ...) -> None: ...

class Fallback(_message.Message):
    __slots__ = ("reason", "observed_confidence", "threshold", "retryable", "message", "diagnostic_result")
    REASON_FIELD_NUMBER: _ClassVar[int]
    OBSERVED_CONFIDENCE_FIELD_NUMBER: _ClassVar[int]
    THRESHOLD_FIELD_NUMBER: _ClassVar[int]
    RETRYABLE_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    DIAGNOSTIC_RESULT_FIELD_NUMBER: _ClassVar[int]
    reason: FallbackReason
    observed_confidence: float
    threshold: float
    retryable: bool
    message: str
    diagnostic_result: CvResult
    def __init__(self, reason: _Optional[_Union[FallbackReason, str]] = ..., observed_confidence: _Optional[float] = ..., threshold: _Optional[float] = ..., retryable: bool = ..., message: _Optional[str] = ..., diagnostic_result: _Optional[_Union[CvResult, _Mapping]] = ...) -> None: ...

class CvError(_message.Message):
    __slots__ = ("code", "message", "retryable", "missing_frame_indices")
    CODE_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    RETRYABLE_FIELD_NUMBER: _ClassVar[int]
    MISSING_FRAME_INDICES_FIELD_NUMBER: _ClassVar[int]
    code: ErrorCode
    message: str
    retryable: bool
    missing_frame_indices: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, code: _Optional[_Union[ErrorCode, str]] = ..., message: _Optional[str] = ..., retryable: bool = ..., missing_frame_indices: _Optional[_Iterable[int]] = ...) -> None: ...

class SessionEnded(_message.Message):
    __slots__ = ("cancelled_pending",)
    CANCELLED_PENDING_FIELD_NUMBER: _ClassVar[int]
    cancelled_pending: bool
    def __init__(self, cancelled_pending: bool = ...) -> None: ...

class CvEvent(_message.Message):
    __slots__ = ("api_version", "session_id", "request_sequence", "utterance_id", "type", "ready", "status", "result", "fallback", "error", "ended")
    API_VERSION_FIELD_NUMBER: _ClassVar[int]
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    REQUEST_SEQUENCE_FIELD_NUMBER: _ClassVar[int]
    UTTERANCE_ID_FIELD_NUMBER: _ClassVar[int]
    TYPE_FIELD_NUMBER: _ClassVar[int]
    READY_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    RESULT_FIELD_NUMBER: _ClassVar[int]
    FALLBACK_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    ENDED_FIELD_NUMBER: _ClassVar[int]
    api_version: int
    session_id: str
    request_sequence: int
    utterance_id: str
    type: EventType
    ready: Capabilities
    status: Status
    result: CvResult
    fallback: Fallback
    error: CvError
    ended: SessionEnded
    def __init__(self, api_version: _Optional[int] = ..., session_id: _Optional[str] = ..., request_sequence: _Optional[int] = ..., utterance_id: _Optional[str] = ..., type: _Optional[_Union[EventType, str]] = ..., ready: _Optional[_Union[Capabilities, _Mapping]] = ..., status: _Optional[_Union[Status, _Mapping]] = ..., result: _Optional[_Union[CvResult, _Mapping]] = ..., fallback: _Optional[_Union[Fallback, _Mapping]] = ..., error: _Optional[_Union[CvError, _Mapping]] = ..., ended: _Optional[_Union[SessionEnded, _Mapping]] = ...) -> None: ...
