"""Generated descriptors and protobuf wire behavior for the BE–AI contract."""

import pytest
from google.protobuf import descriptor_pb2
from google.protobuf.descriptor import FieldDescriptor
from sms.ai.v1 import sms_ai_pb2

ISO_TIME = "2026-11-04T12:00:00.000Z"


@pytest.mark.parametrize(
    ("field", "payload"),
    [
        ("start_request", sms_ai_pb2.StartRequest(mode=sms_ai_pb2.TRANSLATION_MODE_SPEECH_TO_TEXT)),
        ("video_chunk", sms_ai_pb2.VideoChunk(sequence=1, timestamp=ISO_TIME, width=1, height=1, fps=1)),
        ("audio_chunk", sms_ai_pb2.AudioChunk(sequence=1, timestamp=ISO_TIME, encoding=sms_ai_pb2.AUDIO_ENCODING_OPUS)),
        ("commit", sms_ai_pb2.Commit(last_sequence=1, reason=sms_ai_pb2.COMMIT_REASON_USER_FINISHED)),
    ],
)
def test_request_payloads_round_trip(field: str, payload: object) -> None:
    request = sms_ai_pb2.StreamRequest(session_id="s", request_id="r")
    getattr(request, field).CopyFrom(payload)
    decoded = sms_ai_pb2.StreamRequest.FromString(request.SerializeToString())
    assert decoded == request
    assert decoded.WhichOneof("payload") == field


@pytest.mark.parametrize(
    ("field", "payload"),
    [
        ("final_result", sms_ai_pb2.FinalResult(text="완료")),
        ("fallback_result", sms_ai_pb2.FallbackResult(reason=sms_ai_pb2.FALLBACK_REASON_LOW_CONFIDENCE)),
        ("error", sms_ai_pb2.TranslationError(code="INVALID_MESSAGE")),
    ],
)
def test_response_payloads_round_trip(field: str, payload: object) -> None:
    response = sms_ai_pb2.StreamResponse(session_id="s", request_id="r")
    getattr(response, field).CopyFrom(payload)
    decoded = sms_ai_pb2.StreamResponse.FromString(response.SerializeToString())
    assert decoded == response
    assert decoded.WhichOneof("payload") == field


def test_oneof_replaces_previous_payload() -> None:
    request = sms_ai_pb2.StreamRequest(start_request=sms_ai_pb2.StartRequest())
    request.commit.SetInParent()
    assert request.WhichOneof("payload") == "commit"
    assert not request.HasField("start_request")


def test_translate_stream_is_client_streaming_only() -> None:
    method = sms_ai_pb2.DESCRIPTOR.services_by_name["AIService"].methods_by_name["TranslateStream"]
    assert method.client_streaming is True
    assert method.server_streaming is False


def test_optional_fields_distinguish_absent_from_false_or_zero() -> None:
    video = sms_ai_pb2.VideoChunk()
    assert not video.HasField("non_manual_features_enabled")
    video.non_manual_features_enabled = False
    assert video.HasField("non_manual_features_enabled")
    for message, field in (
        (sms_ai_pb2.FinalResult(), "confidence"),
        (sms_ai_pb2.FallbackResult(), "observed_confidence"),
    ):
        assert not message.HasField(field)
        setattr(message, field, 0.0)
        assert message.HasField(field)
        assert getattr(message, field) == pytest.approx(0.0)


_TYPE_NAMES = {
    getattr(FieldDescriptor, name): name.removeprefix("TYPE_").lower()
    for name in dir(FieldDescriptor)
    if name.startswith("TYPE_")
}


def _label(field: FieldDescriptor) -> str:
    repeated = getattr(field, 'is_repeated', None)
    if repeated is None:
        repeated = field.label == FieldDescriptor.LABEL_REPEATED
    if repeated:
        return "repeated"
    synthetic_or_none = field.containing_oneof is None or field.containing_oneof.name.startswith("_")
    if field.message_type is None and field.has_presence and synthetic_or_none:
        return "optional"
    return ""


def _type_name(field: FieldDescriptor) -> str:
    if field.message_type is not None:
        return field.message_type.full_name
    if field.enum_type is not None:
        return field.enum_type.full_name
    return _TYPE_NAMES[field.type]


# 명세 v2.0 5·6·12절. 번호·타입·repeated/optional이 하나라도 바뀌면 BE와 wire가 어긋난다.
EXPECTED_MESSAGES = {
    "StreamRequest": {
        "session_id": (1, "string", ""),
        "request_id": (2, "string", ""),
        "start_request": (10, "sms.ai.v1.StartRequest", ""),
        "video_chunk": (11, "sms.ai.v1.VideoChunk", ""),
        "audio_chunk": (12, "sms.ai.v1.AudioChunk", ""),
        "commit": (13, "sms.ai.v1.Commit", ""),
    },
    "StartRequest": {"mode": (1, "sms.ai.v1.TranslationMode", "")},
    "VideoFrame": {
        "frame_index": (1, "uint64", ""),
        "captured_at": (2, "string", ""),
        "jpeg_data": (3, "bytes", ""),
    },
    "VideoChunk": {
        "sequence": (1, "uint32", ""),
        "timestamp": (2, "string", ""),
        "fps": (3, "uint32", ""),
        "width": (4, "uint32", ""),
        "height": (5, "uint32", ""),
        "frames": (6, "sms.ai.v1.VideoFrame", "repeated"),
        "non_manual_features_enabled": (7, "bool", "optional"),
        "domain_context": (8, "string", ""),
    },
    "AudioChunk": {
        "sequence": (1, "uint32", ""),
        "timestamp": (2, "string", ""),
        "captured_at": (3, "string", ""),
        "encoding": (4, "sms.ai.v1.AudioEncoding", ""),
        "sample_rate_hz": (5, "uint32", ""),
        "channels": (6, "uint32", ""),
        "duration_ms": (7, "uint32", ""),
        "audio_data": (8, "bytes", ""),
        "locale": (9, "string", ""),
        "domain_context": (10, "string", ""),
    },
    "Commit": {
        "last_sequence": (1, "uint32", ""),
        "reason": (2, "sms.ai.v1.CommitReason", ""),
    },
    "StreamResponse": {
        "session_id": (1, "string", ""),
        "request_id": (2, "string", ""),
        "final_result": (12, "sms.ai.v1.FinalResult", ""),
        "fallback_result": (13, "sms.ai.v1.FallbackResult", ""),
        "error": (14, "sms.ai.v1.TranslationError", ""),
    },
    "SpeechOutput": {
        "encoding": (1, "sms.ai.v1.SpeechEncoding", ""),
        "audio_data": (2, "bytes", ""),
        "duration_ms": (3, "uint32", ""),
    },
    "FinalResult": {
        "text": (1, "string", ""),
        "confidence": (2, "float", "optional"),
        "speech": (3, "sms.ai.v1.SpeechOutput", ""),
        "processing_latency_ms": (4, "uint64", ""),
    },
    "FallbackResult": {
        "reason": (1, "sms.ai.v1.FallbackReason", ""),
        "observed_confidence": (2, "float", "optional"),
        "message": (3, "string", ""),
        "retryable": (4, "bool", ""),
    },
    "TranslationError": {
        "code": (1, "string", ""),
        "message": (2, "string", ""),
        "retryable": (3, "bool", ""),
    },
}

EXPECTED_ENUMS = {
    "TranslationMode": {
        "TRANSLATION_MODE_UNSPECIFIED": 0,
        "TRANSLATION_MODE_SIGN_TO_SPEECH": 1,
        "TRANSLATION_MODE_SPEECH_TO_TEXT": 2,
    },
    "AudioEncoding": {
        "AUDIO_ENCODING_UNSPECIFIED": 0,
        "AUDIO_ENCODING_WEBM_OPUS": 1,
        "AUDIO_ENCODING_OPUS": 2,
        "AUDIO_ENCODING_PCM_S16LE": 3,
    },
    "SpeechEncoding": {"SPEECH_ENCODING_UNSPECIFIED": 0, "SPEECH_ENCODING_WAV": 1},
    "CommitReason": {"COMMIT_REASON_UNSPECIFIED": 0, "COMMIT_REASON_USER_FINISHED": 1},
    "FallbackReason": {
        "FALLBACK_REASON_UNSPECIFIED": 0,
        "FALLBACK_REASON_LOW_CONFIDENCE": 1,
        "FALLBACK_REASON_POOR_INPUT_QUALITY": 2,
    },
}


def test_every_message_matches_v2_specification() -> None:
    assert set(sms_ai_pb2.DESCRIPTOR.message_types_by_name) == set(EXPECTED_MESSAGES)
    for message_name, expected in EXPECTED_MESSAGES.items():
        descriptor = sms_ai_pb2.DESCRIPTOR.message_types_by_name[message_name]
        actual = {field.name: (field.number, _type_name(field), _label(field)) for field in descriptor.fields}
        assert actual == expected, message_name


def test_request_and_response_payload_oneofs_match_v2_specification() -> None:
    assert [field.name for field in sms_ai_pb2.StreamRequest.DESCRIPTOR.oneofs_by_name["payload"].fields] == [
        "start_request",
        "video_chunk",
        "audio_chunk",
        "commit",
    ]
    assert [field.name for field in sms_ai_pb2.StreamResponse.DESCRIPTOR.oneofs_by_name["payload"].fields] == [
        "final_result",
        "fallback_result",
        "error",
    ]


def test_every_enum_matches_v2_specification() -> None:
    assert set(sms_ai_pb2.DESCRIPTOR.enum_types_by_name) == set(EXPECTED_ENUMS)
    for enum_name, expected in EXPECTED_ENUMS.items():
        descriptor = sms_ai_pb2.DESCRIPTOR.enum_types_by_name[enum_name]
        assert {value.name: value.number for value in descriptor.values} == expected, enum_name


def test_service_has_only_translate_stream() -> None:
    service = sms_ai_pb2.DESCRIPTOR.services_by_name["AIService"]
    assert set(sms_ai_pb2.DESCRIPTOR.services_by_name) == {"AIService"}
    assert [method.name for method in service.methods] == ["TranslateStream"]
    method = service.methods_by_name["TranslateStream"]
    assert (method.input_type.name, method.output_type.name) == ("StreamRequest", "StreamResponse")


def test_removed_fields_are_reserved() -> None:
    request_proto = descriptor_pb2.DescriptorProto()
    sms_ai_pb2.StreamRequest.DESCRIPTOR.CopyToProto(request_proto)
    assert {(item.start, item.end) for item in request_proto.reserved_range} == {(14, 15)}
    assert set(request_proto.reserved_name) == {"start_session", "end_session"}

    response_proto = descriptor_pb2.DescriptorProto()
    sms_ai_pb2.StreamResponse.DESCRIPTOR.CopyToProto(response_proto)
    assert {(item.start, item.end) for item in response_proto.reserved_range} == {(10, 11), (11, 12), (15, 16)}
    assert set(response_proto.reserved_name) == {"session_ready", "partial_result", "session_ended"}


def test_large_jpeg_bytes_round_trip() -> None:
    jpeg = b"j" * (1024 * 1024)
    frame = sms_ai_pb2.VideoFrame(frame_index=1, captured_at=ISO_TIME, jpeg_data=jpeg)
    decoded = sms_ai_pb2.VideoFrame.FromString(frame.SerializeToString())
    assert decoded.jpeg_data == jpeg
