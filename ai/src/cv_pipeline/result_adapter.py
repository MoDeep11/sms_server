"""CV runtime -> protobuf, preserving estimated values and validation status."""
from __future__ import annotations

from .canonical_schema import FEATURE_VERSION
from .proto.cv.v1 import cv_service_pb2 as pb

CALIBRATION = {'calibrated_native15':pb.CALIBRATED_NATIVE15,
               'calibrated_openpose15':pb.CALIBRATED_OPENPOSE15, 'out_of_domain':pb.OUT_OF_DOMAIN,
               'input_rejected':pb.INPUT_REJECTED, 'insufficient_calibration_data':pb.INSUFFICIENT_CALIBRATION_DATA,
               'partial_not_calibrated':pb.PARTIAL_NOT_CALIBRATED,
               'transferred_openpose15_unvalidated':pb.TRANSFERRED_OPENPOSE15_UNVALIDATED,
               'transferred_dwpose15_unvalidated':pb.TRANSFERRED_DWPOSE15_UNVALIDATED}
QUESTION = {'ok':pb.QUESTION_OK, 'insufficient_face_data':pb.INSUFFICIENT_FACE_DATA,
            'experimental_domain_transfer':pb.EXPERIMENTAL_DOMAIN_TRANSFER,
            'disabled':pb.QUESTION_DISABLED, 'input_rejected':pb.QUESTION_INPUT_REJECTED}
QUALITY = {'ok':pb.OK, 'needs_review':pb.NEEDS_REVIEW, 'invalid_input':pb.INVALID_INPUT}


def result_message(value: dict, *, utterance_id: str, processed: int, revision: int,
                   is_final: bool, observed_fps: float, domain_context: str) -> pb.CvResult:
    result = pb.CvResult(utterance_id=utterance_id, processed_request_sequence=processed,
                        is_final=is_final, revision=revision, glosses=value['glosses'],
                        confidence_scope='sentence_exact_match',
                        calibration_status=CALIBRATION[value['calibration_status']],
                        question_status=QUESTION[value['question_status']], quality_status=QUALITY[value['status']],
                        input_source=value['input_source'], model_version=value['model_version'],
                        profile_sha256=value['profile_sha256'], feature_version=FEATURE_VERSION,
                        mapping_version=value.get('input_mapping_version','mediapipe-canonical74-v2'),
                        time_policy=value.get('time_policy',''), input_frames=value.get('input_frames',0),
                        model_frames=value.get('model_frames',0), observed_fps=observed_fps,
                        model_timebase_fps=value.get('model_timebase_fps',30.),
                        inference_latency_ms=value.get('inference_latency_ms',0),
                        queue_wait_ms=value.get('queue_wait_ms',0), domain_context=domain_context,
                        ctc_time_origin='first supplied sample')
    for name in ['confidence','is_question','question_confidence','question_score','raw_score']:
        if value.get(name) is not None:setattr(result,name,value[name])
    for token in value['token_confidences']:
        span=token['ctc_emission_span'];times=token['ctc_emission_time_sec']
        item=result.token_confidences.add(index=token['index'],gloss=token['gloss'],raw_score=token['raw_score'],
                                          emission_start_model_frame=span[0],emission_end_model_frame=span[1],
                                          emission_start_sec=times[0],emission_end_sec=times[1])
        if token['confidence'] is not None:item.confidence=token['confidence']
    return result


def quality_fallback(result: pb.CvResult, threshold: float) -> pb.Fallback | None:
    if result.quality_status==pb.INVALID_INPUT:reason=pb.INSUFFICIENT_LANDMARKS
    elif not result.glosses:reason=pb.EMPTY_RECOGNITION
    elif result.calibration_status not in (pb.CALIBRATED_OPENPOSE15,pb.TRANSFERRED_OPENPOSE15_UNVALIDATED,
                                           pb.CALIBRATED_NATIVE15,pb.TRANSFERRED_DWPOSE15_UNVALIDATED) or not result.HasField('confidence'):
        reason=pb.UNCALIBRATED_DOMAIN
    elif result.confidence<threshold:reason=pb.LOW_CONFIDENCE
    else:return None
    fallback=pb.Fallback(reason=reason,retryable=True,
                          message='CV result requires review; do not automatically generate speech.',
                          diagnostic_result=result)
    if result.HasField('confidence'):fallback.observed_confidence=result.confidence
    if reason==pb.LOW_CONFIDENCE:fallback.threshold=threshold
    return fallback
