"""Transport/lifecycle failures, independent of model accuracy or detector quality."""
from concurrent.futures import Future
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from threading import Event
from types import SimpleNamespace
import time

import cv2
import grpc
import numpy as np
import pytest

from cv_pipeline.cv_service import CvServicer, create_server
from cv_pipeline.proto.cv.v1 import cv_service_pb2 as pb, cv_service_pb2_grpc as rpc
from cv_pipeline.result_adapter import result_message, quality_fallback
from cv_pipeline.stream_extractor import decode_jpeg, utc_nanoseconds, sample_capture_indices
from cv_pipeline.stream_session import StreamManager, StreamLimits

STAMP='2026-10-28T12:00:00.000Z'


def stamp(i):
    dt=datetime(2026,10,28,12,tzinfo=timezone.utc)+timedelta(microseconds=round((i-1)*1e6/15))
    return dt.isoformat(timespec='microseconds').replace('+00:00','Z')


def jpeg(color=0,width=32,height=24):
    ok,data=cv2.imencode('.jpg',np.full((height,width,3),color,np.uint8));assert ok
    return data.tobytes()


def request(seq,command,session='s'):
    return pb.CvRequest(api_version=1,session_id=session,request_sequence=seq,timestamp=STAMP,**command)


def frames(seq,indices,session='s',utterance='u',enabled=None):
    payload=pb.SignFrame(utterance_id=utterance,width=32,height=24,fps=15,
        frames=[pb.Frame(frame_index=i,captured_at=stamp(i),jpeg=jpeg(i)) for i in indices])
    if enabled is not None:payload.non_manual_features_enabled=enabled
    return request(seq,{'sign_frame':payload},session)


def flush(seq,last_frame,last_seq,session='s',utterance='u'):
    return request(seq,{'control':pb.Control(action=pb.FLUSH,utterance_id=utterance,
                                           last_frame_index=last_frame,last_sign_request_sequence=last_seq)},session)


class Extractor:
    instances=[]
    def __init__(self):
        self.colors=[];self.closed=False;self.__class__.instances.append(self)
    def process(self,image):
        self.colors.append(int(image[0,0,0]))
        xy=np.full((74,2),10.,np.float32)
        xy[62]=[10,10];xy[63]=[20,10];xy[71]=[12,8];xy[72]=[14,8]
        xy[0]=[image[0,0,0],1]
        return xy,np.ones(74,np.float32)
    def close(self):self.closed=True


class Worker:
    model_version='tcn-test';checkpoint_sha256='a'*64;profile_sha256='b'*64
    base=SimpleNamespace(profile={'abstention_threshold':.99})
    def __init__(self):self.calls=[];self.entered=Event();self.release=None
    def predict(self,features,*,non_manual,deadline,preview=False):
        self.calls.append((features.copy(),non_manual,preview));self.entered.set()
        if self.release is not None:assert self.release.wait(2)
        return {'glosses':['여기'],'token_confidences':[{'index':0,'gloss':'여기','raw_score':.9,
            'confidence':.8 if preview else None,'ctc_emission_span':[1,2],'ctc_emission_time_sec':[1/30,2/30]}],
            'confidence':.9 if preview else None,'is_question':True if non_manual else None,'question_score':.3 if non_manual else None,
            'question_confidence':None,'raw_score':.9,'calibration_status':'partial_not_calibrated' if preview else 'out_of_domain',
            'question_status':'experimental_domain_transfer' if non_manual else 'disabled','status':'needs_review',
            'input_source':'mediapipe','model_version':self.model_version,'profile_sha256':self.profile_sha256,
            'input_frames':len(features),'model_frames':2*len(features)-1}


@pytest.fixture
def manager():
    Extractor.instances=[]
    m=StreamManager(Worker(),extractor_factory=Extractor)
    assert m.accept(request(1,{'start_session':pb.StartSession()})).result()[0].type==pb.SESSION_READY
    yield m
    m.close()


def result(manager,req):return manager.accept(req).result(timeout=3)[0]


def wait_processed(manager,count,session='s',utterance='u'):
    state=manager.sessions[session].utterances[utterance]
    with state.cv:
        assert state.cv.wait_for(lambda:state.processed>=count or state.failure is not None,2)
        assert state.failure is None,str(state.failure)
    return state


def test_presence_uint64_and_binary_nul_roundtrip():
    req=frames(2**63+5,[1]);req.sign_frame.frames[0].jpeg+=b'\0'
    decoded=pb.CvRequest.FromString(req.SerializeToString())
    assert decoded.request_sequence==2**63+5 and decoded.sign_frame.frames[0].jpeg.endswith(b'\0')
    r=pb.CvResult()
    assert not r.HasField('confidence') and not r.HasField('is_question')
    r.confidence=0.;r.is_question=False
    r=pb.CvResult.FromString(r.SerializeToString())
    assert r.HasField('confidence') and r.confidence==0 and r.HasField('is_question') and not r.is_question


def test_absolute_utc_does_not_lose_frame_precision():
    assert utc_nanoseconds('2026-10-28T12:00:00.000000001Z')-utc_nanoseconds(STAMP)==1
    with pytest.raises(ValueError):utc_nanoseconds('2026-10-28T12:00:00+09:00')
    with pytest.raises(ValueError):utc_nanoseconds('2026-99-28T12:00:00Z')


def test_capture_sampling_preserves_15fps_despite_timestamp_rounding():
    for dtype in [np.float32,np.float64]:
        times=np.round(np.arange(92)/15,6).astype(dtype)
        assert sample_capture_indices(times).tolist()==list(range(92))
    assert sample_capture_indices(np.arange(7)/30).tolist()==[0,2,4,6]
    assert sample_capture_indices(np.arange(5)/10).tolist()==list(range(5))


@pytest.mark.parametrize('data,w,h',[(b'not jpeg',32,24),(jpeg(),31,24),(jpeg(),4096,4096)])
def test_bad_media_rejected_before_tracker(data,w,h):
    with pytest.raises(ValueError):decode_jpeg(data,w,h,max_bytes=1024,max_pixels=1024)


def test_out_of_order_chunks_processed_in_frame_order_and_once(manager):
    req=frames(3,[4,5,6]);assert result(manager,req).type==pb.STATUS
    assert result(manager,req).SerializeToString()==result(manager,req).SerializeToString()
    assert result(manager,frames(2,[1,2,3])).type==pb.STATUS
    wait_processed(manager,6)
    event=result(manager,flush(4,6,3))
    assert event.type==pb.FALLBACK and event.fallback.reason==pb.UNCALIBRATED_DOMAIN
    assert Extractor.instances[0].colors==[1,2,3,4,5,6]
    assert len(manager.worker.calls)==1
    assert Extractor.instances[0].closed
    assert not event.fallback.diagnostic_result.HasField('confidence')
    assert result(manager,flush(5,6,3)).fallback==event.fallback
    assert len(manager.worker.calls)==1
    assert result(manager,frames(6,[7])).error.code==pb.UTTERANCE_CLOSED


def test_flush_gap_is_retryable_without_losing_buffer(manager):
    result(manager,frames(3,[4,5,6]))
    missing=result(manager,flush(4,6,3))
    assert missing.error.code==pb.SEQUENCE_GAP and missing.error.missing_frame_indices==[1,2,3]
    result(manager,frames(2,[1,2,3]))
    assert result(manager,flush(4,6,3)).type==pb.FALLBACK


def test_sequence_and_frame_payload_conflicts(manager):
    original=frames(2,[1,2,3]);result(manager,original)
    changed=frames(2,[1,2,3]);changed.sign_frame.frames[0].jpeg=jpeg(90)
    assert result(manager,changed).error.code==pb.SEQUENCE_CONFLICT
    changed.request_sequence=3
    assert result(manager,changed).error.code==pb.SEQUENCE_CONFLICT
    wait_processed(manager,3)
    assert Extractor.instances[0].colors==[1,2,3]


def test_bad_batch_is_atomic_and_retryable(manager):
    req=frames(2,[1,2,3]);req.sign_frame.frames[2].jpeg=b'bad'
    assert result(manager,req).error.code==pb.INVALID_MEDIA
    assert 'u' not in manager.sessions['s'].utterances
    assert result(manager,frames(2,[1,2,3])).type==pb.STATUS
    wait_processed(manager,3)


def test_nonmanual_disabled_and_two_users_isolated(manager):
    result(manager,request(1,{'start_session':pb.StartSession()},'other'))
    result(manager,frames(2,[1,2,3],enabled=False));result(manager,frames(3,[4,5,6],enabled=False))
    result(manager,frames(2,[1,2,3],session='other'));result(manager,frames(3,[4,5,6],session='other'))
    a=result(manager,flush(4,6,3)).fallback.diagnostic_result
    b=result(manager,flush(4,6,3,session='other')).fallback.diagnostic_result
    assert a.question_status==pb.QUESTION_DISABLED and not a.HasField('is_question')
    assert b.question_status==pb.EXPERIMENTAL_DOMAIN_TRANSFER and b.is_question
    assert len(Extractor.instances)==2 and all(e.closed for e in Extractor.instances)


def test_pause_requires_boundary_resume_requires_new_utterance(manager):
    result(manager,frames(2,[1,2,3]))
    pause=request(3,{'control':pb.Control(action=pb.PAUSE)})
    assert result(manager,pause).error.code==pb.INVALID_STATE
    result(manager,request(4,{'control':pb.Control(action=pb.CANCEL,utterance_id='u')}))
    assert result(manager,pause).status.paused
    assert result(manager,frames(5,[1],utterance='next')).error.code==pb.INVALID_STATE
    result(manager,request(6,{'control':pb.Control(action=pb.RESUME)}))
    assert result(manager,frames(7,[1],utterance='next')).type==pb.STATUS


def test_cancel_during_inference_never_publishes_final(manager):
    manager.worker.release=Event()
    result(manager,frames(2,[1,2,3]));result(manager,frames(3,[4,5,6]))
    f=manager.accept(flush(4,6,3));assert manager.worker.entered.wait(2)
    assert result(manager,request(5,{'control':pb.Control(action=pb.CANCEL,utterance_id='u')})).status.state==pb.CANCELLED
    manager.worker.release.set()
    assert f.result(timeout=2)[0].error.code==pb.PROCESSING_CANCELLED
    assert manager.sessions['s'].utterances['u'].final_event is None


def test_end_flush_produces_final_then_ended(manager):
    result(manager,frames(2,[1,2,3]));result(manager,frames(3,[4,5,6]))
    end=request(4,{'end_session':pb.EndSession(action=pb.FLUSH_PENDING,utterance_id='u',last_frame_index=6,last_sign_request_sequence=3)})
    events=manager.accept(end).result(timeout=3)
    assert [e.type for e in events]==[pb.FALLBACK,pb.SESSION_ENDED]
    assert [e.type for e in manager.accept(end).result()]==[pb.FALLBACK,pb.SESSION_ENDED]
    assert len(manager.worker.calls)==1


def test_ttl_expires_without_frames_and_original_start_cannot_revive():
    now=[0.]
    m=StreamManager(Worker(),limits=StreamLimits(idle_timeout_sec=1),extractor_factory=Extractor,clock=lambda:now[0])
    try:
        start=request(1,{'start_session':pb.StartSession()});result(m,start)
        now[0]=2;m.reap_idle()
        assert result(m,start).error.code==pb.SESSION_EXPIRED
    finally:m.close()


def test_limits_and_timing_rejection(manager):
    assert result(manager,frames(2,[450])).error.code==pb.RESOURCE_EXHAUSTED
    bad=frames(2,[1,2,3]);bad.sign_frame.fps=30
    assert result(manager,bad).error.code==pb.INVALID_MESSAGE
    req=frames(2,[1,2,3]);req.sign_frame.frames[1].captured_at=stamp(1)
    assert result(manager,req).error.code==pb.INVALID_MEDIA
    result(manager,frames(2,[1,2,3]))
    assert result(manager,flush(3,3,2)).fallback.reason==pb.INVALID_TIMING


def test_extraction_timeout_releases_without_late_final():
    entered=Event();release=Event()
    class Slow(Extractor):
        def process(self,image):entered.set();release.wait(2);return super().process(image)
    m=StreamManager(Worker(),limits=StreamLimits(final_timeout_sec=.05),extractor_factory=Slow)
    try:
        result(m,request(1,{'start_session':pb.StartSession()}));result(m,frames(2,[1,2,3]))
        assert entered.wait(1)
        event=result(m,flush(3,3,2));assert event.error.code==pb.PROCESSING_TIMEOUT
        release.set()
        state=m.sessions['s'].utterances['u']
        with state.cv:assert state.cv.wait_for(lambda:not state.draining,2)
        assert state.extractor is None and not state.xy and state.final_event is None
    finally:release.set();m.close()


def test_preview_does_not_finish_or_apply_sentence_calibration():
    m=StreamManager(Worker(),limits=StreamLimits(preview_enabled=True,min_preview_frames=5),extractor_factory=Extractor)
    try:
        result(m,request(1,{'start_session':pb.StartSession()}))
        result(m,frames(2,[1,2,3]));result(m,frames(3,[4,5,6]));wait_processed(m,6)
        preview=result(m,request(4,{'preview':pb.Preview(utterance_id='u')}))
        assert preview.type==pb.PARTIAL_RESULT and not preview.result.is_final
        assert preview.result.calibration_status==pb.PARTIAL_NOT_CALIBRATED
        assert preview.result.confidence==pytest.approx(.9)
        assert m.sessions['s'].utterances['u'].state==pb.RECEIVING
        assert result(m,flush(5,6,3)).type==pb.FALLBACK
    finally:m.close()


def test_preview_racing_flush_is_superseded():
    worker=Worker();worker.release=Event()
    m=StreamManager(worker,limits=StreamLimits(preview_enabled=True,min_preview_frames=5),extractor_factory=Extractor)
    try:
        result(m,request(1,{'start_session':pb.StartSession()}))
        result(m,frames(2,[1,2,3]));result(m,frames(3,[4,5,6]));wait_processed(m,6)
        preview=m.accept(request(4,{'preview':pb.Preview(utterance_id='u')}));assert worker.entered.wait(2)
        final=m.accept(flush(5,6,3));worker.release.set()
        assert preview.result(timeout=2)[0].type==pb.STATUS
        assert final.result(timeout=2)[0].type==pb.FALLBACK
    finally:worker.release.set();m.close()


def test_live_grpc_binary_stream_and_health():
    worker=Worker();servicer=CvServicer(worker,extractor_factory=Extractor)
    server,port=create_server(servicer,'127.0.0.1:0');server.start()
    try:
        with grpc.insecure_channel(f'127.0.0.1:{port}') as channel:
            stub=rpc.CvServiceStub(channel)
            assert stub.Health(pb.HealthRequest(),timeout=2).ready
            requests=[request(1,{'start_session':pb.StartSession()}),frames(2,[1,2,3]),frames(3,[4,5,6]),
                request(4,{'end_session':pb.EndSession(action=pb.FLUSH_PENDING,utterance_id='u',last_frame_index=6,last_sign_request_sequence=3)})]
            events=list(stub.Stream(iter(requests),timeout=4))
            assert [e.type for e in events]==[pb.SESSION_READY,pb.STATUS,pb.STATUS,pb.FALLBACK,pb.SESSION_ENDED]
            assert events[-2].fallback.reason==pb.UNCALIBRATED_DOMAIN
            assert not events[-2].fallback.diagnostic_result.HasField('confidence')
    finally:server.stop(0).wait();servicer.close()


def test_tcn_shared_worker_preserves_existing_model_outputs_and_source():
    from copy import copy
    from pathlib import Path
    from cv_pipeline.inference_worker import InferenceWorker
    root=Path(__file__).resolve().parents[2]
    checkpoint=root/'ai/artifacts/sentence-tcn-gpu-benchmark-v1/runs/tcn/seed-42/best.pt'
    feature=Path('/home/modeep/aaa/sms-demo/samples/sentence.npz')
    if not checkpoint.is_file() or not feature.is_file():pytest.skip('Local trained assets are distributed separately')
    import torch
    torch.set_num_threads(4)
    worker=InferenceWorker(checkpoint,root/'ai/config/inference_profiles/tcn-seed-42.json')
    with np.load(feature,allow_pickle=False) as z:x=z['features']
    expected=worker.base.predict_features(x)
    actual=worker.predict(x,non_manual=True,deadline=time.monotonic()+3)
    for key in ['glosses','confidence','token_confidences','is_question','question_confidence','question_score']:
        assert expected[key]==actual[key],key
    assert actual['input_source']=='mediapipe' and 0<=actual['confidence']<=1
    assert actual['calibration_status']=='transferred_openpose15_unvalidated'
    disabled=worker.predict(x,non_manual=False,deadline=time.monotonic()+3)
    assert disabled['glosses']==actual['glosses'] and disabled['question_status']=='disabled'
    assert disabled['is_question'] is None and disabled['question_score'] is None
    assert worker.base.profile['question']['model'] is not None  # no mutation of shared profile
    assert worker.base.input_source=='mediapipe'


def test_strict_quality_policy_does_not_promote_raw_scores_to_probability():
    result=pb.CvResult(glosses=['여기'],raw_score=1,quality_status=pb.NEEDS_REVIEW,
                      calibration_status=pb.OUT_OF_DOMAIN)
    fallback=quality_fallback(result,.99)
    assert fallback.reason==pb.UNCALIBRATED_DOMAIN and not fallback.HasField('observed_confidence')
    result.calibration_status=pb.CALIBRATED_OPENPOSE15;result.confidence=.98
    assert quality_fallback(result,.99).reason==pb.LOW_CONFIDENCE
    result.confidence=.99
    assert quality_fallback(result,.99) is None
    result.calibration_status=pb.TRANSFERRED_OPENPOSE15_UNVALIDATED
    assert quality_fallback(result,.99) is None  # user policy: validation status is informational
    result.confidence=.98
    assert quality_fallback(result,.99).reason==pb.LOW_CONFIDENCE


def test_live_stream_ownership_and_cancel_while_flush_pending():
    from queue import Queue
    worker=Worker();worker.release=Event()
    servicer=CvServicer(worker,extractor_factory=Extractor)
    server,port=create_server(servicer,'127.0.0.1:0');server.start()
    channel=grpc.insecure_channel(f'127.0.0.1:{port}');stub=rpc.CvServiceStub(channel)
    queue=Queue();call=stub.Stream(iter(queue.get,None),timeout=5)
    try:
        queue.put(request(1,{'start_session':pb.StartSession()}));assert next(call).type==pb.SESSION_READY
        conflict=list(stub.Stream(iter([request(1,{'start_session':pb.StartSession()})]),timeout=2))
        assert conflict[0].error.code==pb.SESSION_CONFLICT
        queue.put(frames(2,[1,2,3]));assert next(call).type==pb.STATUS
        queue.put(frames(3,[4,5,6]));assert next(call).type==pb.STATUS
        queue.put(flush(4,6,3));assert worker.entered.wait(2)
        queue.put(request(5,{'control':pb.Control(action=pb.CANCEL,utterance_id='u')}))
        cancel=next(call);assert cancel.type==pb.STATUS and cancel.status.state==pb.CANCELLED
        worker.release.set()
        failed=next(call);assert failed.type==pb.ERROR and failed.error.code==pb.PROCESSING_CANCELLED
        queue.put(None);assert list(call)==[]
    finally:worker.release.set();call.cancel();channel.close();server.stop(0).wait();servicer.close()


def test_identical_frames_with_new_request_sequence_do_not_break_flush(manager):
    result(manager,frames(2,[1,2,3]));result(manager,frames(3,[4,5,6]))
    assert result(manager,frames(4,[4,5,6])).status.duplicate
    event=result(manager,flush(5,6,4))
    assert event.type==pb.FALLBACK
    assert len(manager.worker.calls)==1 and Extractor.instances[0].colors==[1,2,3,4,5,6]


def test_cancel_wins_over_late_inference_deadline(manager):
    from cv_pipeline.inference_worker import InferenceDeadline
    gate=Event();entered=Event()
    def predict(*args,**kwargs):entered.set();assert gate.wait(2);raise InferenceDeadline('late')
    manager.worker.predict=predict
    result(manager,frames(2,[1,2,3]));result(manager,frames(3,[4,5,6]))
    final=manager.accept(flush(4,6,3));assert entered.wait(2)
    result(manager,request(5,{'control':pb.Control(action=pb.CANCEL,utterance_id='u')}))
    gate.set()
    assert final.result(timeout=2)[0].error.code==pb.PROCESSING_CANCELLED
    assert manager.sessions['s'].utterances['u'].state==pb.CANCELLED


def test_partial_jpeg_is_rejected_even_when_decoder_would_tolerate_it():
    with pytest.raises(ValueError):decode_jpeg(jpeg()[:-2],32,24,max_bytes=4096,max_pixels=1024)


def test_tracker_close_failure_does_not_lose_committed_result():
    class BrokenClose(Extractor):
        def close(self):raise RuntimeError('simulated cleanup failure')
    m=StreamManager(Worker(),extractor_factory=BrokenClose)
    try:
        result(m,request(1,{'start_session':pb.StartSession()}))
        result(m,frames(2,[1,2,3]));result(m,frames(3,[4,5,6]))
        event=result(m,flush(4,6,3));assert event.type==pb.FALLBACK
        assert m.sessions['s'].utterances['u'].extractor is None
    finally:m.close()
