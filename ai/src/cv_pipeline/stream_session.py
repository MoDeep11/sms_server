"""Internal CV session lifecycle. No STOMP, database ACK, text generation or TTS."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from hashlib import sha256
from threading import Condition, RLock
import time

import numpy as np

from .build_sentence_features import sentence_features
from .inference_worker import InferenceBusy, InferenceDeadline
from .proto.cv.v1 import cv_service_pb2 as pb
from .result_adapter import result_message, quality_fallback
from .stream_extractor import StreamExtractor, decode_jpeg, utc_nanoseconds, sample_capture_indices
from .observation_quality import observation_quality


@dataclass(frozen=True)
class StreamLimits:
    max_sessions: int = 4
    max_utterances: int = 32  # retained receipts, including terminal utterances
    max_requests: int = 4096
    max_frames: int = 450
    max_frames_per_chunk: int = 3
    max_width: int = 1920
    max_height: int = 1080
    max_pixels: int = 1920 * 1080
    max_jpeg_bytes: int = 1024 * 1024
    max_message_bytes: int = 4 * 1024 * 1024
    max_utterance_bytes: int = 64 * 1024 * 1024
    max_pending_frames: int = 30
    max_pending_image_bytes: int = 32 * 1024 * 1024
    max_duration_sec: int = 30
    idle_timeout_sec: int = 60
    final_timeout_sec: float = 5.0  # a cancellation limit, not an end-to-end latency claim
    preview_interval_sec: float = .5
    min_preview_frames: int = 15
    min_final_frames: int = 5
    min_observed_fps: float = 12.
    max_observed_fps: float = 18.
    max_frame_gap_sec: float = .2
    preview_enabled: bool = False

    def __post_init__(self):
        for key,value in vars(self).items():
            if key!='preview_enabled' and (not np.isfinite(value) or value<=0):
                raise ValueError(f'Invalid limit: {key}')
        if self.min_observed_fps>self.max_observed_fps:raise ValueError('Invalid FPS bounds')


class CvFault(Exception):
    def __init__(self, code: int, message: str, *, retryable=False, missing=()):
        super().__init__(message)
        self.code,self.retryable,self.missing=code,retryable,list(missing)[:20]


def completed(events):
    future=Future();future.set_result(events);return future


@dataclass
class Packet:
    image: np.ndarray
    timestamp_ns: int
    request_sequence: int


@dataclass
class Utterance:
    name: str
    width: int
    height: int
    non_manual: bool
    domain: str
    cv: Condition = field(default_factory=lambda:Condition(RLock()))
    state: int = pb.RECEIVING
    pending: dict[int, Packet] = field(default_factory=dict)
    seen: dict[int, tuple[str,int,int]] = field(default_factory=dict)  # digest, UTC ns, request seq
    xy: list = field(default_factory=list)
    masks: list = field(default_factory=list)
    scores: list = field(default_factory=list)
    times: list = field(default_factory=list)  # exact integer UTC nanoseconds
    processed: int = 0
    processed_request: int = 0
    latest_sign_request: int = 0
    total_bytes: int = 0
    pending_bytes: int = 0
    extraction_ms: float = 0.
    started_ns: int | None = None
    last_ns: int | None = None
    extractor: object | None = None
    draining: bool = False
    failure: CvFault | None = None
    final_future: Future | None = None
    final_event: pb.CvEvent | None = None
    revision: int = 0
    preview_at: float = -float('inf')
    preview_inflight: bool = False


@dataclass
class Session:
    name: str
    touched: float
    utterances: dict[str, Utterance] = field(default_factory=dict)
    receipts: dict[int, tuple[str,Future]] = field(default_factory=dict)
    paused: bool = False
    closing: bool = False
    closed: bool = False
    expired: bool = False


class StreamManager:
    """One manager per internal RPC stream. Futures allow FLUSH and CANCEL to race safely."""
    def __init__(self, worker, *, limits=None, extractor_factory=StreamExtractor,
                 extraction_pool=None, result_pool=None, clock=time.monotonic):
        self.worker,self.limits,self.factory=worker,limits or StreamLimits(),extractor_factory
        self.clock=clock;self.lock=RLock();self.sessions={};self.closed=False
        self._own_extraction=extraction_pool is None;self._own_results=result_pool is None
        self.extraction=extraction_pool or ThreadPoolExecutor(4,thread_name_prefix='cv-extract')
        self.results=result_pool or ThreadPoolExecutor(4,thread_name_prefix='cv-final')

    def _event(self, request, kind, **payload):
        return pb.CvEvent(api_version=1,session_id=request.session_id,
                          request_sequence=request.request_sequence,type=kind,**payload)

    def _error(self, request, error):
        return self._event(request,pb.ERROR,error=pb.CvError(code=error.code,message=str(error),
                           retryable=error.retryable,missing_frame_indices=error.missing))

    def accept(self, request: pb.CvRequest) -> Future:
        """Admit in wire order; extraction/final work is asynchronous and bounded."""
        with self.lock:
            try:
                if self.closed:raise CvFault(pb.INVALID_STATE,'Stream has closed')
                self.reap_idle()
                if request.ByteSize()>self.limits.max_message_bytes:raise CvFault(pb.RESOURCE_EXHAUSTED,'Message byte limit exceeded')
                command=request.WhichOneof('command')
                if request.api_version!=1 or not command or not request.request_sequence:
                    raise CvFault(pb.INVALID_MESSAGE,'Internal api_version=1, positive sequence and typed command required')
                self._identifier(request.session_id,'session_id')
                try:utc_nanoseconds(request.timestamp)
                except ValueError as exc:raise CvFault(pb.INVALID_MESSAGE,str(exc)) from exc
                fingerprint=sha256(request.SerializeToString(deterministic=True)).hexdigest()
                session=self.sessions.get(request.session_id)
                if session and session.expired:raise CvFault(pb.SESSION_EXPIRED,'Session idle TTL expired; replay in a new stream')
                if session and request.request_sequence in session.receipts:
                    previous,future=session.receipts[request.request_sequence]
                    if previous!=fingerprint:raise CvFault(pb.SEQUENCE_CONFLICT,'Sequence already has a different request')
                    session.touched=self.clock()
                    replay=Future()
                    def repeated(done):
                        try:
                            events=[]
                            for event in done.result():
                                duplicate=pb.CvEvent();duplicate.CopyFrom(event)
                                if duplicate.type==pb.STATUS:duplicate.status.duplicate=True
                                if duplicate.type==pb.PARTIAL_RESULT:
                                    state=session.utterances.get(duplicate.utterance_id)
                                    if state is None or state.state!=pb.RECEIVING:
                                        duplicate=self._event(request,pb.STATUS,utterance_id=event.utterance_id,
                                            status=pb.Status(detail='Cached preview superseded',duplicate=True))
                                events.append(duplicate)
                            replay.set_result(events)
                        except Exception as exc:replay.set_exception(exc)
                    future.add_done_callback(repeated)
                    return replay
                if command=='start_session':
                    if session:raise CvFault(pb.SESSION_CONFLICT,'Session already exists; use its original START sequence to retry')
                    if len(self.sessions)>=self.limits.max_sessions:raise CvFault(pb.RESOURCE_EXHAUSTED,'Session/receipt limit reached; open a new stream')
                    session=Session(request.session_id,self.clock());self.sessions[session.name]=session
                    event=self._event(request,pb.SESSION_READY,ready=self.capabilities())
                    result=completed([event])
                else:
                    if session is None:raise CvFault(pb.SESSION_NOT_FOUND,'START_SESSION required on this stream')
                    if session.expired:raise CvFault(pb.SESSION_EXPIRED,'Session idle TTL expired; replay in a new stream')
                    if session.closed:raise CvFault(pb.INVALID_STATE,'Session has ended')
                    if session.closing and not (command=='control' and request.control.action==pb.CANCEL):
                        raise CvFault(pb.INVALID_STATE,'Session is ending')
                    if len(session.receipts)>=self.limits.max_requests:raise CvFault(pb.RESOURCE_EXHAUSTED,'Request receipt limit reached')
                    session.touched=self.clock()
                    result=self._dispatch(session,request,command)
                session.receipts[request.request_sequence]=(fingerprint,result)
                return result
            except CvFault as exc:return completed([self._error(request,exc)])
            except Exception:
                import logging
                logging.getLogger(__name__).exception('CV admission failed')
                return completed([self._error(request,CvFault(pb.INTERNAL_ERROR,'CV admission failed'))])

    @staticmethod
    def _identifier(value,name):
        if not value or len(value)>128 or any(ord(c)<33 or ord(c)>126 for c in value):
            raise CvFault(pb.INVALID_MESSAGE,f'{name} must be 1..128 printable non-space ASCII characters')

    def capabilities(self):
        l=self.limits
        return pb.Capabilities(video_fps=15,max_frames_per_chunk=l.max_frames_per_chunk,
            personal_expression_calibration=False,preview_enabled=l.preview_enabled,
            camera_confidence_calibrated=False,automatic_camera_finalization=True,
            max_frames_per_utterance=l.max_frames,max_message_bytes=l.max_message_bytes,
            idle_timeout_sec=l.idle_timeout_sec,max_width=l.max_width,max_height=l.max_height,
            max_pixels=l.max_pixels,max_jpeg_bytes=l.max_jpeg_bytes,max_utterance_bytes=l.max_utterance_bytes,
            max_pending_frames=l.max_pending_frames,max_pending_image_bytes=l.max_pending_image_bytes,
            max_utterance_duration_sec=l.max_duration_sec,final_timeout_ms=round(l.final_timeout_sec*1000))

    def _utterance(self,session,name):
        self._identifier(name,'utterance_id')
        if name not in session.utterances:raise CvFault(pb.INVALID_STATE,'No frames for this utterance')
        return session.utterances[name]

    def _dispatch(self,session,request,command):
        if command=='sign_frame':return completed([self._push(session,request)])
        if command=='control':
            c=request.control
            if c.action==pb.FLUSH:return self._flush(session,request,c.utterance_id,c.last_frame_index,c.last_sign_request_sequence)
            if c.action==pb.CANCEL:
                state=self._utterance(session,c.utterance_id)
                with state.cv:
                    if state.state==pb.FINALIZED:raise CvFault(pb.UTTERANCE_CLOSED,'Already finalized')
                    self._cancel(state)
                return completed([self._status(request,session,state)])
            if c.action in (pb.PAUSE,pb.RESUME):
                if any(u.state in (pb.RECEIVING,pb.FINALIZING) for u in session.utterances.values()):
                    raise CvFault(pb.INVALID_STATE,'FLUSH/CANCEL active utterance before PAUSE/RESUME')
                session.paused=c.action==pb.PAUSE
                return completed([self._status(request,session)])
            raise CvFault(pb.INVALID_MESSAGE,'Unsupported control action')
        if command=='get_status':
            name=request.get_status.utterance_id
            state=self._utterance(session,name) if name else None
            return completed([self._status(request,session,state)])
        if command=='preview':return self._preview(session,request)
        if command=='end_session':
            end=request.end_session
            if end.action not in (pb.FLUSH_PENDING,pb.CANCEL_PENDING):raise CvFault(pb.INVALID_MESSAGE,'Explicit end action required')
            active=[u for u in session.utterances.values() if u.state in (pb.RECEIVING,pb.FINALIZING)]
            if end.action==pb.FLUSH_PENDING and active:
                if len(active)!=1 or active[0].name!=end.utterance_id:raise CvFault(pb.INVALID_STATE,'END must identify the active utterance')
                final=self._flush(session,request,end.utterance_id,end.last_frame_index,end.last_sign_request_sequence)
                session.closing=True
                output=Future()
                def ended(f):
                    try:
                        events=list(f.result())
                        with self.lock:session.closed=True
                        events.append(self._event(request,pb.SESSION_ENDED,ended=pb.SessionEnded()))
                        output.set_result(events)
                    except Exception as exc:output.set_exception(exc)
                final.add_done_callback(ended)
                return output
            for state in active:
                with state.cv:self._cancel(state)
            session.closed=True
            return completed([self._event(request,pb.SESSION_ENDED,ended=pb.SessionEnded(cancelled_pending=bool(active)))])
        raise CvFault(pb.INVALID_MESSAGE,'Unsupported CV command')

    def _push(self,session,request):
        payload=request.sign_frame;l=self.limits
        self._identifier(payload.utterance_id,'utterance_id')
        if session.paused:raise CvFault(pb.INVALID_STATE,'Session paused')
        if not 1<=len(payload.frames)<=l.max_frames_per_chunk or payload.fps!=15:
            raise CvFault(pb.INVALID_MESSAGE,'Expected 1..3 frames at declared15fps')
        if not 1<=payload.width<=l.max_width or not 1<=payload.height<=l.max_height or payload.width*payload.height>l.max_pixels:
            raise CvFault(pb.INVALID_MEDIA,'Image size limit exceeded')
        if len(payload.domain_context)>256:raise CvFault(pb.INVALID_MESSAGE,'domain_context too long')
        non_manual=payload.non_manual_features_enabled if payload.HasField('non_manual_features_enabled') else True
        state=session.utterances.get(payload.utterance_id)
        fresh=state is None
        if fresh:
            if len(session.utterances)>=l.max_utterances:raise CvFault(pb.RESOURCE_EXHAUSTED,'Utterance/receipt limit reached; start a new session')
            if any(u.state in (pb.RECEIVING,pb.FINALIZING) for u in session.utterances.values()):
                raise CvFault(pb.INVALID_STATE,'Only one active utterance per session')
            state=Utterance(payload.utterance_id,payload.width,payload.height,non_manual,payload.domain_context)
        with state.cv:
            if state.failure:raise state.failure
            if state.state!=pb.RECEIVING:raise CvFault(pb.UTTERANCE_CLOSED,'Utterance no longer accepts frames')
            if (state.width,state.height,state.non_manual,state.domain)!=(payload.width,payload.height,non_manual,payload.domain_context):
                raise CvFault(pb.INVALID_MESSAGE,'Utterance media/options must remain constant')
            additions=[];last=0
            for frame in payload.frames:
                i=frame.frame_index
                if not last<i<=l.max_frames:raise CvFault(pb.INVALID_MESSAGE,'Frame indices must increase within a chunk and obey limit')
                last=i
                try:timestamp=utc_nanoseconds(frame.captured_at)
                except ValueError as exc:raise CvFault(pb.INVALID_MESSAGE,str(exc)) from exc
                digest=sha256(frame.jpeg).hexdigest()
                if i in state.seen:
                    previous=state.seen[i]
                    if previous[:2]!=(digest,timestamp):raise CvFault(pb.SEQUENCE_CONFLICT,'Frame index already contains different data')
                    continue
                if i>state.processed+l.max_pending_frames:raise CvFault(pb.RESOURCE_EXHAUSTED,'Reorder window exceeded')
                try:image=decode_jpeg(frame.jpeg,payload.width,payload.height,max_bytes=l.max_jpeg_bytes,max_pixels=l.max_pixels)
                except ValueError as exc:raise CvFault(pb.INVALID_MEDIA,str(exc),retryable=True) from exc
                additions.append((i,digest,timestamp,image,len(frame.jpeg)))
            if len(state.pending)+len(additions)>l.max_pending_frames or state.pending_bytes+sum(a[3].nbytes for a in additions)>l.max_pending_image_bytes:
                raise CvFault(pb.RESOURCE_EXHAUSTED,'Pending image limit exceeded; retry after processing',retryable=True)
            if state.total_bytes+sum(a[4] for a in additions)>l.max_utterance_bytes:raise CvFault(pb.RESOURCE_EXHAUSTED,'Utterance byte limit exceeded')
            # Validate neighbors before mutating/tracking, including out-of-order arrivals.
            stamps={i:record[1] for i,record in state.seen.items()};stamps.update({a[0]:a[2] for a in additions})
            ordered=sorted(stamps)
            if ordered and (stamps[ordered[-1]]-stamps[ordered[0]])/1e9>l.max_duration_sec:
                raise CvFault(pb.INVALID_MEDIA,'Utterance duration limit exceeded')
            for left,right in zip(ordered,ordered[1:]):
                if stamps[right]<=stamps[left]:raise CvFault(pb.INVALID_MEDIA,'Capture timestamps must increase with frame indices')
            for i,digest,stamp,image,size in additions:
                state.pending[i]=Packet(image,stamp,request.request_sequence)
                state.seen[i]=(digest,stamp,request.request_sequence)
                state.total_bytes+=size;state.pending_bytes+=image.nbytes
            state.latest_sign_request=max(state.latest_sign_request,request.request_sequence)
            if fresh:session.utterances[state.name]=state
            if not state.draining and state.processed+1 in state.pending:
                state.draining=True;self.extraction.submit(self._drain,state)
            return self._status(request,session,state,duplicate=not additions)

    def _drain(self,state):
        try:
            while True:
                with state.cv:
                    if state.state not in (pb.RECEIVING,pb.FINALIZING) or state.processed+1 not in state.pending:return
                    packet=state.pending.pop(state.processed+1);state.pending_bytes-=packet.image.nbytes
                    if state.last_ns is not None:
                        gap=(packet.timestamp_ns-state.last_ns)/1e9
                        if not 0<gap<=self.limits.max_frame_gap_sec:
                            raise CvFault(pb.INVALID_MEDIA,'Capture gap exceeds supported timing policy')
                        if packet.request_sequence<state.processed_request:
                            raise CvFault(pb.INVALID_MESSAGE,'Frame order conflicts with request sequence order')
                    extraction_started=time.monotonic()
                    if state.extractor is None:state.extractor=self.factory()
                observation=state.extractor.process(packet.image)
                if len(observation)==3:
                    xy,mask,scores=observation
                else:
                    xy,mask=observation
                    scores=None
                if np.asarray(xy).shape!=(74,2) or np.asarray(mask).shape!=(74,) or not np.isfinite(xy).all() or not np.isin(mask,(0,1)).all():
                    raise CvFault(pb.INTERNAL_ERROR,'Extractor returned invalid landmarks')
                if scores is not None and (np.asarray(scores).shape!=(74,) or not np.isfinite(scores).all()):
                    raise CvFault(pb.INTERNAL_ERROR,'Extractor returned invalid detector scores')
                with state.cv:
                    if state.state not in (pb.RECEIVING,pb.FINALIZING):return
                    if state.started_ns is None:state.started_ns=packet.timestamp_ns
                    state.last_ns=packet.timestamp_ns
                    state.xy.append(np.asarray(xy,np.float32).copy());state.masks.append(np.asarray(mask,np.float32).copy())
                    state.scores.append(None if scores is None else np.asarray(scores,np.float32).copy())
                    state.times.append(packet.timestamp_ns);state.processed+=1
                    state.extraction_ms+=(time.monotonic()-extraction_started)*1000
                    state.processed_request=packet.request_sequence;state.cv.notify_all()
        except Exception as exc:
            with state.cv:
                if state.state in (pb.RECEIVING,pb.FINALIZING):
                    state.failure=exc if isinstance(exc,CvFault) else CvFault(pb.INTERNAL_ERROR,'Landmark extraction failed')
                    state.state=pb.FAILED
        finally:
            with state.cv:
                state.draining=False
                self._cleanup(state)
                # An admission can race the last empty-queue observation.
                if state.state in (pb.RECEIVING,pb.FINALIZING) and state.processed+1 in state.pending:
                    state.draining=True;self.extraction.submit(self._drain,state)
                state.cv.notify_all()

    @staticmethod
    def _cleanup(state):
        if not state.draining and state.state in (pb.FINALIZED,pb.CANCELLED,pb.FAILED):
            if state.extractor is not None:
                try:state.extractor.close()
                except Exception:
                    import logging
                    logging.getLogger(__name__).exception('CV tracker cleanup failed')
                finally:state.extractor=None
            state.pending.clear();state.pending_bytes=0
            state.xy.clear();state.masks.clear();state.scores.clear();state.times.clear()

    def _cancel(self,state):
        if state.state not in (pb.FINALIZED,pb.FAILED):state.state=pb.CANCELLED
        self._cleanup(state);state.cv.notify_all()

    @staticmethod
    def _fps(state):
        if state.processed>1 and state.last_ns is not None and state.started_ns is not None:
            return (state.processed-1)*1e9/(state.last_ns-state.started_ns)
        return 0.

    def _status(self,request,session,state=None,duplicate=False):
        if state is None:return self._event(request,pb.STATUS,status=pb.Status(paused=session.paused,duplicate=duplicate))
        with state.cv:
            if state.failure:raise state.failure
            highest=max(state.seen,default=0)
            missing=[i for i in range(1,highest+1) if i not in state.seen][:20]
            return self._event(request,pb.STATUS,utterance_id=state.name,status=pb.Status(state=state.state,
                accepted_frame_index=highest,processed_frame_index=state.processed,processed_request_sequence=state.processed_request,
                pending_frames=len(state.pending)+int(state.draining),missing_frame_indices=missing,
                observed_fps=self._fps(state),paused=session.paused,duplicate=duplicate,
                extraction_latency_ms_total=state.extraction_ms))

    def _flush(self,session,request,name,last_frame,last_sequence):
        state=self._utterance(session,name)
        with state.cv:
            if state.failure:raise state.failure
            if state.state==pb.CANCELLED:raise CvFault(pb.PROCESSING_CANCELLED,'Utterance cancelled')
            if not last_frame or last_frame>self.limits.max_frames or not last_sequence:
                raise CvFault(pb.INVALID_MESSAGE,'FLUSH requires positive frame/request barriers')
            missing=[i for i in range(1,last_frame+1) if i not in state.seen][:20]
            if missing:raise CvFault(pb.SEQUENCE_GAP,'Frames missing at FLUSH',retryable=True,missing=missing)
            if max(state.seen)!=last_frame or state.latest_sign_request!=last_sequence or request.request_sequence<=last_sequence:
                raise CvFault(pb.INVALID_MESSAGE,'FLUSH barrier does not match accepted sign input')
            if state.final_event is not None:return completed([self._correlate(state.final_event,request)])
            if state.final_future is None:
                state.state=pb.FINALIZING
                deadline=time.monotonic()+self.limits.final_timeout_sec
                state.final_future=self.results.submit(self._finalize,state,request,deadline)
            output=Future()
            def forward(f):
                try:output.set_result([self._correlate(f.result(),request)])
                except CvFault as exc:output.set_result([self._error(request,exc)])
                except Exception:output.set_result([self._error(request,CvFault(pb.INTERNAL_ERROR,'CV finalization failed'))])
            state.final_future.add_done_callback(forward)
            return output

    @staticmethod
    def _correlate(event,request):
        result=pb.CvEvent();result.CopyFrom(event)
        result.request_sequence=request.request_sequence
        return result

    def _snapshot(self,state,*,with_quality=False):
        times=np.asarray([(v-state.started_ns)/1e9 for v in state.times],np.float64)
        indices=sample_capture_indices(times,15.)
        xy=np.stack(state.xy)[indices];mask=np.stack(state.masks)[indices]
        if not mask.any():features=np.zeros((len(xy),465),np.float32)
        else:features,_=sentence_features(xy,mask)
        if not with_quality:return features
        if not state.scores or all(s is None for s in state.scores):return features,None
        if any(s is None for s in state.scores):raise ValueError('Mixed scored/unscored extractor observations')
        quality=observation_quality(np.stack(state.scores)[indices],mask)
        return features,quality

    def _finalize(self,state,request,deadline):
        started=time.monotonic()
        try:
            with state.cv:
                while state.processed<len(state.seen) and state.state==pb.FINALIZING:
                    remaining=deadline-time.monotonic()
                    if remaining<=0:raise CvFault(pb.PROCESSING_TIMEOUT,'Extraction barrier deadline exceeded',retryable=True)
                    state.cv.wait(remaining)
                if state.failure:raise state.failure
                if state.state!=pb.FINALIZING:raise CvFault(pb.PROCESSING_CANCELLED,'Utterance cancelled')
                observed=self._fps(state)
                if state.processed<self.limits.min_final_frames or not self.limits.min_observed_fps<=observed<=self.limits.max_observed_fps:
                    event=self._event(request,pb.FALLBACK,utterance_id=state.name,fallback=pb.Fallback(
                        reason=pb.INVALID_TIMING,retryable=True,message='Insufficient frames or unsupported observed frame rate.'))
                    state.state=pb.FINALIZED;state.final_event=event;return event
                features,quality=self._snapshot(state,with_quality=True);processed=state.processed_request
            kwargs={'quality':quality} if quality is not None else {}
            value=self.worker.predict(features,non_manual=state.non_manual,deadline=deadline,**kwargs)
            result=result_message(value,utterance_id=state.name,processed=processed,revision=state.revision+1,
                                  is_final=True,observed_fps=observed,domain_context=state.domain)
            result.cv_finalize_latency_ms=(time.monotonic()-started)*1000
            result.extraction_latency_ms_total=state.extraction_ms
            fallback=quality_fallback(result,self.worker.base.profile['abstention_threshold'])
            event=self._event(request,pb.FALLBACK if fallback else pb.CV_RESULT,utterance_id=state.name,
                              **({'fallback':fallback} if fallback else {'result':result}))
            with state.cv:
                if state.state!=pb.FINALIZING:raise CvFault(pb.PROCESSING_CANCELLED,'Utterance cancelled')
                state.revision+=1;state.state=pb.FINALIZED;state.final_event=event
            return event
        except (InferenceBusy,InferenceDeadline) as exc:
            fault=CvFault(pb.RESOURCE_EXHAUSTED if isinstance(exc,InferenceBusy) else pb.PROCESSING_TIMEOUT,str(exc),retryable=True)
            with state.cv:
                if state.state==pb.CANCELLED:fault=CvFault(pb.PROCESSING_CANCELLED,'Utterance cancelled')
                else:state.failure=fault;state.state=pb.FAILED
            raise fault from exc
        except Exception as exc:
            fault=exc if isinstance(exc,CvFault) else CvFault(pb.INTERNAL_ERROR,'CV finalization failed')
            with state.cv:
                if state.state!=pb.CANCELLED:state.failure=fault;state.state=pb.FAILED
            raise fault from exc
        finally:
            with state.cv:self._cleanup(state);state.cv.notify_all()

    def _preview(self,session,request):
        if not self.limits.preview_enabled:raise CvFault(pb.INVALID_STATE,'Preview is disabled')
        state=self._utterance(session,request.preview.utterance_id)
        with state.cv:
            if state.failure:raise state.failure
            if state.state!=pb.RECEIVING:raise CvFault(pb.UTTERANCE_CLOSED,'Preview requires an open utterance')
            if state.preview_inflight or self.clock()-state.preview_at<self.limits.preview_interval_sec or state.pending or state.draining or state.processed<self.limits.min_preview_frames:
                return completed([self._status(request,session,state)])
            observed=self._fps(state)
            if not self.limits.min_observed_fps<=observed<=self.limits.max_observed_fps:
                return completed([self._status(request,session,state)])
            features,quality=self._snapshot(state,with_quality=True);processed=state.processed_request
            state.preview_at=self.clock();state.preview_inflight=True
        def run():
            try:
                value=self.worker.predict(features,non_manual=False,preview=True,
                    deadline=time.monotonic()+self.limits.preview_interval_sec,
                    **({'quality':quality} if quality is not None else {}))
                with state.cv:
                    if state.state!=pb.RECEIVING:
                        return [self._event(request,pb.STATUS,utterance_id=state.name,status=pb.Status(state=state.state,detail='Preview superseded'))]
                    state.revision+=1
                    result=result_message(value,utterance_id=state.name,processed=processed,revision=state.revision,
                        is_final=False,observed_fps=observed,domain_context=state.domain)
                    return [self._event(request,pb.PARTIAL_RESULT,utterance_id=state.name,result=result)]
            except (InferenceBusy,InferenceDeadline):
                return [self._event(request,pb.STATUS,utterance_id=state.name,status=pb.Status(detail='Preview skipped due to load'))]
            except Exception:
                return [self._error(request,CvFault(pb.INTERNAL_ERROR,'Preview failed'))]
            finally:
                with state.cv:state.preview_inflight=False
        return self.results.submit(run)

    def reap_idle(self):
        with self.lock:
            for session in self.sessions.values():
                active=any(u.state==pb.FINALIZING for u in session.utterances.values())
                if not session.closed and not active and self.clock()-session.touched>=self.limits.idle_timeout_sec:
                    session.closed=True;session.expired=True
                    for state in session.utterances.values():
                        with state.cv:self._cancel(state)

    def close(self):
        with self.lock:
            if self.closed:return
            self.closed=True
            for session in self.sessions.values():
                session.closed=True
                for state in session.utterances.values():
                    with state.cv:self._cancel(state)
        if self._own_extraction:self.extraction.shutdown(wait=False,cancel_futures=False)
        if self._own_results:self.results.shutdown(wait=False,cancel_futures=False)
