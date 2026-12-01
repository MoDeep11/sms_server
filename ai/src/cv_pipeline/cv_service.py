"""Internal CV gRPC service. Run with python -m cv_pipeline.cv_service --help."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import logging
from pathlib import Path
from queue import Empty, Full, Queue
from threading import BoundedSemaphore, Event, Lock, Thread
import uuid

import grpc
import sign_recognition

from .inference_worker import InferenceWorker
from .proto.cv.v1 import cv_service_pb2 as pb, cv_service_pb2_grpc as rpc
from .stream_session import CvFault, StreamLimits, StreamManager

LOG=logging.getLogger(__name__)
ROOT=Path(__file__).resolve().parents[3]
NATIVE_PACKAGE = Path(sign_recognition.__file__).resolve().parent


class CvServicer(rpc.CvServiceServicer):
    def __init__(self,worker,*,limits=None,max_streams=8,extractor_factory=None):
        self.worker,self.limits=worker,limits or StreamLimits()
        self.slots=BoundedSemaphore(max_streams)
        self.extraction=ThreadPoolExecutor(4,thread_name_prefix='cv-extract')
        self.results=ThreadPoolExecutor(4,thread_name_prefix='cv-result')
        self.extractor_factory=extractor_factory
        self.owners={};self.lock=Lock();self.managers={};self.closed=False

    def Health(self,request,context):
        return pb.HealthResponse(ready=not self.closed,model_version=self.worker.model_version,
                                 checkpoint_sha256=self.worker.checkpoint_sha256,
                                 profile_sha256=self.worker.profile_sha256,contract_version='sms.cv.v1')

    def Stream(self,request_iterator,context):
        if not self.slots.acquire(blocking=False):context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED,'CV stream limit reached')
        owner=uuid.uuid4().hex
        kwargs={'extractor_factory':self.extractor_factory} if self.extractor_factory else {}
        manager=StreamManager(self.worker,limits=self.limits,extraction_pool=self.extraction,result_pool=self.results,**kwargs)
        stop=Event();read_done=Event();out=Queue(maxsize=64);inflight=BoundedSemaphore(32)
        counts={'pending':0};count_lock=Lock()
        context.add_callback(stop.set)
        with self.lock:self.managers[owner]=manager
        def put(event):
            while not stop.is_set():
                try:out.put(event,timeout=.1);return
                except Full:continue
        def finish(future):
            try:
                for event in future.result():put(event)
            except Exception:LOG.exception('CV request future failed')
            finally:
                with count_lock:counts['pending']-=1
                inflight.release()
        def receive():
            try:
                for request in request_iterator:
                    if stop.is_set():break
                    if not inflight.acquire(blocking=False):
                        put(manager._error(request,CvFault(pb.RESOURCE_EXHAUSTED,'Too many in-flight CV commands',retryable=True)))
                        continue
                    with count_lock:counts['pending']+=1
                    with self.lock:
                        foreign=self.owners.get(request.session_id) not in (None,owner)
                        new_claim=not foreign and request.WhichOneof('command')=='start_session' and request.session_id not in self.owners
                        if new_claim:self.owners[request.session_id]=owner
                    if foreign:
                        from .stream_session import completed
                        future=completed([manager._error(request,CvFault(pb.SESSION_CONFLICT,'Session belongs to a different live stream'))])
                    else:
                        future=manager.accept(request)
                        if new_claim and request.session_id not in manager.sessions:
                            with self.lock:self.owners.pop(request.session_id,None)
                    future.add_done_callback(finish)
            except Exception:
                if not stop.is_set():LOG.exception('CV stream reader failed')
            finally:read_done.set()
        def reap():
            while not stop.wait(min(5.,self.limits.idle_timeout_sec/4)):
                manager.reap_idle()
        reader=Thread(target=receive,name='cv-rpc-input',daemon=True)
        reaper=Thread(target=reap,name='cv-rpc-ttl',daemon=True)
        reader.start();reaper.start();finalized=set()
        try:
            while not stop.is_set():
                with count_lock:pending=counts['pending']
                if read_done.is_set() and pending==0 and out.empty():break
                try:event=out.get(timeout=.1)
                except Empty:continue
                key=(event.session_id,event.utterance_id)
                if event.type==pb.PARTIAL_RESULT:
                    state=manager.sessions.get(event.session_id)
                    utterance=state.utterances.get(event.utterance_id) if state else None
                    if key in finalized or not utterance or utterance.state!=pb.RECEIVING:continue
                if event.type in (pb.CV_RESULT,pb.FALLBACK):finalized.add(key)
                yield event
        finally:
            stop.set();manager.close()
            with self.lock:
                self.managers.pop(owner,None)
                for session_id in [k for k,v in self.owners.items() if v==owner]:self.owners.pop(session_id)
            self.slots.release()
            reader.join(timeout=.2);reaper.join(timeout=.2)

    def close(self):
        with self.lock:
            self.closed=True;managers=list(self.managers.values())
        for manager in managers:manager.close()
        self.extraction.shutdown(wait=True,cancel_futures=False)
        self.results.shutdown(wait=True,cancel_futures=False)


def create_server(servicer,bind='127.0.0.1:50052',*,max_streams=8):
    server=grpc.server(ThreadPoolExecutor(max_workers=max_streams+2),options=[
        ('grpc.max_receive_message_length',servicer.limits.max_message_bytes),
        ('grpc.max_send_message_length',servicer.limits.max_message_bytes)])
    rpc.add_CvServiceServicer_to_server(servicer,server)
    port=server.add_insecure_port(bind)
    if port==0:raise RuntimeError(f'Cannot bind CV service: {bind}')
    return server,port


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bind',default='127.0.0.1:50052')
    p.add_argument('--checkpoint',type=Path,default=NATIVE_PACKAGE/'checkpoints/best.pt')
    p.add_argument('--profile',type=Path,default=NATIVE_PACKAGE/'inference_profile.json')
    p.add_argument('--limits',type=Path,default=ROOT/'ai/config/cv-service-limits.json')
    p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu')
    p.add_argument('--extractor',choices=['rtmw','dwpose','mediapipe'],default='rtmw')
    p.add_argument('--rtmw-provider',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--rtmw-detector',type=Path,default=NATIVE_PACKAGE/'rtmw_models/person.onnx')
    p.add_argument('--rtmw-pose',type=Path,default=NATIVE_PACKAGE/'rtmw_models/rtmw.onnx')
    p.add_argument('--dwpose-provider',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--dwpose-detector',type=Path,default=NATIVE_PACKAGE/'dwpose_models/yolox_l.onnx')
    p.add_argument('--dwpose-pose',type=Path,default=NATIVE_PACKAGE/'dwpose_models/dw-ll_ucoco_384.onnx')
    p.add_argument('--dwpose-confidence-threshold',type=float,default=.3)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--max-streams',type=int,default=8)
    a=p.parse_args()
    if a.threads<1 or a.max_streams<1:p.error('Positive thread/stream limits required')
    import torch
    torch.set_num_threads(a.threads)
    limits=StreamLimits(**json.loads(a.limits.read_text()))
    worker=InferenceWorker(a.checkpoint,a.profile,device=a.device,input_source=a.extractor)
    if a.extractor=='rtmw':
        from .rtmw_extractor import RtmwRuntime,RtmwStreamExtractor
        runtime=RtmwRuntime(a.rtmw_detector,a.rtmw_pose,provider=a.rtmw_provider,threads=a.threads)
        extractor_factory=lambda:RtmwStreamExtractor(runtime)
    elif a.extractor=='dwpose':
        from .dwpose_extractor import DwPoseRuntime,DwPoseStreamExtractor
        runtime=DwPoseRuntime(a.dwpose_detector,a.dwpose_pose,provider=a.dwpose_provider)
        extractor_factory=lambda:DwPoseStreamExtractor(runtime,confidence_threshold=a.dwpose_confidence_threshold)
    else:
        import mediapipe as mp
        if not hasattr(mp,'solutions'):raise RuntimeError('MediaPipe Holistic solutions API required')
        extractor_factory=None
    servicer=CvServicer(worker,limits=limits,max_streams=a.max_streams,extractor_factory=extractor_factory)
    server,port=create_server(servicer,a.bind,max_streams=a.max_streams)
    logging.basicConfig(level=logging.INFO)
    server.start();LOG.info('CV ready at %s, model=%s, limits=%s',a.bind,worker.model_version,asdict(limits))
    try:server.wait_for_termination()
    except KeyboardInterrupt:pass
    finally:server.stop(1).wait();servicer.close()


if __name__=='__main__':main()
