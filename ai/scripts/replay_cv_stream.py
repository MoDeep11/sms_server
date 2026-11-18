"""Replay a local MP4 as JPEG/protobuf into the internal CV service (no backend)."""
from __future__ import annotations

import argparse
from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
from queue import Queue
from threading import Condition,Thread
import time
import uuid

import cv2
import grpc
import numpy as np
from google.protobuf.json_format import MessageToDict

from cv_pipeline.proto.cv.v1 import cv_service_pb2 as pb,cv_service_pb2_grpc as rpc


def video_frames(path):
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened():raise FileNotFoundError(path)
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps<=0:cap.release();raise ValueError('Source FPS required')
    origin=datetime.now(timezone.utc);index=0;last=-1.;next_ms=0.;output_index=0
    try:
        while True:
            ok,image=cap.read()
            if not ok:break
            pts=cap.get(cv2.CAP_PROP_POS_MSEC)
            ms=pts if np.isfinite(pts) and pts>=0 and pts>last else index*1000/fps
            if ms<=last:ms=last+1000/fps
            last=ms;index+=1
            if ms+1e-6<next_ms:continue
            next_ms=(np.floor((ms+1e-6)/(1000/15))+1)*(1000/15)
            ok,data=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,90])
            if not ok:raise ValueError('JPEG encoding failed')
            output_index+=1
            stamp=(origin+timedelta(milliseconds=float(ms))).isoformat(timespec='microseconds').replace('+00:00','Z')
            yield image.shape[1],image.shape[0],pb.Frame(frame_index=output_index,captured_at=stamp,jpeg=data.tobytes())
    finally:cap.release()


def replay(target,video,*,non_manual=True,timeout=120.,preview=False):
    started=time.monotonic();session='replay-'+uuid.uuid4().hex;utterance='sentence-1'
    commands=Queue(maxsize=8);cv=Condition();events=[];by_sequence={};failures=[]
    sequence=0;last_sign=0;last_frame=0
    channel=grpc.insecure_channel(target,options=[('grpc.max_receive_message_length',4*1024*1024),
                                                 ('grpc.max_send_message_length',4*1024*1024)])
    stub=rpc.CvServiceStub(channel)
    grpc.channel_ready_future(channel).result(timeout=10)
    health=stub.Health(pb.HealthRequest(),timeout=5)
    if not health.ready:channel.close();raise RuntimeError('CV server is not ready')
    call=stub.Stream(iter(commands.get,None),timeout=timeout)
    def receive():
        try:
            for event in call:
                with cv:
                    events.append(event);by_sequence.setdefault(event.request_sequence,[]).append(event);cv.notify_all()
        except Exception as exc:
            with cv:failures.append(exc);cv.notify_all()
    reader=Thread(target=receive,daemon=True);reader.start()
    def send(command):
        nonlocal sequence
        sequence+=1
        request=pb.CvRequest(api_version=1,session_id=session,request_sequence=sequence,
            timestamp=datetime.now(timezone.utc).isoformat(timespec='microseconds').replace('+00:00','Z'),**command)
        commands.put(request,timeout=5)
        with cv:
            if not cv.wait_for(lambda:sequence in by_sequence or failures,10):raise TimeoutError('No CV response')
            if failures:raise failures[0]
            event=by_sequence[sequence][-1]
        if event.type==pb.ERROR:raise RuntimeError(f'{pb.ErrorCode.Name(event.error.code)}: {event.error.message}')
        return event
    try:
        ready=send({'start_session':pb.StartSession()})
        def batch(items):
            nonlocal last_sign,last_frame
            width,height=items[0][:2]
            if any(v[:2]!=(width,height) for v in items):raise ValueError('Video dimensions changed')
            payload=pb.SignFrame(utterance_id=utterance,width=width,height=height,fps=15,
                frames=[v[2] for v in items],non_manual_features_enabled=non_manual)
            event=send({'sign_frame':payload});last_sign=sequence;last_frame=items[-1][2].frame_index
            while event.status.processed_frame_index<last_frame:
                time.sleep(.02)
                event=send({'get_status':pb.GetStatus(utterance_id=utterance)})
            if preview and ready.ready.preview_enabled:
                send({'preview':pb.Preview(utterance_id=utterance)})
        items=[]
        for item in video_frames(video):
            items.append(item)
            if len(items)==3:batch(items);items=[]
        if items:batch(items)
        if not last_frame:raise ValueError('No video frames')
        flush_started=time.monotonic()
        final=send({'control':pb.Control(action=pb.FLUSH,utterance_id=utterance,
                    last_frame_index=last_frame,last_sign_request_sequence=last_sign)})
        elapsed=(time.monotonic()-flush_started)*1000
        send({'end_session':pb.EndSession(action=pb.CANCEL_PENDING)})
        commands.put(None,timeout=1);reader.join(timeout=2)
        if failures:raise failures[0]
        return {'server':MessageToDict(health,preserving_proto_field_name=True),
            'video':str(Path(video).resolve()),'frames':last_frame,'requests':sequence,
            'flush_roundtrip_ms':elapsed,'replay_elapsed_sec':time.monotonic()-started,
            'final':MessageToDict(final,preserving_proto_field_name=True),
            'events':[MessageToDict(e,preserving_proto_field_name=True) for e in events],
            'scope':'Single-video execution smoke; not an accuracy benchmark or STOMP/backend/TTS test.'}
    finally:
        call.cancel();channel.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',default='127.0.0.1:50051');p.add_argument('--video',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--disable-question',action='store_true')
    p.add_argument('--preview',action='store_true');p.add_argument('--timeout',type=float,default=120)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    result=replay(a.target,a.video,non_manual=not a.disable_question,timeout=a.timeout,preview=a.preview)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as handle:json.dump(result,handle,ensure_ascii=False,indent=2)
    print(json.dumps({'frames':result['frames'],'final_type':result['final']['type'],
                      'flush_roundtrip_ms':result['flush_roundtrip_ms'],'output':str(a.output)},ensure_ascii=False))


if __name__=='__main__':main()
