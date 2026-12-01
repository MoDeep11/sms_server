"""Start the real service on an ephemeral local port and replay a supplied video."""
from dataclasses import replace
from pathlib import Path
import argparse,json
import torch

from cv_pipeline.cv_service import CvServicer,create_server,ROOT
from cv_pipeline.inference_worker import InferenceWorker
from cv_pipeline.proto.cv.v1 import cv_service_pb2 as pb
from cv_pipeline.stream_session import StreamLimits
from replay_cv_stream import replay


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,default=ROOT/'ai/sign_recognition/checkpoints/best.pt')
    p.add_argument('--profile',type=Path,default=ROOT/'ai/sign_recognition/inference_profile.json')
    p.add_argument('--extractor',choices=('rtmw','dwpose','mediapipe'),default='rtmw')
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--rtmw-model-dir',type=Path,default=ROOT/'ai/sign_recognition/rtmw_models')
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    torch.set_num_threads(4)
    worker=InferenceWorker(a.checkpoint,a.profile,device=a.device,input_source=a.extractor)
    if a.extractor=='rtmw':
        from cv_pipeline.rtmw_extractor import RtmwRuntime,RtmwStreamExtractor
        runtime=RtmwRuntime(a.rtmw_model_dir/'person.onnx',a.rtmw_model_dir/'rtmw.onnx',provider=a.device,threads=2)
        factory=lambda:RtmwStreamExtractor(runtime)
    elif a.extractor=='dwpose':
        from cv_pipeline.dwpose_extractor import DwPoseRuntime,DwPoseStreamExtractor
        runtime=DwPoseRuntime(ROOT/'ai/sign_recognition/dwpose_models/yolox_l.onnx',ROOT/'ai/sign_recognition/dwpose_models/dw-ll_ucoco_384.onnx',provider=a.device)
        factory=lambda:DwPoseStreamExtractor(runtime)
    else:factory=None
    native=worker.time_policy.endswith('native15')
    limits=replace(StreamLimits(),preview_enabled=True)
    servicer=CvServicer(worker,limits=limits,extractor_factory=factory)
    server,port=create_server(servicer,'127.0.0.1:0');server.start()
    try:
        normal=replay(f'127.0.0.1:{port}',a.video,preview=True)
        disabled=replay(f'127.0.0.1:{port}',a.video,non_manual=False)
        def result_of(run):
            final=run['final']
            assert final['type'] in ('CV_RESULT','FALLBACK')
            if final['type']=='FALLBACK':
                assert final['fallback']['reason']!='UNCALIBRATED_DOMAIN'
                return final['fallback']['diagnostic_result']
            return final['result']
        for run in (normal,disabled):
            result=result_of(run)
            assert 0<=result['confidence']<=1
            assert result['calibration_status']==('CALIBRATED_NATIVE15' if native else 'TRANSFERRED_OPENPOSE15_UNVALIDATED')
            assert all(0<=token['confidence']<=1 for token in result['token_confidences'])
            assert result['input_frames']==run['frames'], 'Rounded15fps captures must not be lost'
            assert result['model_frames']==(result['input_frames'] if native else 2*result['input_frames']-1)
        assert result_of(disabled)['question_status']=='QUESTION_DISABLED'
        assert 'is_question' not in result_of(disabled) and 'question_confidence' not in result_of(disabled)
        question=result_of(normal)
        if question.get('question_status')=='QUESTION_OK':
            assert 0<=question['question_confidence']<=1
        partial=[e for e in normal['events'] if e['type']=='PARTIAL_RESULT']
        assert partial and all(0<=e['result']['confidence']<=1 for e in partial)
        assert all(e['result']['calibration_status']=='PARTIAL_NOT_CALIBRATED' for e in partial)
        payload={'status':'passed','normal':normal,'question_disabled':disabled,
                 'partial_count':len(partial),'scope':'Two execution paths for one MP4, not an accuracy/latency benchmark.'}
        a.output.parent.mkdir(parents=True,exist_ok=True)
        with a.output.open('x') as handle:json.dump(payload,handle,ensure_ascii=False,indent=2)
        print(json.dumps({'status':'passed','frames':normal['frames'],'partial_count':len(partial),
            'glosses':result_of(normal)['glosses'], 'confidence':result_of(normal)['confidence'],
            'final_type':normal['final']['type'],
            'flush_roundtrip_ms':[normal['flush_roundtrip_ms'],disabled['flush_roundtrip_ms']]},ensure_ascii=False))
    finally:server.stop(0).wait();servicer.close()


if __name__=='__main__':main()
