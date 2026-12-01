"""RTMW own-domain calibration and explicit quality are mandatory."""
import json
import time
from unittest.mock import patch
import numpy as np
import pytest

torch=pytest.importorskip('torch')
from cv_pipeline.sequence import file_sha256
from cv_pipeline.inference_worker import InferenceWorker
from cv_pipeline.result_adapter import result_message
from cv_pipeline.proto.cv.v1 import cv_service_pb2 as pb
from sign_recognition.inference import NativeSession
from sign_recognition.models import Recognizer


@pytest.fixture
def assets(tmp_path):
    torch.set_num_threads(2)
    model=Recognizer('tcn',2,'sentence','all',0)
    checkpoint=tmp_path/'best.pt'
    torch.save(dict(model=model.state_dict(),vocabulary={'목':1,'통증':2},word_vocabulary={},
                    config=dict(architecture='tcn',task='sentence',ablation='all',fps=15,seed=42)),checkpoint)
    sha=file_sha256(checkpoint)
    def calibrated(width):return dict(status='fitted_REAL06',center=[0.]*width,scale=[1.]*width,coef=[0.]*width,intercept=2.,threshold=.5)
    profile=dict(schema_version='sms-native15-profile-v1',checkpoint_sha256=sha,input_source='rtmw',
                 calibration_mode='own_REAL06',abstention_threshold=.5,
                 calibration_evidence=dict(checkpoint_sha256=sha,input_source='rtmw',calibration_signers=['REAL06'],selection_signers=['REAL08']),
                 profiles=dict(sentence=calibrated(8),token=calibrated(6),question=calibrated(1)))
    path=tmp_path/'profile.json';path.write_text(json.dumps(profile))
    return checkpoint,path,profile


def test_quality_reaches_model_without_shared_request_hooks(assets):
    checkpoint,profile,_=assets
    session=NativeSession(checkpoint,profile=profile,device='cpu',input_source='rtmw')
    features=np.zeros((10,465),np.float32);features[:,296:370]=1
    q=np.linspace(.1,.9,10,dtype=np.float32)
    with patch.object(session.model,'forward',wraps=session.model.forward) as forward:
        value=session.predict_features(features,quality=q)
        np.testing.assert_array_equal(forward.call_args.args[2].cpu().numpy()[0],q)
    assert value['input_mapping_version']=='coco133-canonical74-v1'
    assert not session.model._forward_pre_hooks
    with pytest.raises(ValueError,match='quality'):session.predict_features(features)
    with pytest.raises(ValueError):session.predict_features(features,quality=q[:9])


def test_rtwm_refuses_borrowed_other_extractor_profile(assets):
    checkpoint,path,profile=assets
    profile.update(input_source='mediapipe',compatible_input_sources=['mediapipe','rtmw'])
    path.write_text(json.dumps(profile))
    with pytest.raises(ValueError,match='own'):NativeSession(checkpoint,profile=path,input_source='rtmw')


def test_no_observations_remains_typed_invalid_input_through_service(assets):
    checkpoint,path,_=assets
    worker=InferenceWorker(checkpoint,path,input_source='rtmw')
    value=worker.predict(np.zeros((10,465),np.float32),quality=np.zeros(10,np.float32),
                         non_manual=True,deadline=time.monotonic()+5)
    result=result_message(value,utterance_id='empty',processed=10,revision=1,is_final=True,observed_fps=15.,domain_context='emergency')
    assert result.quality_status==pb.INVALID_INPUT and not result.glosses
    assert result.mapping_version=='coco133-canonical74-v1'
