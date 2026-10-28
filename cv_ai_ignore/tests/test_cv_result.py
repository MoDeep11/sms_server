import numpy as np
import pytest
import torch
from cv_pipeline.cv_result import ctc_scores, resample_cached_features, sample_indices, face_summary


def test_ctc_occurrences_preserve_repeat_after_blank_and_exclude_blank_scores():
    logits = torch.full((6, 3), -5.)
    for t, value in enumerate([0, 1, 1, 0, 1, 2]):
        logits[t, value] = 5.
    result = ctc_scores(logits, {1: 'A', 2: 'B'})
    assert result['predicted_glosses'] == ['A', 'A', 'B']
    assert [r['ctc_emission_span'] for r in result['tokens']] == [[1,3],[4,5],[5,6]]
    assert [r['index'] for r in result['tokens']] == [0,1,2]
    assert all(0 < r['raw_score'] <= 1 for r in result['tokens'])
    assert np.isfinite(result['sequence_features']).all()


def test_blank_only_is_empty_but_does_not_crash_sequence_scoring():
    result = ctc_scores(torch.tensor([[8.,-8.],[8.,-8.]]), {1:'A'})
    assert result['tokens'] == []
    assert result['predicted_glosses'] == []
    assert np.isfinite(result['sequence_features']).all()


def test_15fps_recomputes_motion_and_preserves_mask_static_channels():
    x = np.zeros((7,465),np.float32)
    x[:,0] = np.arange(7)
    x[:,148] = 1
    x[:,296:] = np.arange(169)
    output, times = resample_cached_features(x,np.arange(7)/30)
    assert output[:,0].tolist() == [0,2,4,6]
    assert output[:,148].tolist() == [0,2,2,2]
    np.testing.assert_array_equal(output[:,296:],x[::2,296:])
    np.testing.assert_allclose(times,[0,2/30,4/30,6/30])


def test_time_sampling_does_not_duplicate_low_rate_frames_or_accept_bad_clock():
    assert sample_indices(np.array([0.,.1,.2])).tolist() == [0,1,2]
    with pytest.raises(ValueError): sample_indices(np.array([0.,0.]))


def test_training_clock_restoration_recomputes_velocity_and_does_not_invent_observations():
    from cv_pipeline.cv_result import restore_training_timebase
    x=np.zeros((3,465),np.float32);x[:,0]=[0,2,4];x[:,296:370]=1
    restored=restore_training_timebase(x)
    assert restored[:,0].tolist()==[0,1,2,3,4]
    assert restored[:,148].tolist()==[0,1,1,1,1]
    x[1,296]=0
    restored=restore_training_timebase(x)
    assert restored[:,296].tolist()==[1,0,0,0,1]


def test_face_quality_failure_is_explicit_instead_of_zero_question_score():
    vector, quality = face_summary(np.zeros((20,465),np.float32))
    assert vector is None
    assert quality['face_valid_fraction'] == 0


def observed_features():
    x=np.zeros((30,465),np.float32)
    xy=x[:,:148].reshape(-1,74,2)
    xy[:]=np.random.default_rng(4).normal(size=xy.shape)*.1
    xy[:,71]=[1,0];xy[:,72]=[-1,0];xy[:,70]=[0,.5]
    x[:,296:370]=1
    return x


def test_face_summary_is_translation_and_scale_invariant():
    x=observed_features();a,_=face_summary(x)
    moved=x.copy();moved[:,:148]=(x[:,:148].reshape(-1,74,2)*3+[5,-7]).reshape(-1,148)
    b,_=face_summary(moved)
    assert a.shape==(505,)
    np.testing.assert_allclose(a,b,atol=1e-6)


def test_scored_session_checkpoint_binding_domain_and_invalid_input(tmp_path,monkeypatch):
    import json,math,hashlib
    from cv_pipeline import sentence_session as sessions
    class Dummy(torch.nn.Module):
        def forward(self,x,mask):
            output=torch.zeros(1,x.shape[1],2);output[:,:,1]=4
            return output
    monkeypatch.setattr(sessions,'load_sentence_checkpoint',lambda p,d:(Dummy(),{'model_name':'tcn','gloss_to_id':{'A':1}}))
    checkpoint=tmp_path/'best.pt';checkpoint.write_bytes(b'fixture')
    def constant(n,p):
        return {'kind':'logistic','mean':[0]*n,'scale':[1]*n,'weights':[0]*n,'bias':math.log(p/(1-p))}
    profile={'checkpoint_sha256':hashlib.sha256(b'fixture').hexdigest(),'model_name':'tcn',
             'sentence_calibrator':constant(8,.9),'token_calibrator':constant(6,.8),
             'abstention_threshold':.85,'question':{'name':'fixture','model':constant(505,.7),'threshold':.6}}
    path=tmp_path/'inference-profile.json';path.write_text(json.dumps(profile))
    session=sessions.SentenceSession(checkpoint,device='cpu',input_source='aihub_openpose')
    result=session.predict_features(observed_features())
    assert result['confidence']==pytest.approx(.9)
    assert result['token_confidences'][0]['confidence']==pytest.approx(.8)
    assert result['is_question'] is True and result['status']=='ok'
    session.input_source='mediapipe'
    transfer=session.predict_features(observed_features())
    assert transfer['confidence']==pytest.approx(.9)
    assert transfer['token_confidences'][0]['confidence']==pytest.approx(.8)
    assert transfer['question_confidence']==pytest.approx(.7)
    assert transfer['calibration_status']=='transferred_openpose15_unvalidated'
    assert transfer['domain_status']=='mediapipe_not_validated' and transfer['status']=='ok'
    assert transfer['question_status']=='experimental_domain_transfer'
    assert transfer['predicted_glosses']==result['predicted_glosses']
    session.input_source='unknown'
    unknown=session.predict_features(observed_features())
    assert unknown['confidence'] is None and unknown['question_confidence'] is None
    assert unknown['calibration_status']=='out_of_domain'
    session.start('invalid');session.append_landmarks(np.zeros((74,2)),np.zeros(74))
    invalid=session.finish()
    assert invalid['status']=='invalid_input' and invalid['is_question'] is None
    assert session.sample_id is None
    profile['checkpoint_sha256']='different';path.write_text(json.dumps(profile))
    with pytest.raises(ValueError,match='different checkpoint'):sessions.SentenceSession(checkpoint)


def test_mediapipe_semantic_lip_order_and_pose_visibility():
    from cv_pipeline.preprocess import assemble_74,MEDIAPIPE_MAPPING_VERSION
    face=np.arange(478*2,dtype=np.float32).reshape(478,2)
    pose=np.ones((33,2),np.float32);visibility=np.ones(33);visibility[11]=.1
    xy,mask=assemble_74(None,None,face,pose,mapping_version=MEDIAPIPE_MAPPING_VERSION,pose_visibility=visibility)
    np.testing.assert_array_equal(xy[50],face[61])
    np.testing.assert_array_equal(xy[53],face[0])
    np.testing.assert_array_equal(xy[56],face[291])
    np.testing.assert_array_equal(xy[59],face[17])
    assert not mask[62] and not mask[73] and mask[63]


def test_video_sampling_uses_pts_and_releases_capture(monkeypatch):
    import sys
    from types import SimpleNamespace
    from cv_pipeline import extract_mediapipe as extraction
    class Capture:
        index=0;released=False
        def isOpened(self):return True
        def read(self):
            if self.index==7:return False,None
            self.index+=1
            return True,np.zeros((10,10,3),np.uint8)
        def get(self,kind):
            return 30. if kind==extraction.cv2.CAP_PROP_FPS else (self.index-1)*1000/30
        def release(self):self.released=True
    capture=Capture()
    class Holistic:
        def __init__(self,**kwargs):pass
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def process(self,frame):return SimpleNamespace(left_hand_landmarks=None,right_hand_landmarks=None,face_landmarks=None,pose_landmarks=None)
    monkeypatch.setattr(extraction.cv2,'VideoCapture',lambda p:capture)
    monkeypatch.setitem(sys.modules,'mediapipe',SimpleNamespace(solutions=SimpleNamespace(holistic=SimpleNamespace(Holistic=Holistic))))
    xy,mask,times=extraction.extract_video_timed('fixture',15)
    assert len(xy)==4 and capture.released
    np.testing.assert_allclose(times,[0,2/30,4/30,6/30])


def test_openpose_scoring_is_identical_to_frozen_experiment_after_transfer_policy_change():
    import hashlib,importlib.util,json
    from pathlib import Path
    from cv_pipeline.cv_result import enriched_result
    root=Path(__file__).resolve().parents[2]
    path=root/'cv_ai_ignore/runtime_snapshots/cv15-final-v2/cv_result.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='c734e8599ba4e037cdf90a10529bb09dda9315cc4a874dd1b921849b4c251cf9'
    spec=importlib.util.spec_from_file_location('cv_pipeline._frozen_cv15_result',path)
    historical=importlib.util.module_from_spec(spec);spec.loader.exec_module(historical)
    profile=json.loads((root/'ai/config/inference_profiles/tcn-seed-42.json').read_text())
    logits=torch.randn((30,3),generator=torch.Generator().manual_seed(42))
    features=observed_features();labels={1:'A',2:'B'}
    assert enriched_result(features,logits,labels,profile,'aihub_openpose')==historical.enriched_result(features,logits,labels,profile,'aihub_openpose')
