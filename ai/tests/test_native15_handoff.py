"""Regression coverage for the native15 checkpoint and existing service adapter."""
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import pytest

# torch ships only in the CV requirements, not ai/requirements.txt. Skip this
# module instead of failing collection when it isn't installed.
torch = pytest.importorskip("torch")

from cv_pipeline.inference_worker import InferenceWorker
from cv_pipeline.result_adapter import result_message, quality_fallback
from cv_pipeline.proto.cv.v1 import cv_service_pb2 as pb
from cv_pipeline.sequence import file_sha256
from sign_recognition.inference import NativeSession
from sign_recognition.models import Recognizer
from sign_recognition.preprocessing import preprocess_landmarks, validate_features

# sign_recognition.training.train pulls in sign_recognition.training.engine,
# which imports sklearn. scikit-learn only ships in ai/requirements-cv-dev.txt
# (the CV-only dev environment), not in ai/requirements-dev.txt (what
# `make install-ai` / the default `make test` installs). Skip this module
# instead of failing collection when it isn't present.
pytest.importorskip("sklearn")
from sign_recognition.training.train import prepare_manifest


class Native15HandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.temporary = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.temporary.name)
        model = Recognizer('tcn', 2, 'sentence', 'all', 2)
        with torch.no_grad():
            model.recognizer.ctc_head.weight.zero_()
            model.recognizer.ctc_head.bias[:] = torch.tensor([-10., 10., -10.])
        checkpoint = {
            'model': model.state_dict(), 'vocabulary': {'가다':1,'병원':2},
            'word_vocabulary': {'가다':1,'병원':2},
            'config': {'architecture':'tcn','task':'sentence','ablation':'all','fps':15,'seed':42},
        }
        cls.checkpoint = cls.folder / 'best.pt'
        torch.save(checkpoint, cls.checkpoint)
        def profile(width):
            return {'status':'fitted_REAL06','center':[0.]*width,'scale':[1.]*width,
                    'coef':[0.]*width,'intercept':2.,'threshold':.5}
        cls.profile = cls.folder / 'profile.json'
        cls.profile.write_text(json.dumps({
            'schema_version':'sms-native15-profile-v1','checkpoint_sha256':file_sha256(cls.checkpoint),
            'input_source':'mediapipe','model_name':'tcn','seed':42,'input_adaptation':'native15',
            'abstention_threshold':.5,
            'profiles':{'sentence':profile(8),'token':profile(6),'question':profile(1)},
        }))
        cls.features = np.zeros((20,465), np.float32)
        cls.features[:,296:370] = 1

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def session(self):
        return NativeSession(self.checkpoint,profile=self.profile,device='cpu')

    def test_gloss_output_uses_native_frame_count(self):
        value = self.session().predict_features(self.features)
        self.assertEqual(value['glosses'], ['가다'])
        self.assertEqual(value['input_frames'], value['model_frames'])
        self.assertEqual(value['model_timebase_fps'], 15.)
        self.assertEqual(value['calibration_status'], 'calibrated_native15')
        self.assertGreater(value['confidence'], .5)
        self.assertTrue(value['is_question'])

    def test_real_joint_checkpoint_has_strict_state_keys(self):
        for architecture in ('tcn','bilstm','stgcn'):
            model = Recognizer(architecture,2,'sentence','all',2)
            restored = Recognizer(architecture,2,'sentence','all',2)
            restored.load_state_dict(model.state_dict(),strict=True)
            output = restored(torch.from_numpy(self.features)[None],
                              torch.ones(1,20,dtype=torch.bool),torch.ones(1,20))
            self.assertEqual(output[0].shape,(1,20,3))

    def test_checkpoint_profile_mismatch_rejected(self):
        bad = self.folder / 'bad.json'
        content = json.loads(self.profile.read_text())
        content['checkpoint_sha256'] = '0'*64
        bad.write_text(json.dumps(content))
        with self.assertRaisesRegex(ValueError, 'different checkpoint'):
            NativeSession(self.checkpoint,profile=bad,device='cpu')

    def test_other_extractor_profile_rejected(self):
        with self.assertRaisesRegex(ValueError, 'different extractor'):
            NativeSession(self.checkpoint,profile=self.profile,input_source='dwpose',device='cpu')

    def test_dwpose_transfer_is_explicit_and_can_return_glosses(self):
        profile_path = self.folder / 'dwpose-profile.json'
        content = json.loads(self.profile.read_text())
        content['compatible_input_sources'] = ['mediapipe', 'dwpose']
        content['calibration_source'] = 'mediapipe'
        profile_path.write_text(json.dumps(content))
        session = NativeSession(
            self.checkpoint, profile=profile_path, input_source='dwpose', device='cpu'
        )

        value = session.predict_features(self.features)
        self.assertEqual(value['glosses'], ['가다'])
        self.assertEqual(value['input_source'], 'dwpose')
        self.assertEqual(value['input_mapping_version'], 'dwpose-coco-wholebody133-canonical74-v1')
        self.assertEqual(value['calibration_status'], 'transferred_dwpose15_unvalidated')
        self.assertEqual(value['question_status'], 'experimental_domain_transfer')
        # InferenceWorker adds these two fields on top of the session output.
        value.update(model_version='test-model', profile_sha256='0' * 64)
        result = result_message(value, utterance_id='test', processed=1, revision=1,
                                is_final=True, observed_fps=15., domain_context='emergency')
        self.assertEqual(result.calibration_status, pb.TRANSFERRED_DWPOSE15_UNVALIDATED)
        self.assertIsNone(quality_fallback(result, .5))

    def test_all_missing_landmarks_are_rejected(self):
        value = self.session().predict_features(np.zeros_like(self.features))
        self.assertEqual(value['status'],'invalid_input')
        self.assertIsNone(value['confidence'])
        self.assertIsNone(value['is_question'])

    def test_face_missing_keeps_question_unknown(self):
        values = self.features.copy()
        values[:,338:358] = 0
        value = self.session().predict_features(values)
        self.assertEqual(value['glosses'],['가다'])
        self.assertIsNone(value['is_question'])

    def test_feature_masks_are_binary(self):
        values = self.features.copy()
        values[0,296] = .25
        with self.assertRaises(ValueError):
            validate_features(values)

    def test_preprocessing_rejects_30fps_input(self):
        with self.assertRaisesRegex(ValueError, '15fps'):
            preprocess_landmarks(np.ones((20,74,2)),np.ones((20,74)),np.arange(20)/30)

    def test_service_returns_calibrated_native15_result(self):
        worker = InferenceWorker(self.checkpoint,self.profile,device='cpu')
        value = worker.predict(self.features,non_manual=True,deadline=time.monotonic()+10)
        result = result_message(value,utterance_id='test',processed=1,revision=1,
                                is_final=True,observed_fps=15.,domain_context='emergency')
        result = pb.CvResult.FromString(result.SerializeToString())
        self.assertEqual(list(result.glosses),['가다'])
        self.assertEqual(result.calibration_status,pb.CALIBRATED_NATIVE15)
        self.assertIsNone(quality_fallback(result,.5))
        self.assertEqual(result.model_timebase_fps,15.)

    def test_portable_training_reads_checked_auxiliary_data(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            times = np.arange(20)/15
            xy = np.zeros((20,74,2),np.float32)
            xy[:,62,0] = 100
            xy[:,63,0] = 200
            core = folder/'A.npz'
            np.savez(core,xy=xy,landmark_mask=np.ones((20,74)),timestamp_sec=times)
            aux = folder/'C.npz'
            def write_aux(checksum):
                np.savez(aux,base_sha256=checksum,timestamp_sec=times,
                         unknown_weak_target=np.full(20,-1),detector_score=np.ones((20,74)),
                         question_label=1,question_source_label_valid=True)
            write_aux(file_sha256(core))
            manifest = folder/'manifest.jsonl'
            manifest.write_text(json.dumps({'sample_id':'clip_REAL01_F','signer_id':'REAL01',
                                            'glosses':['가다'],'landmarks':'A.npz','auxiliary':'C.npz'}))
            rows = prepare_manifest(manifest,folder/'cache',{'가다':1})
            self.assertEqual(rows[0]['question'],1)
            self.assertTrue(np.all(np.load(folder/'cache/aux.npy')[:,1]==1))
            write_aux('0'*64)
            with self.assertRaisesRegex(ValueError,'checksum linkage'):
                prepare_manifest(manifest,folder/'broken-cache',{'가다':1})

    def test_legacy_restore30_worker_stays_supported(self):
        profile_path = self.folder / 'legacy-profile.json'
        profile_path.write_text(json.dumps({'seed':42,'input_adaptation':'restore30'}))
        base = SimpleNamespace(checkpoint={'model_name':'tcn'},
                               profile={'seed':42,'input_adaptation':'restore30',
                                        'question':{'model':None,'calibrator':None}})
        base.predict_features = lambda features: {'input_frames':len(features),'model_frames':2*len(features)-1}
        with patch('cv_pipeline.inference_worker.SentenceSession',return_value=base):
            worker = InferenceWorker(self.checkpoint,profile_path)
            result = worker.predict(self.features,non_manual=False,deadline=time.monotonic()+10)
        self.assertEqual(result['model_frames'],39)
        self.assertTrue(result['time_policy'].endswith('restore30'))
        self.assertEqual(result['question_status'],'disabled')

    def test_service_question_disabled_and_preview(self):
        worker = InferenceWorker(self.checkpoint,self.profile,device='cpu')
        value = worker.predict(self.features,non_manual=False,deadline=time.monotonic()+10)
        self.assertIsNone(value['is_question'])
        self.assertEqual(value['question_status'],'disabled')
        preview = worker.predict(self.features,non_manual=True,deadline=time.monotonic()+10,preview=True)
        self.assertEqual(preview['calibration_status'],'partial_not_calibrated')
        self.assertIsNone(preview['is_question'])
        self.assertTrue(worker.base.question_enabled)


if __name__ == '__main__':
    unittest.main()
