"""Reference-free native 15fps inference for offline and CV streaming clients."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cv_pipeline.cv_result import ctc_scores
from cv_pipeline.sequence import file_sha256
from cv_pipeline.sentence_runtime import resolve_device
from cv_pipeline.observation_quality import QUALITY_POLICY

from .models import Recognizer
from .preprocessing import load_landmarks, validate_features

PACKAGE = Path(__file__).parent


def probability(profile, features):
    if profile.get('status') != 'fitted_REAL06':
        return None
    x = np.asarray(features, np.float64)
    z = ((x - np.asarray(profile['center'])) / np.asarray(profile['scale'])) @ np.asarray(profile['coef'])
    return float(1 / (1 + np.exp(-np.clip(z + profile['intercept'], -50, 50))))


class NativeSession:
    def __init__(self, checkpoint, *, profile=None, device='auto', input_source='mediapipe'):
        checkpoint = Path(checkpoint)
        self.device = resolve_device(device)
        self.profile = json.loads(Path(profile or PACKAGE/'inference_profile.json').read_text())
        if self.profile.get('schema_version') != 'sms-native15-profile-v1':
            raise ValueError('Expected a native15 inference profile')
        if self.profile['checkpoint_sha256'] != file_sha256(checkpoint):
            raise ValueError('Profile belongs to a different checkpoint')
        self.checkpoint = torch.load(checkpoint, map_location='cpu', weights_only=True)
        config = self.checkpoint['config']
        self.model = Recognizer(config['architecture'], len(self.checkpoint['vocabulary']),
                                config['task'], config['ablation'],
                                len(self.checkpoint.get('word_vocabulary', {})),
                                model_args=self.checkpoint.get('model_args')).to(self.device)
        self.model.load_state_dict(self.checkpoint['model'], strict=True)
        self.model.eval()
        self.id_to_gloss = {int(index): label for label, index in self.checkpoint['vocabulary'].items()}
        compatible = self.profile.get('compatible_input_sources',[self.profile['input_source']])
        if input_source not in compatible:
            raise ValueError('Profile belongs to a different extractor')
        self.calibration_source = self.profile.get('calibration_source',self.profile['input_source'])
        if input_source=='rtmw':
            evidence=self.profile.get('calibration_evidence',{})
            if (self.profile['input_source']!='rtmw' or self.calibration_source!='rtmw'
                    or self.profile.get('calibration_mode')!='own_REAL06'
                    or evidence.get('checkpoint_sha256')!=self.profile['checkpoint_sha256']
                    or evidence.get('input_source')!='rtmw'
                    or evidence.get('calibration_signers')!=['REAL06']
                    or evidence.get('selection_signers')!=['REAL08']):
                raise ValueError('RTMW requires its own checkpoint/extractor REAL06 calibration evidence')
        if config['task'] != 'sentence' or config.get('fps') != 15:
            raise ValueError('Expected a native15 sentence checkpoint')
        self.question_enabled = True
        self.input_source = input_source
        self.mapping_version = ('coco133-canonical74-v1' if input_source=='rtmw' else
                                'dwpose-coco-wholebody133-canonical74-v1' if input_source=='dwpose' else
                                'mediapipe-canonical74-v2')
        self.time_policy = f'{input_source}-capture15-nearest-grid-v1-native15'
        self.checkpoint['model_name'] = config['architecture']

    @torch.inference_mode()
    def predict_features(self, features, sample_id='sentence', *, quality=None):
        x = validate_features(features)
        if quality is None and self.input_source=='rtmw':
            raise ValueError('RTMW requires training-matched detector-score quality')
        if quality is not None:
            quality=np.asarray(quality,np.float32)
            if quality.shape!=(len(x),) or not np.isfinite(quality).all() or ((quality<0)|(quality>1)).any():
                raise ValueError('Expected one finite [0,1] quality value per frame')
        observed = x[:, 296:370] > .5
        hands = observed[:, :42].any(1)
        valid = observed.any(1)
        shoulders = observed[:, 62] & observed[:, 63]
        if valid.mean() < .8 or not hands.any() or not shoulders.any():
            return {
                'sample_id': sample_id, 'status': 'invalid_input', 'glosses': [],
                'predicted_glosses': [], 'confidence': None, 'token_confidences': [],
                'calibration_status': 'input_rejected', 'question_status': 'input_rejected',
                'is_question': None, 'input_source': self.input_source,
                'input_frames': len(x), 'model_frames': 0, 'model_timebase_fps': 15.,
                'input_mapping_version': self.mapping_version, 'time_policy': self.time_policy,
            }
        values = torch.from_numpy(x.copy()).unsqueeze(0).to(self.device)
        mask = torch.ones(1, len(x), dtype=torch.bool, device=self.device)
        quality = torch.from_numpy((observed.mean(1).astype(np.float32) if quality is None else quality).copy()).unsqueeze(0).to(self.device)
        logits, _, question = self.model(values, mask, quality)
        scores = ctc_scores(logits[0].cpu(), self.id_to_gloss, float(valid.mean()))
        profiles = self.profile['profiles']
        confidence = probability(profiles['sentence'], scores['sequence_features'])
        tokens = []
        for token in scores['tokens']:
            item = {key: value for key, value in token.items() if key not in ('score_features', 'token_id')}
            item['confidence'] = probability(profiles['token'], token['score_features'])
            item['ctc_emission_time_sec'] = [value / 15 for value in item['ctc_emission_span']]
            tokens.append(item)
        enough_face = (observed[:, 42:62].sum(1) >= 8).sum() >= 3
        qscore = None
        question_available = question is not None
        question_status = ('disabled' if not self.question_enabled or not question_available
                           else 'insufficient_face_data')
        if self.question_enabled and enough_face and question is not None:
            qscore = probability(profiles['question'], [float(question.cpu()[0])])
            if qscore is not None:
                question_status = ('ok' if self.input_source==self.calibration_source
                                   else 'experimental_domain_transfer')
        question_threshold = profiles['question'].get('threshold', .5)
        threshold = self.profile.get('abstention_threshold')
        review = (not tokens or confidence is None or (threshold is not None and confidence < threshold))
        return {
            'sample_id': sample_id, 'schema_version': 'cv-result-v2',
            'glosses': scores['predicted_glosses'], 'predicted_glosses': scores['predicted_glosses'],
            'token_confidences': tokens, 'raw_score': scores['raw_score'],
            'confidence': confidence, 'sentence_confidence': confidence,
            'confidence_scope': 'sentence_exact_match',
            'calibration_status': ('calibrated_native15' if confidence is not None and self.input_source==self.calibration_source else
                                   'transferred_dwpose15_unvalidated' if confidence is not None and self.input_source=='dwpose' else
                                   'insufficient_calibration_data'),
            'is_question': qscore >= question_threshold if qscore is not None else None,
            'question_score': qscore, 'question_confidence': qscore, 'question_status': question_status,
            'status': 'needs_review' if review else 'ok', 'input_source': self.input_source,
            'input_frames': len(x), 'model_frames': len(x), 'model_timebase_fps': 15.,
            'input_fps': 15., 'input_mapping_version': self.mapping_version,
            'quality_input_policy': QUALITY_POLICY if self.input_source=='rtmw' else 'caller_supplied_or_observation_fraction',
            'time_policy': self.time_policy, 'input_adaptation': 'native15',
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=PACKAGE/'checkpoints/best.pt')
    parser.add_argument('--profile', type=Path, default=PACKAGE/'inference_profile.json')
    parser.add_argument('--landmarks', type=Path, required=True)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='cpu')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--input-source',choices=('rtmw','dwpose','mediapipe'))
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    source=args.input_source or json.loads(args.profile.read_text())['input_source']
    session = NativeSession(args.checkpoint, profile=args.profile, device=args.device,input_source=source)
    features=load_landmarks(args.landmarks)
    quality=None
    with np.load(args.landmarks,allow_pickle=False) as data:
        if 'quality' in data:quality=np.asarray(data['quality'],np.float32)[:len(features)]
        elif 'detector_score' in data and 'landmark_mask' in data:
            from cv_pipeline.observation_quality import observation_quality
            quality=observation_quality(data['detector_score'],data['landmark_mask'])[:len(features)]
    print(json.dumps(session.predict_features(features,quality=quality), ensure_ascii=False))


if __name__ == '__main__':
    main()
