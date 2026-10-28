"""Versioned 15fps sampling, CTC scores and portable auxiliary inference.

The cached OpenPose experiment normalizes at source rate, samples this spatial
trajectory, and recomputes velocity. It is not raw-detector re-extraction.
"""
from __future__ import annotations

import math
import warnings
import numpy as np
import torch

TIME_POLICY_15 = 'normalized-spatial-cache-time15-recompute-delta-v1'
QUESTION_FEATURE_VERSION = 'canonical74-face-eye-local-pool3-v1'
RELATIVE_QUESTION_VERSION = 'canonical74-relative-face-pool3-v2'


def sample_indices(timestamps: np.ndarray, fps: float = 15.0) -> np.ndarray:
    times = np.asarray(timestamps, dtype=np.float64)
    if (times.ndim != 1 or not len(times) or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0) or not np.isfinite(fps) or fps <= 0):
        raise ValueError('Expected increasing finite timestamps and positive fps')
    grid = np.arange(times[0], times[-1] + 1e-8, 1.0 / fps)
    indices = np.searchsorted(times, grid - 1e-8)
    return np.unique(np.minimum(indices, len(times) - 1))


def resample_cached_features(features: np.ndarray, timestamps: np.ndarray,
                             fps: float = 15.0) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(features)
    if x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != 465 or not np.isfinite(x).all():
        raise ValueError('Expected finite float32 [T,465]')
    if len(timestamps) != len(x):
        raise ValueError('Timestamp length differs')
    indices = sample_indices(timestamps, fps)
    output = x[indices].copy()
    output[:, 148:296] = np.diff(output[:, :148], axis=0, prepend=output[:1, :148])
    return output, np.asarray(timestamps, np.float32)[indices]


def restore_training_timebase(features: np.ndarray) -> np.ndarray:
    """15fps observations -> interpolated30fps model clock, without new pixels.

    Recompute delta/local/geometry and intersect masks across interpolated pairs.
    Original observations and the face/question branch stay at15fps.
    """
    from .preprocess import _hand_local_features, _engineered_features
    x=np.asarray(features,np.float32)
    if len(x)==1:return x.copy()
    positions=np.arange(2*len(x)-1,dtype=np.float64)/2
    lower=np.floor(positions).astype(int);upper=np.ceil(positions).astype(int)
    weight=(positions-lower).astype(np.float32)[:,None,None]
    original=x[:,:148].reshape(-1,74,2)
    xy=(1-weight)*original[lower]+weight*original[upper]
    masks=x[:,296:370]
    mask=(masks[lower]*masks[upper]).astype(np.float32)
    xy[mask<.5]=0
    delta=np.diff(xy,axis=0,prepend=xy[:1])
    return np.concatenate([xy.reshape(len(xy),148),delta.reshape(len(xy),148),mask,
                           _hand_local_features(xy,mask),_engineered_features(xy,mask)],axis=1).astype(np.float32)


def relative_face_summary(summary: np.ndarray) -> np.ndarray:
    block=np.asarray(summary[:504]).reshape(3,21,8)
    mean=block[:,:,:2];std=block[:,:,2:4];lower=block[:,:,4:6];upper=block[:,:,6:8]
    return np.concatenate([(mean[1:]-mean[:1]).ravel(),std.ravel(),
                           (upper.max(0)-lower.min(0)).ravel(),
                           (upper[1:]-upper[:1]).ravel(),(lower[1:]-lower[:1]).ravel(),
                           np.asarray(summary[-1:])])


def question_summary(features: np.ndarray, version: str = QUESTION_FEATURE_VERSION):
    vector,quality=face_summary(features)
    if version==RELATIVE_QUESTION_VERSION and vector is not None:
        vector=relative_face_summary(vector)
    elif version not in (QUESTION_FEATURE_VERSION,RELATIVE_QUESTION_VERSION):
        raise ValueError('Unknown question feature version')
    return vector,quality


def face_summary(features: np.ndarray) -> tuple[np.ndarray | None, dict]:
    """Only face geometry and observation quality; no IDs, gloss or duration."""
    x = np.asarray(features)
    xy = x[:, :148].reshape(-1, 74, 2)
    mask = x[:, 296:370] > 0.5
    axis = xy[:, 71] - xy[:, 72]
    scale = np.linalg.norm(axis, axis=1)
    valid = (mask[:, 71] & mask[:, 72] & mask[:, 70]
             & (mask[:, 42:62].sum(1) >= 16) & (scale > 1e-4))
    quality = {'face_valid_fraction': float(valid.mean()), 'face_valid_frames': int(valid.sum())}
    if valid.sum() < 5 or valid.mean() < 0.5:
        return None, quality
    u = axis / np.maximum(scale[:, None], 1e-4)
    v = np.stack([-u[:, 1], u[:, 0]], axis=1)
    points = np.concatenate([xy[:, 42:62], xy[:, 70:71]], axis=1)
    point_mask = np.concatenate([mask[:, 42:62], mask[:, 70:71]], axis=1)
    centered = points - (xy[:, 71:72] + xy[:, 72:73]) / 2
    local = np.stack([(centered * u[:, None]).sum(2), (centered * v[:, None]).sum(2)], axis=2)
    local /= np.maximum(scale[:, None, None], 1e-4)
    # Clamp extreme detector errors, not class-dependent feature values.
    local = np.clip(local, -10, 10)
    parts = []
    for indices in np.array_split(np.arange(len(x)), 3):
        selected = indices[valid[indices]]
        if not len(selected):
            parts.extend([0.] * 168)
            continue
        values = local[selected].copy()
        values[~point_mask[selected]] = np.nan
        # Same per-point statistics as the scalar formulation; vectorized to
        # keep the shared postprocessor inexpensive for laptop inference.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            percentiles = np.nanpercentile(values, [10,90], axis=0)
            block = np.concatenate([np.nanmean(values,axis=0), np.nanstd(values,axis=0),
                                    percentiles[0],percentiles[1]],axis=1)
        parts.extend(np.nan_to_num(block).ravel().tolist())
    return np.asarray(parts + [quality['face_valid_fraction']], np.float64), quality


def portable_probability(model: dict | None, values: np.ndarray) -> float | None:
    if model is None:
        return None
    x = np.asarray(values, np.float64)
    if model['kind'] == 'forest':
        return float(np.mean([portable_probability(tree,x) for tree in model['trees']]))
    if model['kind'] == 'tree':
        node = 0
        while model['left'][node] != -1:
            node = model['left'][node] if x[model['feature'][node]] <= model['threshold'][node] else model['right'][node]
        return float(model['probability'][node])
    if model['kind'] != 'logistic':
        raise ValueError('Unknown portable classifier')
    z = (x - np.asarray(model['mean'])) / np.asarray(model['scale'])
    score = float(z @ np.asarray(model['weights']) + model['bias'])
    return float(1 / (1 + np.exp(-np.clip(score, -40, 40))))


def logit_score(probability: float) -> np.ndarray:
    p = float(np.clip(probability, 1e-7, 1 - 1e-7))
    return np.asarray([math.log(p / (1 - p))], np.float64)


def ctc_scores(logits: torch.Tensor, id_to_gloss: dict[int, str],
               observed_fraction: float = 1.0) -> dict:
    """Greedy occurrences, excluding blank/padding from token scores."""
    logp = logits.detach().float().cpu().log_softmax(-1)
    if logp.ndim != 2 or not len(logp) or not torch.isfinite(logp).all():
        raise ValueError('Expected finite [T,C] logits')
    ids = logp.argmax(-1).tolist()
    probabilities = logp.exp()
    top = probabilities.topk(2, dim=-1).values
    tokens = []
    cursor = 0
    while cursor < len(ids):
        end = cursor + 1
        while end < len(ids) and ids[end] == ids[cursor]:
            end += 1
        token_id = ids[cursor]
        if token_id:
            values = logp[cursor:end, token_id]
            raw = float(values.mean().exp())
            tokens.append({'index': len(tokens), 'gloss': id_to_gloss[token_id], 'token_id': token_id,
                           'raw_score': raw, 'ctc_emission_span': [cursor, end],
                           'score_features': [float(values.mean()), float(values.min()),
                                              float((top[cursor:end, 0] - top[cursor:end, 1]).mean()),
                                              math.log1p(end - cursor), math.log1p(len(ids))]})
        cursor = end
    for token in tokens:
        token['score_features'].append(math.log1p(len(tokens)))
    blank_fraction = float(np.mean(np.asarray(ids) == 0))
    target = torch.tensor([t['token_id'] for t in tokens], dtype=torch.long)
    if len(target):
        loss = torch.nn.functional.ctc_loss(logp[:, None], target,
                                           torch.tensor([len(ids)]), torch.tensor([len(target)]),
                                           reduction='none')[0]
        log_probability = -float(loss)
    else:
        log_probability = float(logp[:, 0].sum())
    raw_logs = [math.log(max(t['raw_score'], 1e-12)) for t in tokens]
    entropy = float(-(probabilities * logp).sum(-1).mean())
    sequence_features = [float(np.mean(raw_logs)) if raw_logs else -20.0,
                         min(raw_logs) if raw_logs else -20.0,
                         math.log1p(len(tokens)), math.log1p(len(ids)), blank_fraction,
                         entropy, log_probability / len(ids), float(observed_fraction)]
    return {'tokens': tokens, 'predicted_glosses': [t['gloss'] for t in tokens],
            'sequence_features': sequence_features, 'ctc_log_probability': log_probability,
            'raw_score': math.exp(max(-700, log_probability / max(1, len(tokens))))}


def enriched_result(features: np.ndarray, logits: torch.Tensor, id_to_gloss: dict[int, str],
                    profile: dict, source: str) -> dict:
    observed = float((features[:, 296:370] > .5).any(1).mean())
    scores = ctc_scores(logits, id_to_gloss, observed)
    in_domain = source == 'aihub_openpose'
    # User deployment policy: return the existing OpenPose calibrator estimate
    # for MediaPipe too, while explicitly retaining its unvalidated status.
    estimates_available = source in ('aihub_openpose', 'mediapipe')
    sentence_confidence = portable_probability(profile.get('sentence_calibrator'), scores['sequence_features']) if estimates_available else None
    tokens = []
    for token in scores['tokens']:
        tokens.append({k: v for k, v in token.items() if k not in ('score_features', 'token_id')})
        tokens[-1]['confidence'] = portable_probability(profile.get('token_calibrator'), token['score_features']) if estimates_available else None
        clock = 30. if profile.get('input_adaptation')=='restore30' else 15.
        tokens[-1]['ctc_emission_time_sec']=[v/clock for v in token['ctc_emission_span']]
    qfeatures, quality = question_summary(features,profile['question'].get('feature_version',QUESTION_FEATURE_VERSION))
    qscore = portable_probability(profile['question']['model'], qfeatures) if qfeatures is not None else None
    if qscore is not None and profile['question'].get('calibrator'):
        qscore = portable_probability(profile['question']['calibrator'], logit_score(qscore))
    question = qscore >= profile['question']['threshold'] if qscore is not None else None
    threshold = profile.get('abstention_threshold')
    needs_review = (not scores['tokens'] or not estimates_available or sentence_confidence is None
                    or (threshold is not None and sentence_confidence < threshold))
    return {'schema_version': 'cv-result-v2', 'glosses': scores['predicted_glosses'],
            'predicted_glosses': scores['predicted_glosses'], 'token_confidences': tokens,
            'raw_score': scores['raw_score'], 'confidence': sentence_confidence,
            'sentence_confidence': sentence_confidence, 'confidence_scope': 'sentence_exact_match',
            'calibration_status': ('calibrated_openpose15' if in_domain and sentence_confidence is not None else
                                   'transferred_openpose15_unvalidated' if source=='mediapipe' and sentence_confidence is not None else
                                   'out_of_domain' if not in_domain else 'insufficient_calibration_data'),
            'is_question': question, 'question_score': qscore,
            'question_confidence': qscore if estimates_available else None,
            'question_status': ('insufficient_face_data' if question is None else
                                'ok' if in_domain else 'experimental_domain_transfer'),
            'question_model': profile['question']['name'], 'input_source': source,
            'input_fps': 15.0, 'time_policy': TIME_POLICY_15,
            'input_fps_scope':'nominal sampling target','ctc_time_origin':'first supplied sample',
            'input_mapping_version':('mediapipe-canonical74-v2' if source=='mediapipe' else 'canonical74-common2d-v1'),
            'model_timebase_fps': 30.0 if profile.get('input_adaptation')=='restore30' else 15.0,
            'input_adaptation':profile.get('input_adaptation','native15'),
            'domain_status': ('evaluated_openpose15' if in_domain else
                              'mediapipe_not_validated' if source=='mediapipe' else 'unvalidated_source'),
            'status': 'needs_review' if needs_review else 'ok', **quality}
