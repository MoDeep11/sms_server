"""Validated native 15fps canonical74 input using the existing SMS preprocessing."""
from pathlib import Path

import numpy as np

from cv_pipeline.build_sentence_features import sentence_features


def preprocess_landmarks(xy, landmark_mask, timestamp_sec=None):
    xy = np.asarray(xy, np.float32)
    mask = np.asarray(landmark_mask, np.float32)
    if xy.ndim != 3 or xy.shape[1:] != (74, 2) or not len(xy):
        raise ValueError('Expected nonempty pixel coordinates [T,74,2]')
    if mask.shape != xy.shape[:2] or not np.isin(mask, (0, 1)).all() or not np.isfinite(xy).all():
        raise ValueError('Expected finite coordinates and binary landmark_mask [T,74]')
    if timestamp_sec is not None:
        times = np.asarray(timestamp_sec, np.float64)
        if times.shape != (len(xy),) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError('Expected increasing timestamps [T]')
        if len(times) > 1 and not np.allclose(np.diff(times), 1 / 15, atol=.015):
            raise ValueError('Select observations on a 15fps time grid before preprocessing')
    return sentence_features(xy, mask)[0]


def validate_features(features):
    x = np.asarray(features, np.float32)
    if x.ndim != 2 or x.shape[1] != 465 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected finite full-sentence features [T,465]')
    if not np.isin(x[:, 296:370], (0, 1)).all():
        raise ValueError('Landmark observation masks must be binary')
    return x


def load_landmarks(path: Path):
    with np.load(path, allow_pickle=False) as data:
        if 'features' in data:
            features = validate_features(data['features'])
            if 'frame_mask' in data:
                mask = data['frame_mask']
                if mask.shape != (len(features),) or not np.isin(mask, (0, 1)).all():
                    raise ValueError('Invalid frame_mask')
                length = int(mask.sum())
                if not np.array_equal(mask, np.arange(len(mask)) < length) or not length:
                    raise ValueError('frame_mask must be a nonempty valid prefix')
                features = features[:length]
            return features
        times = data['timestamp_sec'] if 'timestamp_sec' in data else None
        return preprocess_landmarks(data['xy'], data['landmark_mask'], times)
