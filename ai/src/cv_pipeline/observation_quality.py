"""The identical detector-score quality feature used by native15 training."""
import numpy as np

QUALITY_POLICY = 'detector-score-times-observation-mask-mean-v1'


def observation_quality(scores, masks):
    scores, masks = np.asarray(scores, np.float32), np.asarray(masks, np.float32)
    if scores.ndim != 2 or scores.shape[1] != 74 or masks.shape != scores.shape or not len(scores):
        raise ValueError('Expected matching nonempty [T,74] scores and masks')
    if not np.isfinite(scores).all() or not np.isin(masks, (0, 1)).all():
        raise ValueError('Expected finite detector scores and binary masks')
    return (np.clip(scores, 0, 1) * masks).mean(1).astype(np.float32)
