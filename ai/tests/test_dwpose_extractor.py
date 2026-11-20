from __future__ import annotations

import numpy as np
import pytest

from cv_pipeline.dwpose_extractor import DwPoseStreamExtractor, dwpose_to_canonical


def test_dwpose_coco_wholebody_mapping_to_canonical74() -> None:
    keypoints = np.column_stack((np.arange(133), np.arange(133) + 100)).astype(np.float32)
    scores = np.ones(133, np.float32)

    xy, mask = dwpose_to_canonical(keypoints, scores)

    assert np.array_equal(xy[0], keypoints[91])
    assert np.array_equal(xy[21], keypoints[112])
    assert np.array_equal(xy[42], keypoints[49])
    assert np.array_equal(xy[62], keypoints[5])
    assert np.array_equal(xy[63], keypoints[6])
    assert np.array_equal(xy[70], keypoints[0])
    assert np.array_equal(xy[73], (keypoints[5] + keypoints[6]) / 2)
    assert mask.tolist() == [1.0] * 74


def test_dwpose_mapping_masks_low_confidence_points() -> None:
    keypoints = np.ones((133, 2), np.float32)
    scores = np.ones(133, np.float32)
    scores[91] = 0.29
    scores[5] = np.nan

    xy, mask = dwpose_to_canonical(keypoints, scores, confidence_threshold=0.3)

    assert not mask[0] and np.array_equal(xy[0], (0, 0))
    assert not mask[62] and not mask[73]


class _Runtime:
    def __init__(self) -> None:
        self.previous = []

    def infer(self, image, previous_center):
        self.previous.append(previous_center)
        keypoints = np.ones((133, 2), np.float32)
        scores = np.ones(133, np.float32)
        return keypoints, scores, np.asarray((10, 20), np.float32)


def test_stream_extractor_tracks_person_locally_and_closes() -> None:
    runtime = _Runtime()
    extractor = DwPoseStreamExtractor(runtime)
    image = np.zeros((32, 32, 3), np.uint8)

    assert extractor.process(image)[1].sum() == 74
    extractor.process(image)
    assert runtime.previous[0] is None
    assert np.array_equal(runtime.previous[1], (10, 20))
    extractor.close()
    with pytest.raises(RuntimeError, match="closed"):
        extractor.process(image)
