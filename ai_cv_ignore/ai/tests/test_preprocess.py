import numpy as np

from cv_pipeline.preprocess import preprocess_sequence


def test_preprocess_shape_and_padding() -> None:
    xyz = np.zeros((8, 74, 2), dtype=np.float32)
    mask = np.ones((8, 74), dtype=np.float32)
    xyz[:, 62] = (0.4, 0.5)
    xyz[:, 63] = (0.6, 0.5)
    result = preprocess_sequence(xyz, mask, target_frames=15)
    assert result.features.shape == (15, 465)
    assert result.frame_mask[:8].all()
    assert not result.frame_mask[8:].any()
    assert np.isfinite(result.features).all()


def test_missing_landmark_is_explicitly_masked() -> None:
    xyz = np.random.default_rng(1).normal(size=(15, 74, 2)).astype(np.float32)
    mask = np.ones((15, 74), dtype=np.float32)
    mask[3, 0] = 0
    result = preprocess_sequence(xyz, mask)
    validity_offset = 74 * 2 * 2
    assert result.features[3, validity_offset] == 0


def test_supported_target_frame_lengths() -> None:
    xy = np.random.default_rng(2).normal(size=(42, 74, 2)).astype(np.float32)
    mask = np.ones((42, 74), dtype=np.float32)
    for frames in (15, 30, 45, 60):
        result = preprocess_sequence(xy, mask, target_frames=frames)
        assert result.features.shape == (frames, 465)
        assert np.isfinite(result.features).all()
