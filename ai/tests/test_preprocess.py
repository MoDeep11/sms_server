import numpy as np

from cv_pipeline.preprocess import preprocess_sequence


def test_preprocess_shape_and_padding() -> None:
    xyz = np.zeros((8, 74, 3), dtype=np.float32)
    mask = np.ones((8, 74), dtype=np.float32)
    xyz[:, 62] = (0.4, 0.5, 0.0)
    xyz[:, 63] = (0.6, 0.5, 0.0)
    result = preprocess_sequence(xyz, mask)
    assert result.features.shape == (15, 529)
    assert result.frame_mask[:8].all()
    assert not result.frame_mask[8:].any()
    assert np.isfinite(result.features).all()


def test_missing_landmark_is_explicitly_masked() -> None:
    xyz = np.random.default_rng(1).normal(size=(15, 74, 3)).astype(np.float32)
    mask = np.ones((15, 74), dtype=np.float32)
    mask[3, 0] = 0
    result = preprocess_sequence(xyz, mask)
    validity_offset = 74 * 3 * 2
    assert result.features[3, validity_offset] == 0
