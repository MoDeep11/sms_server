from types import SimpleNamespace

import numpy as np

from cv_pipeline.webcam_demo import Prediction, _landmarks_to_pixels, _status_text


def test_landmarks_are_converted_to_pixel_coordinates() -> None:
    landmarks = SimpleNamespace(
        landmark=[SimpleNamespace(x=0.25, y=0.5), SimpleNamespace(x=1.0, y=0.0)]
    )
    result = _landmarks_to_pixels(landmarks, width=1920, height=1080)
    assert result is not None
    assert result.dtype == np.float32
    assert np.array_equal(result, np.asarray([[480, 540], [1920, 0]], dtype=np.float32))


def test_status_rejects_low_confidence_prediction() -> None:
    prediction = Prediction("병원", 0.75, (("병원", 0.75),))
    assert _status_text(prediction, threshold=0.8) == "UNCERTAIN (0.75)"
    assert _status_text(Prediction("병원", 0.9, (("병원", 0.9),)), 0.8) == "병원 (0.90)"
