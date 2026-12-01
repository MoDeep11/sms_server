"""RTMW mapping, person continuity and independent utterance state regressions."""
import numpy as np
import pytest

from cv_pipeline.rtmw_extractor import rtmw_to_canonical, RtmwStreamExtractor
from cv_pipeline.observation_quality import observation_quality


def test_anatomical_hands_face_shoulders_midpoint_and_pixel_bounds():
    points=np.column_stack([np.arange(133)+10,np.arange(133)+20]).astype(np.float32)
    scores=np.ones(133,np.float32)
    xy,mask,confidence=rtmw_to_canonical(points,scores,(400,500,3))
    np.testing.assert_array_equal(xy[:21],points[91:112])
    np.testing.assert_array_equal(xy[21:42],points[112:133])
    np.testing.assert_array_equal(xy[62:64],points[[5,6]])
    np.testing.assert_array_equal(xy[73],points[[5,6]].mean(0))
    points[91]=[-1,20];scores[112]=np.nan
    xy,mask,confidence=rtmw_to_canonical(points,scores,(400,500,3))
    assert mask[0]==mask[21]==0 and not xy[0].any() and confidence[21]==0
    with pytest.raises(ValueError):rtmw_to_canonical(points[:132],scores,(400,500,3))


def test_person_identity_is_iou_based_and_not_shared_between_utterances():
    a,b=RtmwStreamExtractor(object()),RtmwStreamExtractor(object())
    first=np.array([[10,10,100,100],[200,20,240,60]],np.float32)
    np.testing.assert_array_equal(a._select_box(first),first[0])
    # A new larger bystander must not steal a previously acquired signer.
    later=np.array([[12,12,102,102],[200,20,500,400]],np.float32)
    np.testing.assert_array_equal(a._select_box(later),later[0])
    np.testing.assert_array_equal(b._select_box(later),later[1])
    for _ in range(31):assert a._select_box(np.empty((0,4))) is None
    assert a.previous_box is None and b.previous_box is not None
    a.close()
    with pytest.raises(RuntimeError):a.process(np.zeros((10,10,3),np.uint8))


def test_low_overlap_does_not_immediately_switch_people():
    a=RtmwStreamExtractor(object());a._select_box([[0,0,100,100]])
    assert a._select_box([[200,200,300,300]]) is None
    assert a.previous_box is not None


def test_score_quality_preserves_detector_scores_and_observation_masks():
    scores=np.ones((3,74),np.float32)*.4;masks=np.ones_like(scores)
    masks[1,:37]=0;scores[2]=2
    np.testing.assert_allclose(observation_quality(scores,masks),[.4,.2,1.],atol=1e-7)
    scores[0,0]=np.nan
    with pytest.raises(ValueError):observation_quality(scores,masks)
