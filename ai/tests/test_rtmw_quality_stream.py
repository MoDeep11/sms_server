"""Score buffers use the same capture indices as features and are cleaned up."""
from types import SimpleNamespace
import numpy as np
import pytest
pytest.importorskip('torch')  # CV-only dependency; keep the LLM/STT/TTS test env usable.
from cv_pipeline.stream_session import StreamManager
from cv_pipeline.observation_quality import observation_quality
from cv_pipeline.stream_session import Utterance
from cv_pipeline.proto.cv.v1 import cv_service_pb2 as pb


def test_snapshot_aligns_quality_to_exact_feature_samples():
    manager=StreamManager(object())
    try:
        xy=np.zeros((5,74,2),np.float32);xy[:,62]=[100,200];xy[:,63]=[200,200]
        mask=np.ones((5,74),np.float32)
        scores=np.repeat(np.arange(1,6,dtype=np.float32)[:,None]/10,74,axis=1)
        state=SimpleNamespace(started_ns=0,times=[round(i*1e9/15) for i in range(5)],
                              xy=list(xy),masks=list(mask),scores=list(scores))
        features,quality=manager._snapshot(state,with_quality=True)
        assert features.shape==(5,465)
        np.testing.assert_allclose(quality,observation_quality(scores,mask))
        state.scores=[None]*5
        assert manager._snapshot(state,with_quality=True)[1] is None
        state.scores=[None,*list(scores)[1:]]
        with pytest.raises(ValueError,match='Mixed'):manager._snapshot(state,with_quality=True)
    finally:manager.close()


def test_cancel_cleanup_releases_score_buffer_together_with_coordinates():
    state=Utterance('u',640,480,False,'emergency')
    state.state=pb.CANCELLED;state.xy=[np.zeros((74,2))];state.masks=[np.ones(74)]
    state.scores=[np.ones(74)];state.times=[0]
    StreamManager._cleanup(state)
    assert not state.scores and not state.xy and not state.masks and not state.times
