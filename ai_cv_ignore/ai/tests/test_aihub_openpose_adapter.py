import json
from pathlib import Path

import numpy as np
import pytest

from cv_pipeline.aihub_openpose_adapter import (
    crop_frame_bounds,
    frame_index,
    parse_frame_document,
)
from cv_pipeline.build_manifest import canonical_sample_id


FIXTURE = Path(__file__).parent / "fixtures" / "aihub_frame_object.json"


def test_real_schema_object_and_confidence_are_parsed_separately() -> None:
    document = json.loads(FIXTURE.read_text(encoding="utf-8"))
    person = document["people"]
    assert len(person["face_keypoints_2d"]) == 70 * 3
    assert len(person["pose_keypoints_2d"]) == 25 * 3
    assert len(person["hand_left_keypoints_2d"]) == 21 * 3
    assert len(person["hand_right_keypoints_2d"]) == 21 * 3
    assert len(person["face_keypoints_3d"]) == 70 * 4

    xy, confidence, mask = parse_frame_document(document, confidence_threshold=0.05)
    assert xy.shape == (74, 2)
    assert confidence.shape == mask.shape == (74,)
    assert confidence[0] == pytest.approx(0.01)
    assert mask[0] == 0
    assert np.array_equal(xy[0], np.zeros(2))
    assert xy[1, 0] == pytest.approx(301.0)


def test_people_list_and_empty_people_are_supported() -> None:
    document = json.loads(FIXTURE.read_text(encoding="utf-8"))
    xy_object, _, _ = parse_frame_document(document)
    xy_list, _, _ = parse_frame_document({"people": [document["people"]]})
    assert np.array_equal(xy_object, xy_list)
    xy_empty, confidence_empty, mask_empty = parse_frame_document({"people": []})
    assert not xy_empty.any()
    assert not confidence_empty.any()
    assert not mask_empty.any()


def test_numeric_frame_sort_key() -> None:
    paths = [Path("clip_000000000010_keypoints.json"), Path("clip_000000000002_keypoints.json")]
    assert sorted(paths, key=frame_index)[0].name.endswith("002_keypoints.json")


def test_crop_uses_floor_ceil_and_context() -> None:
    assert crop_frame_bounds(100, 1.01, 2.01, fps=30, context_frames=4) == (26, 65)


def test_crop_aligns_to_actual_frame_count_when_release_fps_is_inconsistent() -> None:
    assert crop_frame_bounds(37, 1.701, 2.417, fps=30, context_frames=4, duration_sec=3.7) == (13, 29)


def test_real10_malformed_name_is_normalized_semantically() -> None:
    assert canonical_sample_id("NIA_SL_WORD1536_REAL10_U_D.mp4") == "NIA_SL_WORD1536_REAL10_D"
    assert canonical_sample_id("NIA_SL_WORD1536_REAL10_U_U_morpheme.json") == "NIA_SL_WORD1536_REAL10_U"
