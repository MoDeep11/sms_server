"""MP4 selection must follow the frozen training rows and preserve existing files."""
import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "data_tools/select_real01_sentence_videos.py"
spec = importlib.util.spec_from_file_location("sentence_video_selection", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def selection(tmp_path):
    manifest = tmp_path / "sentences.jsonl"
    rows = []
    for number, signer, angle, split in [(5, "REAL01", "F", "train"), (6, "REAL01", "F", "train"),
                                         (7, "REAL01", "L", "train"), (8, "REAL02", "F", "train"),
                                         (9, "REAL01", "F", "val")]:
        rows.append({"sample_id": f"NIA_SL_SEN{number:04d}_{signer}_{angle}", "sentence_id": f"SEN{number:04d}",
                     "signer_id": signer, "angle": angle, "split": split, "glosses": ["여기"], "duration_sec": 1.0})
    manifest.write_text("\n".join(json.dumps(x) for x in rows))
    return module.make_selection(manifest)


def test_only_manifest_training_front_videos_are_extracted(tmp_path):
    plan = selection(tmp_path)
    assert plan["count"] == 2
    archive = tmp_path / "source.zip"
    with ZipFile(archive, "w") as handle:
        for name in ["NIA_SL_SEN0005_REAL01_F", "NIA_SL_SEN0006_REAL01_F", "NIA_SL_SEN0007_REAL01_L", "NIA_SL_SEN9999_REAL01_F"]:
            handle.writestr("nested/" + name + ".mp4", b"original bytes")
    output = tmp_path / "selected/F"
    result = module.extract(plan, [archive], output)
    assert result["status"] == "completed" and result["extracted"] == 2
    assert sorted(p.name for p in output.iterdir()) == ["NIA_SL_SEN0005_REAL01_F.mp4", "NIA_SL_SEN0006_REAL01_F.mp4"]
    assert module.extract(plan, [archive], output)["extracted"] == 2


def test_missing_archive_partition_is_explicit(tmp_path):
    archive = tmp_path / "source.zip"
    with ZipFile(archive, "w") as handle:
        handle.writestr("NIA_SL_SEN0005_REAL01_F.mp4", b"original")
    result = module.extract(selection(tmp_path), [archive], tmp_path / "selected/F")
    assert result["status"] == "missing_source_videos"
    assert result["missing_sample_ids"] == ["NIA_SL_SEN0006_REAL01_F"]


def test_existing_different_video_is_not_overwritten(tmp_path):
    archive = tmp_path / "source.zip"
    with ZipFile(archive, "w") as handle:
        handle.writestr("NIA_SL_SEN0005_REAL01_F.mp4", b"original")
    output = tmp_path / "selected/F"
    output.mkdir(parents=True)
    existing = output / "NIA_SL_SEN0005_REAL01_F.mp4"
    existing.write_bytes(b"user video")
    with pytest.raises(FileExistsError):
        module.extract(selection(tmp_path), [archive], output)
    assert existing.read_bytes() == b"user video"
