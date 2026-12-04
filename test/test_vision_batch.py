from pathlib import Path

import pytest

from vision import batch_analyze
from vision.batch_analyze import select_images


def test_select_images_evenly_spaced_and_deterministic(tmp_path: Path):
    camera = tmp_path / "1028"
    camera.mkdir()
    for name in ["c.jpg", "a.jpg", "b.jpg", "ignore.txt"]:
        (camera / name).touch()

    selected = select_images(tmp_path, ["1028"], 2)

    assert [path.name for _, path in selected] == ["a.jpg", "c.jpg"]


def test_select_images_rejects_zero_sample_size(tmp_path: Path):
    with pytest.raises(ValueError, match="at least 1"):
        select_images(tmp_path, ["1028"], 0)


def test_run_batch_keeps_going_after_unreadable_frame(tmp_path: Path, monkeypatch):
    source = tmp_path / "source"
    camera = source / "1028"
    camera.mkdir(parents=True)
    good = camera / "a.jpg"
    bad = camera / "b.jpg"
    good.touch()
    bad.touch()
    monkeypatch.setattr(batch_analyze, "YOLO", lambda _: object())

    def fake_analyze(path, *_args, **_kwargs):
        if path == bad:
            raise ValueError("Cannot read image")
        return None, None, {
            "detections": [{"class": "car"}],
            "quality_flags": [],
            "manual_calibration_present": False,
            "geometry_status": "missing",
            "preprocessing": "raw",
            "legal_violation_verdict": None,
        }

    monkeypatch.setattr(batch_analyze, "analyze", fake_analyze)
    result = batch_analyze.run_batch(source, tmp_path / "out", tmp_path / "model.pt", ["1028"], 2, .2)

    assert result["processed_frames"] == 1
    assert result["failed_frames"] == 1
    assert result["vehicles_detected"] == 1
    assert result["legal_violation_verdict_available"] is False

