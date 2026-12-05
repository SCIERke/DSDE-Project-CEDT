import json
from pathlib import Path

import pytest

from vision import batch_analyze
from vision.batch_analyze import select_images
from vision.export_annotations import export_dataset
from vision.annotate_camera_geometry import annotate, sample_frames, _connect_lane_segments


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


def test_export_annotations_writes_boxes_and_handles_bad_frame(tmp_path: Path, monkeypatch):
    import cv2
    import numpy as np

    class Scalar:
        def __init__(self, value):
            self.value = value

        def item(self):
            return self.value

    class Box:
        cls = Scalar(2)
        conf = Scalar(0.8)
        xyxy = np.array([[10, 20, 50, 60]])

    class FakeModel:
        def __init__(self, _model_path):
            pass

        def predict(self, images, **_kwargs):
            return [type("Result", (), {"boxes": [Box()]})() for _ in images]

    source = tmp_path / "source" / "1028"
    source.mkdir(parents=True)
    good = source / "frame.jpg"
    assert cv2.imwrite(str(good), np.full((100, 100, 3), 180, dtype=np.uint8))
    (source / "unreadable.jpg").write_bytes(b"bad image")
    monkeypatch.setattr("vision.export_annotations.YOLO", FakeModel)

    output = tmp_path / "annotations.jsonl"
    sample_dir = tmp_path / "samples"
    summary = export_dataset(
        tmp_path / "source", output, tmp_path / "model.pt", batch_size=2,
        samples_dir=sample_dir, render_samples_per_camera=1,
    )

    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert summary["total_frames"] == 2
    assert summary["processed_frames"] == 1
    assert summary["failed_frames"] == 1
    good_record = next(row for row in records if row["status"] == "ok")
    assert good_record["detections"][0]["bbox_normalized_xyxy"] == [0.1, 0.2, 0.5, 0.6]
    assert good_record["legal_violation_verdict"] is None
    assert len(list(sample_dir.glob("*_annotated.jpg"))) == 1


def test_geometry_annotation_is_normalized_and_explicitly_unverified(tmp_path: Path):
    import cv2
    import numpy as np

    folder = tmp_path / "1028"
    folder.mkdir()
    for name in ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]:
        assert cv2.imwrite(str(folder / name), np.full((100, 120, 3), (70, 80, 90), dtype=np.uint8))
    first = sample_frames(folder, 3, 42)
    second = sample_frames(folder, 3, 42)
    assert first == second
    image = cv2.imread(str(first[0]))
    geometry, overlay = annotate(image)
    assert geometry["status"] == "draft_auto_needs_human_review"
    assert geometry["review_required"] is True
    assert geometry["road_mask_coverage"] > 0
    assert overlay.shape == image.shape
    for x, y in geometry["road_polygon"]:
        assert 0 <= x <= 1 and 0 <= y <= 1


def test_lane_fragments_are_joined_and_extended_through_road():
    import numpy as np

    road = np.zeros((200, 120), dtype=np.uint8)
    road[20:181, 30:91] = 1
    lines = _connect_lane_segments([[60, 50, 61, 80], [62, 110, 63, 130]], road)
    assert len(lines) == 1
    assert lines[0]["source_segment_count"] == 2
    assert lines[0]["continuity"] == "merged_and_extended_within_estimated_road_area"
    assert lines[0]["points"][0][1] <= .12
    assert lines[0]["points"][1][1] >= .88

