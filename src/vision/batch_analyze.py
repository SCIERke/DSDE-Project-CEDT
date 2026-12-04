"""Run the CCTV vehicle detector over a deterministic, bounded image sample."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

try:  # Package import for tests.
    from .analyze import analyze
except ImportError:  # Direct script execution from this directory.
    from analyze import analyze

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def select_images(root: Path, camera_ids: list[str] | None, sample_per_camera: int) -> list[tuple[str, Path]]:
    """Select evenly spaced files from each camera's sorted file list."""
    if sample_per_camera < 1:
        raise ValueError("sample_per_camera must be at least 1")
    cameras = camera_ids or sorted(p.name for p in root.iterdir() if p.is_dir())
    selected: list[tuple[str, Path]] = []
    for camera_id in cameras:
        folder = root / camera_id
        if not folder.is_dir():
            continue
        files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        if not files:
            continue
        count = min(sample_per_camera, len(files))
        indexes = [round(i * (len(files) - 1) / max(count - 1, 1)) for i in range(count)]
        selected.extend((camera_id, files[i]) for i in indexes)
    return selected


def run_batch(root: Path, out_dir: Path, model_path: Path, camera_ids: list[str] | None, sample_per_camera: int, confidence: float,
              preprocessing: str = "raw", config_dir: Path | None = None) -> dict:
    selected = select_images(root, camera_ids, sample_per_camera)
    if not selected:
        raise ValueError(f"No images found under {root}")
    detector = YOLO(str(model_path))  # Load once; reuse for every image.
    rows = []
    frame_dir = out_dir / "frames"
    for camera_id, image_path in selected:
        try:
            config_path = (config_dir / f"camera_{camera_id}_geometry.json") if config_dir else None
            _, _, result = analyze(image_path, model_path, config_path, frame_dir, confidence, model=detector, preprocessing=preprocessing)
            rows.append({
                "camera_id": camera_id,
                "image": str(image_path),
                "status": "ok",
                "vehicle_count": len(result["detections"]),
                "quality_flags": result["quality_flags"],
                "calibration_present": result["manual_calibration_present"],
                "geometry_status": result["geometry_status"],
                "preprocessing": result["preprocessing"],
                "legal_violation_verdict": result["legal_violation_verdict"],
            })
        except Exception as exc:  # One bad frame should not abort the bounded batch.
            rows.append({"camera_id": camera_id, "image": str(image_path), "status": "error", "error": f"{type(exc).__name__}: {exc}", "vehicle_count": None, "quality_flags": [], "calibration_present": False, "geometry_status": "missing", "preprocessing": preprocessing, "legal_violation_verdict": None})

    flags = Counter(flag for row in rows for flag in row.get("quality_flags", []))
    summary = {
        "input_root": str(root),
        "selection": "sorted image paths, evenly spaced within each requested camera folder",
        "requested_camera_ids": camera_ids,
        "sample_per_camera": sample_per_camera,
        "selected_frames": len(selected),
        "processed_frames": sum(row["status"] == "ok" for row in rows),
        "failed_frames": sum(row["status"] == "error" for row in rows),
        "vehicles_detected": sum(row["vehicle_count"] or 0 for row in rows if row["status"] == "ok"),
        "quality_flag_frame_counts": dict(sorted(flags.items())),
        "calibration_present": False,
        "legal_violation_verdict_available": False,
        "model": "YOLO11n pretrained on COCO; vehicle detection only",
        "preprocessing": preprocessing,
        "config_dir": str(config_dir) if config_dir else None,
        "frames": rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "batch_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    with (out_dir / "batch_summary.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["camera_id", "image", "status", "vehicle_count", "quality_flags", "calibration_present", "geometry_status", "preprocessing", "legal_violation_verdict", "error"])
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "quality_flags": ";".join(row.get("quality_flags", []))})
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True, help="Folder containing one subfolder per camera")
    parser.add_argument("--camera-id", action="append", dest="camera_ids", help="Camera folder to sample; repeatable (default: all folders)")
    parser.add_argument("--sample-per-camera", type=int, default=3)
    parser.add_argument("--model", type=Path, default=Path("models/yolo11n.pt"))
    parser.add_argument("--out", type=Path, default=Path("output/cctv_batch"))
    parser.add_argument("--confidence", type=float, default=.2)
    parser.add_argument("--preprocessing", choices=["raw", "gamma", "clahe"], default="raw")
    parser.add_argument("--config-dir", type=Path, help="Optional folder with camera_<id>_geometry.json configs")
    args = parser.parse_args()
    result = run_batch(args.input_root, args.out, args.model, args.camera_ids, args.sample_per_camera, args.confidence, args.preprocessing, args.config_dir)
    print(json.dumps({k: result[k] for k in ("selected_frames", "processed_frames", "failed_frames", "vehicles_detected", "quality_flag_frame_counts")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
