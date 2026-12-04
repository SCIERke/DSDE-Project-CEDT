"""Export compact vehicle bounding-box annotations for every CCTV still.

The source frames are left untouched. Output is one JSONL record per frame;
annotations are pretrained COCO vehicle detections, not reviewed violation labels.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

try:
    from .analyze import VEHICLE_CLASSES, preprocess_image, quality_flags
except ImportError:  # direct script execution
    from analyze import VEHICLE_CLASSES, preprocess_image, quality_flags

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def chunks(items: list[Path], size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def detections_for(result, image_shape: tuple[int, ...], flags: list[str]) -> list[dict]:
    height, width = image_shape[:2]
    boxes = result.boxes
    detections = []
    if boxes is None:
        return detections
    for box in boxes:
        class_id = int(box.cls.item())
        if class_id not in VEHICLE_CLASSES:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        confidence = float(box.conf.item())
        review_flags = list(flags)
        if confidence < 0.35:
            review_flags.append("low_detection_confidence_review")
        detections.append({
            "class_id": class_id,
            "class": VEHICLE_CLASSES[class_id],
            "bbox_xyxy": [x1, y1, x2, y2],
            "bbox_normalized_xyxy": [round(x1 / width, 6), round(y1 / height, 6), round(x2 / width, 6), round(y2 / height, 6)],
            "confidence": round(confidence, 5),
            "review_flags": review_flags,
        })
    return detections


def annotate_frame(image: np.ndarray, detections: list[dict]) -> np.ndarray:
    annotated = image.copy()
    for det in detections:
        x1, y1, x2, y2 = det["bbox_xyxy"]
        label = f"{det['class']} {det['confidence']:.2f}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(annotated, label, (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1, cv2.LINE_AA)
    return annotated


def export_dataset(
    input_root: Path,
    output_jsonl: Path,
    model_path: Path,
    *,
    confidence: float = 0.2,
    preprocessing: str = "raw",
    batch_size: int = 64,
    imgsz: int = 960,
    device: str | None = None,
    samples_dir: Path | None = None,
    render_samples_per_camera: int = 1,
    resume: bool = False,
) -> dict:
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if not input_root.is_dir():
        raise ValueError(f"Input folder not found: {input_root}")
    camera_dirs = sorted(p for p in input_root.iterdir() if p.is_dir())
    if not camera_dirs:
        raise ValueError(f"No camera folders found under {input_root}")
    paths_by_camera = {
        camera.name: sorted(p for p in camera.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        for camera in camera_dirs
    }
    selected_sample_paths: set[Path] = set()
    if samples_dir and render_samples_per_camera > 0:
        for paths in paths_by_camera.values():
            count = min(render_samples_per_camera, len(paths))
            if count:
                indexes = [round(i * (len(paths) - 1) / max(count - 1, 1)) for i in range(count)]
                selected_sample_paths.update(paths[i] for i in indexes)

    total_frames = sum(map(len, paths_by_camera.values()))
    if total_frames == 0:
        raise ValueError(f"No image frames found under {input_root}")
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if samples_dir:
        samples_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(model_path))
    counts: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    flag_counts: Counter[str] = Counter()
    sample_paths: list[str] = []
    written = 0
    started_at = time.monotonic()
    # Write atomically per frame batch. Existing complete camera records can be
    # retained on resume; incomplete JSONL lines from an interrupted run are ignored.
    partial = output_jsonl.with_suffix(output_jsonl.suffix + ".partial")
    already_done: set[str] = set()
    if resume and partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            try:
                already_done.add(json.loads(line)["image"])
            except (json.JSONDecodeError, KeyError):
                continue
    elif resume and output_jsonl.exists():
        partial.write_bytes(output_jsonl.read_bytes())
        for line in partial.read_text(encoding="utf-8").splitlines():
            try:
                already_done.add(json.loads(line)["image"])
            except (json.JSONDecodeError, KeyError):
                continue
    mode = "a" if resume and partial.exists() else "w"
    if mode == "a":
        # Trim a possible torn line before appending.
        data = partial.read_bytes()
        last_newline = data.rfind(b"\n")
        partial.write_bytes(data[: last_newline + 1] if last_newline >= 0 else b"")
        already_done = set()
        for line in partial.read_text(encoding="utf-8").splitlines():
            try:
                already_done.add(json.loads(line)["image"])
            except (json.JSONDecodeError, KeyError):
                continue
    newly_written = 0
    try:
        with partial.open(mode, encoding="utf-8") as handle:
            for camera_id, paths in paths_by_camera.items():
                pending = [p for p in paths if p.relative_to(input_root).as_posix() not in already_done]
                for path_batch in chunks(pending, batch_size):
                    valid_paths: list[Path] = []
                    source_images: list[np.ndarray] = []
                    for image_path in path_batch:
                        image = cv2.imread(str(image_path))
                        if image is None:
                            record = {
                                "camera_id": camera_id,
                                "image": image_path.relative_to(input_root).as_posix(),
                                "status": "error",
                                "error": "image_decode_failed",
                                "quality_flags": [],
                                "detections": [],
                            }
                            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                            counts["failed_frames"] += 1
                            written += 1
                            newly_written += 1
                            continue
                        valid_paths.append(image_path)
                        source_images.append(image)

                    if not valid_paths:
                        continue
                    inference_images = [preprocess_image(image, preprocessing) for image in source_images]
                    results = model.predict(
                        inference_images,
                        imgsz=imgsz,
                        conf=confidence,
                        verbose=False,
                        **({"device": device} if device else {}),
                    )
                    for image_path, image, result in zip(valid_paths, source_images, results):
                        flags = quality_flags(image)
                        detections = detections_for(result, image.shape, flags)
                        record = {
                            "camera_id": camera_id,
                            "image": image_path.relative_to(input_root).as_posix(),
                            "status": "ok",
                            "width": int(image.shape[1]),
                            "height": int(image.shape[0]),
                            "preprocessing": preprocessing,
                            "quality_flags": flags,
                            "detections": detections,
                            "legal_violation_verdict": None,
                        }
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                        counts["processed_frames"] += 1
                        counts["detections"] += len(detections)
                        for flag in flags:
                            flag_counts[flag] += 1
                        for det in detections:
                            class_counts[det["class"]] += 1
                        if image_path in selected_sample_paths and samples_dir:
                            sample_out = samples_dir / f"camera_{camera_id}_{image_path.stem}_annotated.jpg"
                            cv2.imwrite(str(sample_out), annotate_frame(image, detections))
                            sample_paths.append(sample_out.as_posix())
                        written += 1
                        newly_written += 1
                    if newly_written and newly_written % 1024 == 0:
                        handle.flush()
                        print(json.dumps({
                            "progress_frames": written,
                            "total_frames": total_frames,
                            "elapsed_seconds": round(time.monotonic() - started_at, 1),
                        }), flush=True)
        # Summary counters on resume are derived from the complete final file below.
        records = [json.loads(line) for line in partial.read_text(encoding="utf-8").splitlines() if line.strip()]
        counts.clear()
        class_counts.clear()
        flag_counts.clear()
        for record in records:
            counts["processed_frames" if record.get("status") == "ok" else "failed_frames"] += 1
            counts["detections"] += len(record.get("detections", []))
            for flag in record.get("quality_flags", []):
                flag_counts[flag] += 1
            for det in record.get("detections", []):
                class_counts[det["class"]] += 1
        written = len(records)
        partial.replace(output_jsonl)
    except Exception:
        # Keep complete records so a later --resume run can continue safely.
        raise

    return {
        "input_root": input_root.as_posix(),
        "model": "YOLO11n pretrained on COCO; vehicle detection only",
        "confidence_threshold": confidence,
        "preprocessing": preprocessing,
        "imgsz": imgsz,
        "batch_size": batch_size,
        "total_frames": total_frames,
        "written_records": written,
        "processed_frames": counts["processed_frames"],
        "failed_frames": counts["failed_frames"],
        "vehicle_detections": counts["detections"],
        "class_counts": dict(sorted(class_counts.items())),
        "quality_flag_frame_counts": dict(sorted(flag_counts.items())),
        "annotation_file": output_jsonl.as_posix(),
        "sample_annotated_images": sample_paths,
        "legal_violation_verdict_available": False,
        "limitations": "Bounding boxes are pretrained-model proposals. No human-reviewed vehicle or violation labels, verified camera geometry, or legal verdicts are provided.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Output JSONL annotations file")
    parser.add_argument("--model", type=Path, default=Path("models/yolo11n.pt"))
    parser.add_argument("--confidence", type=float, default=0.2)
    parser.add_argument("--preprocessing", choices=["raw", "gamma", "clahe"], default="raw")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--device", help="Ultralytics device, e.g. mps, cpu, 0; default auto")
    parser.add_argument("--samples-dir", type=Path, help="Optional folder for selected annotated review images")
    parser.add_argument("--render-samples-per-camera", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="Continue from an existing .partial or output JSONL file")
    args = parser.parse_args()
    summary = export_dataset(
        args.input_root,
        args.out,
        args.model,
        confidence=args.confidence,
        preprocessing=args.preprocessing,
        batch_size=args.batch_size,
        imgsz=args.imgsz,
        device=args.device,
        samples_dir=args.samples_dir,
        render_samples_per_camera=args.render_samples_per_camera,
        resume=args.resume,
    )
    summary_path = args.out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("total_frames", "processed_frames", "failed_frames", "vehicle_detections", "class_counts", "annotation_file")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
