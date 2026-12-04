"""Dataset-wide image EDA and balanced detector smoke sample for CCTV images."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from vision.analyze import quality_flags
from vision.batch_analyze import run_batch

SUFFIXES = {".jpg", ".jpeg", ".png"}


def scan_dataset(root: Path) -> tuple[list[dict], list[dict]]:
    rows, camera_rows = [], []
    for camera in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted(p for p in camera.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES)
        dims, means, p10s, blur, flags = [], [], [], [], Counter()
        errors = 0
        for path in files:
            image = cv2.imread(str(path))
            if image is None:
                errors += 1
                rows.append({"camera_id": camera.name, "image": str(path), "status": "unreadable"})
                continue
            h, w = image.shape[:2]
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            image_flags = quality_flags(image)
            flags.update(image_flags)
            mean, p10, sharp = float(gray.mean()), float(np.percentile(gray, 10)), float(cv2.Laplacian(gray, cv2.CV_64F).var())
            dims.append((w, h)); means.append(mean); p10s.append(p10); blur.append(sharp)
            rows.append({"camera_id": camera.name, "image": str(path), "status": "ok", "width": w, "height": h,
                         "brightness_mean": round(mean, 2), "brightness_p10": round(p10, 2), "sharpness_laplacian_var": round(sharp, 2),
                         "quality_flags": ";".join(image_flags)})
        camera_rows.append({"camera_id": camera.name, "image_count": len(files), "unreadable_count": errors,
                            "width_modes": ";".join(f"{w}x{h}:{n}" for (w,h),n in Counter(dims).most_common(3)),
                            "brightness_mean_avg": round(float(np.mean(means)),2) if means else None,
                            "brightness_mean_p10": round(float(np.percentile(means,10)),2) if means else None,
                            "brightness_mean_p90": round(float(np.percentile(means,90)),2) if means else None,
                            "low_light_flag_count": flags.get("low_light_review",0),
                            "blur_or_obstruction_flag_count": flags.get("blur_or_obstruction_review",0),
                            "possible_occlusion_or_shadow_flag_count": flags.get("possible_occlusion_or_shadow_review",0),
                            "low_contrast_or_glare_flag_count": flags.get("low_contrast_or_glare_review",0)})
    return rows, camera_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-root", type=Path, default=Path("100_cameras/cctv_images"))
    ap.add_argument("--out", type=Path, default=Path("reports/vision_demo/full_dataset"))
    ap.add_argument("--sample-per-camera", type=int, default=2)
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    rows, camera_rows = scan_dataset(args.input_root)
    write_csv(args.out / "image_quality_eda.csv", rows)
    write_csv(args.out / "camera_eda.csv", camera_rows)
    quality_counts = Counter()
    for row in rows:
        quality_counts.update(filter(None, row.get("quality_flags", "").split(";")))
    summary = {"camera_count": len(camera_rows), "image_count": sum(r["image_count"] for r in camera_rows),
               "readable_images": sum(r["status"] == "ok" for r in rows), "unreadable_images": sum(r["status"] != "ok" for r in rows),
               "image_dimensions": dict(Counter(f"{r['width']}x{r['height']}" for r in rows if r["status"] == "ok")),
               "quality_flag_image_counts": dict(sorted(quality_counts.items())),
               "preprocessing": "raw-frame quality cues only; no lossy image rewriting; gamma/CLAHE probe follows on detector sample",
               "detector_sample_per_camera": args.sample_per_camera}
    (args.out / "eda_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    # Representative detector pass, evenly distributed over every camera folder.
    vision_out = args.out / "detector_sample"
    detector = run_batch(args.input_root, vision_out, Path("models/yolo11n.pt"), None, args.sample_per_camera, .2)
    summary["detector_sample"] = {k: detector[k] for k in ("selected_frames", "processed_frames", "failed_frames", "vehicles_detected", "quality_flag_frame_counts", "model")}
    (args.out / "eda_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    # Contact sheet: one representative annotated frame per camera where available.
    annotated = sorted((vision_out / "frames").glob("*_annotated.jpg"))
    thumbs = []
    for path in annotated:
        im = Image.open(path).convert("RGB"); im.thumbnail((256, 210))
        thumbs.append((path.name, im.copy()))
    cell_w, cell_h, cols = 280, 245, 4
    sheet = Image.new("RGB", (cell_w*cols, cell_h*((len(thumbs)+cols-1)//cols)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (name, im) in enumerate(thumbs):
        x, y = (i%cols)*cell_w, (i//cols)*cell_h
        sheet.paste(im, (x+8,y+25)); draw.text((x+8,y+5),name[:39],fill="black")
    if thumbs: sheet.save(args.out / "detector_contact_sheet.jpg", quality=88)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
