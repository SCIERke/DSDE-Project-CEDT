"""Compare raw, gamma and CLAHE vehicle detections on low-light sample frames."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def gamma_correct(image: np.ndarray, gamma: float = 0.5) -> np.ndarray:
    lut = np.array([min(255, round((i / 255.0) ** gamma * 255)) for i in range(256)], dtype=np.uint8)
    return cv2.LUT(image, lut)


def clahe_correct(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def count(model: YOLO, image: np.ndarray, confidence: float = 0.20) -> int:
    result = model.predict(image, conf=confidence, imgsz=960, verbose=False)[0]
    return sum(int(b.cls.item()) in {2, 3, 5, 7} for b in result.boxes)


def main() -> None:
    base = Path("reports/vision_demo/full_dataset")
    batch = json.loads((base / "detector_sample/batch_summary.json").read_text())
    night = [r for r in batch["frames"] if "low_light_review" in r.get("quality_flags", [])]
    model = YOLO("models/yolo11n.pt")
    rows = []
    for r in night:
        image = cv2.imread(r["image"])
        if image is None:
            rows.append({"camera_id": r["camera_id"], "image": r["image"], "status": "unreadable"})
            continue
        raw = count(model, image)
        gamma = count(model, gamma_correct(image))
        clahe = count(model, clahe_correct(image))
        rows.append({"camera_id": r["camera_id"], "image": r["image"], "status": "ok", "raw_vehicle_count": raw,
                     "gamma_05_vehicle_count": gamma, "clahe_vehicle_count": clahe,
                     "gamma_added_candidates": gamma > raw, "clahe_added_candidates": clahe > raw})
    out = base / "preprocess_comparison.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary = {"frames": len(rows), "processed": sum(r["status"] == "ok" for r in rows),
               "raw_zero_detection_frames": sum(r.get("raw_vehicle_count") == 0 for r in rows),
               "gamma_increased_detection_count_frames": sum(r.get("gamma_added_candidates", False) for r in rows),
               "clahe_increased_detection_count_frames": sum(r.get("clahe_added_candidates", False) for r in rows),
               "confidence": 0.20, "interpretation": "Higher count means added detector candidates, not verified true positives; both methods can add false positives."}
    (base / "preprocess_comparison.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
