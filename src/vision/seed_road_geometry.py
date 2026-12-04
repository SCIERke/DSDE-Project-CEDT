"""Create draft road/curb geometry overlays for selected CCTV cameras.

Coordinates are normalized to [0, 1] and are deliberately marked unverified;
they are starting annotations for human review, not a legal determination.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("100_cameras/cctv_images")
OUT = Path("reports/vision_demo/road_geometry")

# Hand-seeded from representative frames in the same fixed camera views.
# Polygons roughly trace visible carriageway; curb paths mark visible edges.
GEOMETRY = {
    "1028": {
        "road_polygon": [[0.00, 0.53], [0.34, 0.51], [0.53, 0.52], [0.72, 0.59], [1.00, 0.67], [1.00, 1.00], [0.00, 1.00]],
        "curb_lines": [
            {"name": "left_road_edge", "points": [[0.00, 0.54], [0.17, 0.59], [0.33, 0.64]]},
            {"name": "right_road_edge", "points": [[0.62, 0.54], [0.75, 0.63], [0.86, 0.76], [1.00, 0.86]]},
        ],
        "lane_lines": [],
        "note": "Intersection/curved approach; lane markings are not consistently visible in this frame.",
    },
    "36": {
        "road_polygon": [[0.00, 0.41], [1.00, 0.37], [1.00, 1.00], [0.00, 1.00]],
        "curb_lines": [
            {"name": "upper_median_edge", "points": [[0.00, 0.62], [0.18, 0.59], [0.42, 0.60], [0.68, 0.62], [1.00, 0.57]]},
        ],
        "lane_lines": [
            {"name": "visible_dashed_lane_1", "points": [[0.42, 0.64], [0.55, 0.79], [0.61, 1.00]]},
            {"name": "visible_dashed_lane_2", "points": [[0.68, 0.63], [0.77, 0.79], [0.88, 1.00]]},
        ],
        "note": "Complex multi-arm junction under a flyover; this polygon covers only the visible lower carriageway, not every approach.",
    },
    "123": {
        "road_polygon": [[0.00, 0.00], [0.79, 0.00], [0.80, 1.00], [0.00, 1.00]],
        "curb_lines": [
            {"name": "curb_next_to_sidewalk", "points": [[0.79, 0.00], [0.78, 0.35], [0.79, 0.68], [0.80, 1.00]]},
        ],
        "lane_lines": [
            {"name": "visible_lane_divider", "points": [[0.54, 0.00], [0.54, 0.34], [0.55, 0.70], [0.55, 1.00]]},
        ],
        "note": "Elevated oblique view; red-white curb is visible on sidewalk side, but no-parking legal extent needs local verification.",
    },
}


def px(points: list[list[float]], w: int, h: int) -> np.ndarray:
    return np.array([[round(x * w), round(y * h)] for x, y in points], dtype=np.int32)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for camera_id, geom in GEOMETRY.items():
        files = sorted((ROOT / camera_id).glob("*.jpg"))
        # Use the same representative date/time class used in the prior experiment.
        image_path = next((p for p in files if "20260828" in p.name), files[len(files) // 2])
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"Cannot read {image_path}")
        h, w = image.shape[:2]
        config = {
            "camera_id": camera_id,
            "status": "draft_unverified",
            "coordinate_note": "Normalized image coordinates [0,1]. Human review required before use for lane or violation decisions.",
            **geom,
        }
        (OUT / f"camera_{camera_id}_geometry.json").write_text(json.dumps(config, ensure_ascii=False, indent=2))

        overlay = image.copy()
        road = px(geom["road_polygon"], w, h)
        tint = overlay.copy()
        cv2.fillPoly(tint, [road], (0, 210, 255))
        overlay = cv2.addWeighted(tint, 0.13, overlay, 0.87, 0)
        cv2.polylines(overlay, [road], True, (0, 210, 255), 2)
        for item in geom["curb_lines"]:
            pts = px(item["points"], w, h)
            cv2.polylines(overlay, [pts], False, (255, 0, 255), 2)
            for x, y in pts:
                cv2.circle(overlay, (int(x), int(y)), 3, (255, 0, 255), -1)
        for item in geom["lane_lines"]:
            pts = px(item["points"], w, h)
            cv2.polylines(overlay, [pts], False, (255, 180, 0), 2)
            for x, y in pts:
                cv2.circle(overlay, (int(x), int(y)), 3, (255, 180, 0), -1)
        cv2.putText(overlay, f"CAM {camera_id} DRAFT - REVIEW", (5, 17), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 255), 1)
        cv2.imwrite(str(OUT / f"camera_{camera_id}_geometry.jpg"), overlay)
        print(f"{camera_id}: {image_path.name} -> {w}x{h}")


if __name__ == "__main__":
    main()
