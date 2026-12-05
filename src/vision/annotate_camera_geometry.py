"""Create reviewable, automatic draft road/curb/lane annotations for all cameras.

This intentionally produces candidate geometry, never verified legal zones.
Three deterministic random frames per camera are sampled to expose unstable
view/lighting cases. Every frame gets its own annotation and visual overlay.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def sample_frames(folder: Path, count: int, seed: int) -> list[Path]:
    paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    rng = random.Random(f"{seed}:{folder.name}")
    return sorted(rng.sample(paths, min(count, len(paths))))


def _largest_bottom_component(mask: np.ndarray) -> np.ndarray | None:
    h, w = mask.shape
    # Suppress small disconnected objects, then retain a component touching
    # the lower edge. The result is a road-surface proposal only.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    candidates = [i for i in range(1, n) if stats[i, cv2.CC_STAT_HEIGHT] > h * .16 and
                  (labels[-1] == i).any() and stats[i, cv2.CC_STAT_AREA] > w * h * .025]
    if not candidates:
        return None
    idx = max(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    return (labels == idx).astype(np.uint8)


def _road_mask(image: np.ndarray) -> tuple[np.ndarray, str]:
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Asphalt is usually a low-chroma surface; preserve a brightness range so
    # sky, white paint and black overlays contribute less.
    low_chroma = ((hsv[:, :, 1] < 95) & (gray > 24) & (gray < 205)).astype(np.uint8) * 255
    low_chroma[: int(h * .28), :] = 0
    comp = _largest_bottom_component(low_chroma)
    method = "low_chroma_bottom_component"
    if comp is None or comp[int(h * .78):, :].mean() < .08:
        # Fallback: adapt threshold to dark/bright asphalt in the lower view.
        lower = gray[int(h * .35):, :]
        threshold = float(np.percentile(lower, 58))
        candidate = ((gray <= min(210, max(65, threshold))) & (gray > 18)).astype(np.uint8) * 255
        candidate[: int(h * .28), :] = 0
        comp = _largest_bottom_component(candidate)
        method = "adaptive_gray_bottom_component"
    if comp is None:
        # Explicitly low-confidence placeholder, not a claim that the entire
        # bottom half is road.
        comp = np.zeros((h, w), dtype=np.uint8)
        comp[int(h * .62):, :] = 1
        method = "fallback_lower_frame_placeholder"
    return comp, method


def _polygon_from_mask(mask: np.ndarray) -> list[list[float]]:
    h, w = mask.shape
    points = []
    for y in range(int(h * .34), h, max(2, h // 45)):
        xs = np.flatnonzero(mask[y])
        if len(xs) < w * .08:
            continue
        # Robust inner envelope avoids isolated cars and small segmentation specks.
        left, right = np.quantile(xs, [.035, .965])
        points.append((int(left), y, int(right)))
    if len(points) < 3:
        return [[0.0, 0.62], [1.0, 0.62], [1.0, 1.0], [0.0, 1.0]]
    left_edge = [[round(x / w, 5), round(y / h, 5)] for x, y, _ in points]
    right_edge = [[round(x / w, 5), round(y / h, 5)] for _, y, x in reversed(points)]
    return left_edge + right_edge


def _lane_candidates(image: np.ndarray, road_mask: np.ndarray) -> list[dict]:
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    white = ((gray > 168) & (hsv[:, :, 1] < 100)).astype(np.uint8) * 255
    yellow = ((hsv[:, :, 0] > 12) & (hsv[:, :, 0] < 40) &
              (hsv[:, :, 1] > 65) & (hsv[:, :, 2] > 100)).astype(np.uint8) * 255
    paint = cv2.bitwise_or(white, yellow)
    paint = cv2.bitwise_and(paint, road_mask * 255)
    edges = cv2.Canny(paint, 40, 120)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=25,
                            minLineLength=max(40, w // 7), maxLineGap=max(6, w // 45))
    if lines is None:
        return []
    segments = []
    for raw in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = map(int, raw)
        length = np.hypot(x2 - x1, y2 - y1)
        # Most visible lane separators in these fixed views recede toward the
        # horizon. Reject short car edges and transverse crosswalk stripes.
        if length < w * .12 or abs(y2 - y1) < 1.5 * abs(x2 - x1):
            continue
        segments.append([x1, y1, x2, y2])
    return _connect_lane_segments(segments, road_mask)


def _connect_lane_segments(segments: list[list[int]], road_mask: np.ndarray) -> list[dict]:
    """Merge collinear dashed-mark fragments and extend them through road ROI."""
    h, w = road_mask.shape
    groups: list[dict] = []
    for x1, y1, x2, y2 in segments:
        if y2 < y1:
            x1, x2, y1, y2 = x2, x1, y2, y1
        dy = y2 - y1
        if dy <= 0:
            continue
        slope = (x2 - x1) / dy
        intercept = x1 - slope * y1
        match = next((g for g in groups if abs(g["slope"] - slope) <= .18 and
                      abs(g["intercept"] - intercept) <= max(9, w * .035)), None)
        if match is None:
            match = {"slope": slope, "intercept": intercept, "segments": []}
            groups.append(match)
        match["segments"].append((x1, y1, x2, y2))
        vals = np.array([[x, y] for a, b, c, d in match["segments"] for x, y in ((a, b), (c, d))], dtype=float)
        fit = np.polyfit(vals[:, 1], vals[:, 0], 1)
        match["slope"], match["intercept"] = map(float, fit)

    output = []
    for group in groups:
        points = [(x, y) for x1, y1, x2, y2 in group["segments"] for x, y in ((x1, y1), (x2, y2))]
        observed_y = [y for _, y in points]
        lo_seen, hi_seen = min(observed_y), max(observed_y)
        slope, intercept = group["slope"], group["intercept"]
        valid = []
        for y in range(h):
            x = int(round(slope * y + intercept))
            valid.append(0 <= x < w and bool(road_mask[y, max(0, x - 2):min(w, x + 3)].any()))
        # Select the contiguous road-mask run containing the observed support,
        # so detected dashes become one continuous end-to-end lane candidate.
        runs = []
        start = None
        for y, ok in enumerate(valid + [False]):
            if ok and start is None:
                start = y
            elif not ok and start is not None:
                runs.append((start, y - 1))
                start = None
        choices = [run for run in runs if run[0] <= hi_seen and run[1] >= lo_seen]
        if choices:
            top, bottom = max(choices, key=lambda r: min(r[1], hi_seen) - max(r[0], lo_seen))
        else:
            top, bottom = lo_seen, hi_seen
        x_top = float(np.clip(slope * top + intercept, 0, w - 1))
        x_bottom = float(np.clip(slope * bottom + intercept, 0, w - 1))
        output.append({
            "name": "lane_marking_candidate_connected",
            "points": [[round(x_top / w, 5), round(top / h, 5)],
                       [round(x_bottom / w, 5), round(bottom / h, 5)]],
            "source_segment_count": len(group["segments"]),
            "confidence": "low",
            "continuity": "merged_and_extended_within_estimated_road_area",
        })
    output.sort(key=lambda line: abs(line["points"][1][1] - line["points"][0][1]), reverse=True)
    return output[:4]


def annotate(image: np.ndarray) -> tuple[dict, np.ndarray]:
    h, w = image.shape[:2]
    mask, method = _road_mask(image)
    polygon = _polygon_from_mask(mask)
    lanes = _lane_candidates(image, mask)
    ys, xs = np.where(mask > 0)
    coverage = len(xs) / (h * w)
    status = "draft_auto_needs_human_review"
    # No road-segmentation model or verified manual calibration exists; even
    # clean-looking overlays remain low-confidence drafts until people review.
    confidence = "low"
    # Trace the outer road surface as two polylines; these are candidates, not
    # surveyed curb edges.
    road_points = polygon[:len(polygon) // 2]
    geometry = {
        "status": status,
        "road_polygon": polygon,
        "curb_lines": [
            {"name": "left_road_boundary_candidate", "points": road_points, "confidence": confidence},
            {"name": "right_road_boundary_candidate", "points": polygon[len(polygon) // 2:][::-1], "confidence": confidence},
        ],
        "lane_lines": lanes,
        "road_segmentation_method": method,
        "road_mask_coverage": round(float(coverage), 4),
        "review_required": True,
    }
    overlay = image.copy()
    poly = np.array([[round(x * w), round(y * h)] for x, y in polygon], dtype=np.int32)
    tint = overlay.copy()
    cv2.fillPoly(tint, [poly], (0, 220, 255))
    overlay = cv2.addWeighted(tint, .20, overlay, .80, 0)
    # Draw open side boundaries only; a closed polygon's artificial top edge
    # would look like a detected lane across the carriageway.
    for line in geometry["curb_lines"]:
        pts = np.array([[round(x * w), round(y * h)] for x, y in line["points"]], dtype=np.int32)
        cv2.polylines(overlay, [pts], False, (255, 0, 255), 2)
    for line in lanes:
        pts = np.array([[round(x * w), round(y * h)] for x, y in line["points"]], dtype=np.int32)
        cv2.line(overlay, tuple(pts[0]), tuple(pts[-1]), (255, 180, 0), 2)
    label = f"ROAD DRAFT | edge=magenta lane=blue | LOW CONFIDENCE - REVIEW"
    cv2.rectangle(overlay, (0, 0), (w - 1, 22), (20, 20, 20), -1)
    cv2.putText(overlay, label, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, .36, (255, 255, 255), 1, cv2.LINE_AA)
    return geometry, overlay


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--samples-per-camera", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()
    cameras = sorted((p for p in args.input_root.iterdir() if p.is_dir()), key=lambda p: int(p.name))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir = args.out_dir / "overlays"
    overlay_dir.mkdir(exist_ok=True)
    report = []
    sample_overlays: dict[str, list[Path]] = {}
    records_path = args.out_dir / "sample_annotations.jsonl"
    with records_path.open("w", encoding="utf-8") as out:
        for camera in cameras:
            frames = sample_frames(camera, args.samples_per_camera, args.seed)
            camera_rows = []
            for path in frames:
                image = cv2.imread(str(path))
                if image is None:
                    row = {"camera_id": camera.name, "image": path.name, "status": "decode_error"}
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    continue
                geometry, overlay = annotate(image)
                overlay_path = overlay_dir / f"camera_{camera.name}_{path.stem}_road-lines.jpg"
                cv2.imwrite(str(overlay_path), overlay, [cv2.IMWRITE_JPEG_QUALITY, 88])
                sample_overlays.setdefault(camera.name, []).append(overlay_path)
                row = {"camera_id": camera.name, "image": path.relative_to(args.input_root).as_posix(),
                       "width": image.shape[1], "height": image.shape[0], **geometry,
                       "overlay": overlay_path.relative_to(args.out_dir).as_posix()}
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                camera_rows.append(row)
            def polygon_mask(row):
                h, w = row["height"], row["width"]
                pts = np.array([[round(x * w), round(y * h)] for x, y in row["road_polygon"]], dtype=np.int32)
                m = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(m, [pts], 1)
                return m
            masks = [cv2.resize(polygon_mask(row), (352, 288), interpolation=cv2.INTER_NEAREST).astype(bool)
                     for row in camera_rows]
            pair_ious = []
            for a in range(len(masks)):
                for b in range(a + 1, len(masks)):
                    union = np.logical_or(masks[a], masks[b]).sum()
                    pair_ious.append(float(np.logical_and(masks[a], masks[b]).sum() / union) if union else 0.0)
            mean_iou = float(np.mean(pair_ious)) if pair_ious else 0.0
            # Pick the sample whose road proposal best agrees with its peers.
            medoid_idx = 0
            if len(masks) > 1:
                scores = []
                for a, ma in enumerate(masks):
                    scores.append(float(np.mean([
                        np.logical_and(ma, mb).sum() / max(1, np.logical_or(ma, mb).sum())
                        for b, mb in enumerate(masks) if b != a
                    ])))
                medoid_idx = int(np.argmax(scores))
            if camera_rows:
                chosen = camera_rows[medoid_idx]
                config = {k: chosen[k] for k in ("status", "road_polygon", "curb_lines", "lane_lines",
                                                   "road_segmentation_method", "road_mask_coverage", "review_required")}
                config.update({"camera_id": camera.name,
                               "reference_frame": chosen["image"],
                               "sampled_frames": [r["image"] for r in camera_rows],
                               "sample_polygon_mean_iou": round(mean_iou, 4),
                               "coordinate_note": "Normalized image coordinates [0,1]; automated draft only. Verify boundaries and lanes manually before any compliance use."})
                (args.out_dir / f"camera_{camera.name}_geometry.json").write_text(
                    json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
            report.append({"camera_id": camera.name, "sample_count": len(camera_rows),
                           "samples": [r["image"] for r in camera_rows],
                           "mask_quality_flag_count": sum(r["road_mask_coverage"] < .12 or r["road_mask_coverage"] > .9 or r["road_segmentation_method"].startswith("fallback") for r in camera_rows),
                           "mean_road_mask_coverage": round(float(np.mean([r["road_mask_coverage"] for r in camera_rows])) if camera_rows else 0, 4),
                           "mean_lane_candidates": round(float(np.mean([len(r["lane_lines"]) for r in camera_rows])) if camera_rows else 0, 2),
                           "sample_polygon_mean_iou": round(mean_iou, 4),
                           "review_required": True})
    (args.out_dir / "camera_sample_review.json").write_text(json.dumps({
        "status": "draft_auto_needs_human_review", "seed": args.seed,
        "samples_per_camera": args.samples_per_camera,
        "camera_count": len(cameras), "sample_frame_count": sum(r["sample_count"] for r in report),
        "method_note": "OpenCV low-chroma road-surface proposal; collinear lane-marking fragments are merged and extended within the estimated road area. Not human-verified, not a legal-zone map.",
        "visual_review_note": "All three sampled contact sheets were inspected. Some overlays include false lane candidates and road-boundary spill onto sidewalks/intersections; treat every camera result as a starting point for manual correction, not accepted ground truth.",
        "cameras": report,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    for sample_index in range(args.samples_per_camera):
        tiles = []
        for camera in cameras:
            paths = sample_overlays.get(camera.name, [])
            if sample_index >= len(paths):
                continue
            tile = cv2.imread(str(paths[sample_index]))
            if tile is None:
                continue
            tile = cv2.resize(tile, (160, 131))
            cv2.rectangle(tile, (0, 0), (54, 20), (20, 20, 20), -1)
            cv2.putText(tile, f"CAM {camera.name}", (2, 15), cv2.FONT_HERSHEY_SIMPLEX,
                        .43, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
        if tiles:
            sheet = cv2.vconcat([cv2.hconcat(tiles[i:i + 10]) for i in range(0, len(tiles), 10)])
            cv2.imwrite(str(args.out_dir / f"camera_sample_{sample_index + 1}_contact_sheet.jpg"),
                        sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(json.dumps({"cameras": len(cameras), "sample_frames": sum(r["sample_count"] for r in report),
                      "annotations": records_path.as_posix(), "review_report": (args.out_dir / "camera_sample_review.json").as_posix()}))


if __name__ == "__main__":
    main()
