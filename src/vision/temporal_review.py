"""Conservative same-location persistence candidates across nearby CCTV frames.

This is a review aid, not a vehicle identity tracker or a parking-violation model.
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path


def frame_timestamp(path: Path) -> datetime | None:
    match = re.search(r"(20\d{6})_(\d{6})", path.name)
    if not match:
        return None
    try:
        return datetime.strptime("".join(match.groups()), "%Y%m%d%H%M%S")
    except ValueError:
        return None


def select_consecutive_frames(paths: list[Path], start_index: int, max_frames: int = 5,
                              max_gap_seconds: int = 1200) -> list[Path]:
    """Take forward frames from one camera, stopping at a large timestamp gap."""
    if max_frames < 1:
        raise ValueError("max_frames must be at least 1")
    if start_index < 0 or start_index >= len(paths):
        raise IndexError("start_index is outside the frame list")
    chosen = [paths[start_index]]
    for path in paths[start_index + 1:start_index + max_frames]:
        previous_time = frame_timestamp(chosen[-1])
        current_time = frame_timestamp(path)
        if previous_time is None or current_time is None:
            break
        gap = (current_time - previous_time).total_seconds()
        if gap <= 0 or gap > max_gap_seconds:
            break
        chosen.append(path)
    return chosen


def _iou(a: list[int] | tuple[int, ...], b: list[int] | tuple[int, ...]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def link_vehicle_detections(frames: list[dict], *, iou_threshold: float = .25,
                            max_gap_seconds: int = 1200, min_elapsed_seconds: int = 600,
                            max_drift_fraction: float = .025) -> list[dict]:
    """Greedily link adjacent-frame boxes and flag repeated same-location candidates.

    Each frame row needs `timestamp`, `width`, `height`, and `detections` where a detection
    has `bbox_xyxy` and `class`. The score is deliberately called persistence candidate:
    IoU matching does not establish that the same physical vehicle remained parked.
    """
    tracks: list[dict] = []
    active: list[dict] = []
    next_id = 1
    previous_time: datetime | None = None

    for frame_index, frame in enumerate(frames):
        raw_time = frame.get("timestamp")
        try:
            current_time = datetime.fromisoformat(raw_time) if raw_time else None
        except (TypeError, ValueError):
            current_time = None
        gap = (current_time - previous_time).total_seconds() if current_time and previous_time else None
        if gap is None or gap <= 0 or gap > max_gap_seconds:
            active = []

        detections = frame.get("detections", [])
        possible = []
        for track in active:
            if track["last_frame_index"] != frame_index - 1:
                continue
            for det_index, det in enumerate(detections):
                if det.get("class") != track["class"]:
                    continue
                score = _iou(track["last_bbox"], det["bbox_xyxy"])
                if score >= iou_threshold:
                    possible.append((score, track, det_index, det))
        possible.sort(key=lambda item: item[0], reverse=True)
        used_tracks, used_detections = set(), set()
        for score, track, det_index, det in possible:
            if track["track_id"] in used_tracks or det_index in used_detections:
                continue
            bbox = det["bbox_xyxy"]
            prev = track["last_bbox"]
            prev_center = ((prev[0] + prev[2]) / 2, (prev[1] + prev[3]) / 2)
            center = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
            diagonal = max(1.0, (frame["width"] ** 2 + frame["height"] ** 2) ** .5)
            drift = ((center[0] - prev_center[0]) ** 2 + (center[1] - prev_center[1]) ** 2) ** .5 / diagonal
            track["observations"].append({"frame_index": frame_index, "timestamp": raw_time,
                                          "bbox_xyxy": bbox, "iou_with_previous": round(score, 4),
                                          "center_drift_fraction": round(drift, 5)})
            track["last_bbox"] = bbox
            track["last_frame_index"] = frame_index
            track["max_step_drift_fraction"] = max(track["max_step_drift_fraction"], drift)
            used_tracks.add(track["track_id"])
            used_detections.add(det_index)
        for det_index, det in enumerate(detections):
            if det_index in used_detections:
                continue
            track = {"track_id": next_id, "class": det.get("class", "unknown"),
                     "last_bbox": det["bbox_xyxy"], "last_frame_index": frame_index,
                     "max_step_drift_fraction": 0.0,
                     "observations": [{"frame_index": frame_index, "timestamp": raw_time,
                                       "bbox_xyxy": det["bbox_xyxy"], "iou_with_previous": None,
                                       "center_drift_fraction": 0.0}]}
            tracks.append(track)
            active.append(track)
            next_id += 1
        active = [track for track in active if track["track_id"] in used_tracks or track["last_frame_index"] == frame_index]
        previous_time = current_time

    output = []
    for track in tracks:
        observations = track["observations"]
        first = observations[0].get("timestamp")
        last = observations[-1].get("timestamp")
        elapsed = None
        try:
            elapsed = (datetime.fromisoformat(last) - datetime.fromisoformat(first)).total_seconds() if first and last else None
        except (TypeError, ValueError):
            pass
        candidate = (len(observations) >= 2 and elapsed is not None and elapsed >= min_elapsed_seconds
                     and track["max_step_drift_fraction"] <= max_drift_fraction)
        output.append({"track_id": track["track_id"], "class": track["class"],
                       "observation_count": len(observations), "first_seen": first, "last_seen": last,
                       "elapsed_seconds": elapsed,
                       "max_step_drift_fraction": round(track["max_step_drift_fraction"], 5),
                       "same_location_persistence_candidate": candidate,
                       "review_note": "IoU-based association only; confirm identity and location manually." if candidate else None,
                       "observations": observations})
    return output
