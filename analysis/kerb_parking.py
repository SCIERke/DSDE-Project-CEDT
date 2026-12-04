"""Red-white kerb (ขาวแดง) parking candidates from CV detections.

Inputs (formats written by src/vision/analyze.py on the vision branch):
  --detections DIR   *_detections.json, one per image: width, height, quality_flags,
                     detections[{class, bbox_xyxy, confidence, ...}]. Searched recursively.
  --geometry DIR     camera_<id>_geometry.json, coordinates normalised to [0, 1]:
                       curb_lines        [{name, points}]   kerb / road edge polylines
                       restricted_zones  [{name, polygon}]  no-parking areas (red-white kerb)
                     A kerb line counts as red-white when its name contains "red_white" or
                     "red-white"; every edge of a restricted polygon also counts as red-white.
                     Other kerb lines are kept as "plain" kerbs, a control group.

Per vehicle box:
  kerb_dist_px    shortest distance from the box's bottom edge (wheel line) to the kerb line;
                  0 when they cross.
  kerb_dist_cw    kerb_dist_px / box width ("car widths"). Corrects for perspective: a far car
                  is small in pixels, so is its distance. x ~1.8 m for a car is a rough metre value.
  in_zone         bottom-centre point inside a restricted polygon.
  streak          number of consecutive frames (gap <= --max-gap-min) the same vehicle stays put
                  (IoU >= --iou with a box of the previous frame). Proxy for parked vs passing.

A candidate is a box near a red-white kerb (kerb_dist_cw <= threshold, or in_zone) that stays
put for >= --min-streak frames. With no --threshold the threshold is chosen from the data
(2-component Gaussian mixture on log distance, see choose_threshold).

Cleaning: duplicate boxes of one vehicle (IoU >= 0.8, different class) are merged, and only boxes
at least --min-width-px wide with confidence >= --min-conf can become candidates.

Outputs in --out: boxes.csv (one row per box), candidates.csv, by_camera.csv, by_hour.csv,
threshold.json.

Run:
  uv run --no-project --with pandas --with numpy --with scikit-learn \
      python analysis/kerb_parking.py --detections DIR --geometry DIR --out analysis/data/kerb
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

CAR_WIDTH_M = 1.8
NAME_RE = re.compile(r"^(?P<cam>[^_]+)_.*_(?P<date>\d{8})_(?P<time>\d{6})")


# ---------- loading ----------

def parse_name(stem):
    m = NAME_RE.match(stem)
    if not m:
        return None, pd.NaT
    return m["cam"], pd.to_datetime(m["date"] + m["time"], format="%Y%m%d%H%M%S")


def load_detections(root):
    rows = []
    for f in sorted(Path(root).rglob("*_detections.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        cam, ts = parse_name(Path(d.get("image", f.name)).stem)
        frame = {"camera_id": cam, "time": ts, "frame": Path(d.get("image", f.name)).name,
                 "img_w": d["width"], "img_h": d["height"],
                 "is_dark": "low_light_review" in d.get("quality_flags", [])}
        if not d.get("detections"):
            rows.append({**frame, "class": None})  # keep empty frames: they count as 0 vehicles
            continue
        for det in d["detections"]:
            x1, y1, x2, y2 = det["bbox_xyxy"]
            rows.append({**frame, "class": det["class"], "conf": det["confidence"],
                         "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"no *_detections.json under {root}")
    return df


def load_geometry(root):
    """camera_id -> {"red_white": [polyline...], "plain": [...], "zones": [polygon...]}, normalised."""
    geo = {}
    for f in sorted(Path(root).glob("camera_*_geometry.json")):
        g = json.loads(f.read_text(encoding="utf-8"))
        cam = str(g.get("camera_id") or f.stem.split("_")[1])
        entry = {"red_white": [], "plain": [], "zones": [], "status": g.get("status", "unverified")}
        for line in g.get("curb_lines", []):
            kind = "red_white" if re.search(r"red[_-]?white", line["name"], re.I) else "plain"
            entry[kind].append(np.asarray(line["points"], float))
        for z in g.get("restricted_zones", []):
            poly = np.asarray(z["polygon"], float)
            entry["zones"].append(poly)
            entry["red_white"].append(np.vstack([poly, poly[:1]]))  # zone edges count as kerb
        geo[cam] = entry
    return geo


# ---------- geometry ----------

def _point_seg(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
    return np.linalg.norm(p - (a + t * ab))


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _segments_intersect(p1, p2, q1, q2):
    d1, d2 = _cross(q1, q2, p1), _cross(q1, q2, p2)
    d3, d4 = _cross(p1, p2, q1), _cross(p1, p2, q2)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


def seg_polyline_dist(p1, p2, line):
    """Shortest distance between segment p1-p2 and a polyline (0 if they cross)."""
    best = np.inf
    for a, b in zip(line[:-1], line[1:]):
        if _segments_intersect(p1, p2, a, b):
            return 0.0
        best = min(best, _point_seg(p1, a, b), _point_seg(p2, a, b),
                   _point_seg(a, p1, p2), _point_seg(b, p1, p2))
    return best


def point_in_poly(pt, poly):
    x, y = pt
    inside = False
    for (x1, y1), (x2, y2) in zip(poly, np.roll(poly, -1, axis=0)):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def add_kerb_distance(boxes, geo):
    out = boxes.copy()
    for col in ("rw_dist_px", "plain_dist_px"):
        out[col] = np.nan
    out["in_zone"] = False
    for i, r in out[out["class"].notna()].iterrows():
        g = geo.get(str(r["camera_id"]))
        if not g:
            continue
        scale = np.array([r["img_w"], r["img_h"]], float)
        p1, p2 = np.array([r["x1"], r["y2"]], float), np.array([r["x2"], r["y2"]], float)
        for kind, col in (("red_white", "rw_dist_px"), ("plain", "plain_dist_px")):
            if g[kind]:
                out.at[i, col] = min(seg_polyline_dist(p1, p2, line * scale) for line in g[kind])
        anchor = ((r["x1"] + r["x2"]) / 2, r["y2"])
        out.at[i, "in_zone"] = any(point_in_poly(anchor, z * scale) for z in g["zones"])
    width = (out["x2"] - out["x1"]).clip(lower=1)
    out["rw_dist_cw"] = out["rw_dist_px"] / width
    out["plain_dist_cw"] = out["plain_dist_px"] / width
    out["rw_dist_m_approx"] = out["rw_dist_cw"] * CAR_WIDTH_M
    return out


# ---------- cleaning ----------

def dedupe(boxes, iou_max=0.8):
    """Drop a box that overlaps a higher-confidence box of the same frame by IoU >= iou_max.

    YOLO often reports one vehicle twice under two classes (car + truck, truck + bus).
    """
    keep = pd.Series(True, index=boxes.index)
    veh = boxes[boxes["class"].notna()]
    for _, fr in veh.groupby(["camera_id", "frame"]):
        kept = []
        for i, r in fr.sort_values("conf", ascending=False).iterrows():
            box = (r["x1"], r["y1"], r["x2"], r["y2"])
            if any(iou(box, k) >= iou_max for k in kept):
                keep[i] = False
            else:
                kept.append(box)
    return boxes[keep]


def reliable(boxes, min_width_px=25, min_conf=0.35):
    """Boxes large and confident enough for a kerb distance to mean something.

    Far-away boxes are a few pixels wide and the kerb lines converge there, so almost every
    small box looks "at the kerb". They stay in boxes.csv but cannot become candidates.
    """
    return ((boxes["x2"] - boxes["x1"]) >= min_width_px) & (boxes["conf"] >= min_conf)


# ---------- stationarity ----------

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def add_streak(boxes, iou_min=0.5, max_gap_min=20):
    """streak = consecutive frames (including this one) a matching box was present.

    Greedy IoU match against the previous frame of the same camera. With ~10 min between frames
    two different cars in the same spot also match; that is a known limit, stated in the report.
    """
    out = boxes.copy()
    out["streak"] = 0
    veh = out[out["class"].notna()]
    for _, cam in veh.groupby("camera_id"):
        prev_t, prev = None, []  # prev: list of (bbox, streak)
        for t, frame in cam.groupby("time", sort=True):
            cur = []
            gap_ok = prev_t is not None and (t - prev_t) <= pd.Timedelta(minutes=max_gap_min)
            used = set()
            for i, r in frame.sort_values("conf", ascending=False).iterrows():
                box = (r["x1"], r["y1"], r["x2"], r["y2"])
                s = 1
                if gap_ok:
                    scores = [(iou(box, pb), j) for j, (pb, _) in enumerate(prev) if j not in used]
                    if scores:
                        best, j = max(scores)
                        if best >= iou_min:
                            used.add(j)
                            s = prev[j][1] + 1
                out.at[i, "streak"] = s
                cur.append((box, s))
            prev_t, prev = t, cur
    return out


# ---------- threshold ----------

def choose_threshold(dist_cw, fallback=0.5):
    """Split "at the kerb" from "in traffic" with a 2-component GMM on log distance.

    Returns the distance where the two components are equally likely, or `fallback` (car widths)
    when there are too few boxes or no clear second mode. With hand labels, prefer a
    precision/recall choice instead (see threshold_from_labels).
    """
    x = np.log(np.asarray(dist_cw, float)[np.isfinite(dist_cw)] + 0.05)
    if len(x) < 30:
        return fallback, "fallback (fewer than 30 boxes near a red-white kerb)"
    from sklearn.mixture import GaussianMixture
    gm = GaussianMixture(2, random_state=0).fit(x.reshape(-1, 1))
    lo, hi = np.sort(gm.means_.ravel())
    grid = np.linspace(lo, hi, 400).reshape(-1, 1)
    post = gm.predict_proba(grid)
    near = int(np.argmin(gm.means_.ravel()))
    cross = grid[np.argmin(np.abs(post[:, near] - 0.5)), 0]
    thr = float(np.exp(cross) - 0.05)
    if not (0 < thr < 5):
        return fallback, "fallback (mixture gave no usable split)"
    return thr, "gmm"


def threshold_from_labels(dist_cw, is_parked, min_precision=0.8):
    """Largest threshold whose precision on hand labels is >= min_precision."""
    d = pd.DataFrame({"d": dist_cw, "y": is_parked}).dropna().sort_values("d")
    d["tp"] = d["y"].cumsum()
    d["precision"] = d["tp"] / np.arange(1, len(d) + 1)
    d["recall"] = d["tp"] / max(d["y"].sum(), 1)
    ok = d[d["precision"] >= min_precision]
    return (float(ok["d"].iloc[-1]) if len(ok) else None), d[["d", "precision", "recall"]]


# ---------- run ----------

def run(det_dir, geo_dir, out_dir, threshold=None, min_streak=2, iou_min=0.5, max_gap_min=20,
        min_width_px=25, min_conf=0.35):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    geo = load_geometry(geo_dir)
    raw = load_detections(det_dir)
    boxes = dedupe(raw)
    n_dupes = int(raw["class"].notna().sum() - boxes["class"].notna().sum())
    boxes = add_kerb_distance(boxes, geo)
    boxes["reliable"] = reliable(boxes, min_width_px, min_conf)
    boxes = add_streak(boxes, iou_min, max_gap_min)
    boxes["hour"] = boxes["time"].dt.hour
    boxes["has_red_white"] = boxes["camera_id"].astype(str).map(lambda c: bool(geo.get(c, {}).get("red_white")))

    if threshold is None:
        threshold, method = choose_threshold(boxes.loc[boxes["reliable"], "rw_dist_cw"].dropna().values)
    else:
        method = "given"
    boxes["near_rw"] = ((boxes["rw_dist_cw"] <= threshold) | boxes["in_zone"]) & boxes["reliable"]
    boxes["candidate"] = boxes["near_rw"] & (boxes["streak"] >= min_streak)
    # control: same rule against plain kerbs, to compare red-white vs ordinary kerb parking
    boxes["near_plain"] = (boxes["plain_dist_cw"] <= threshold) & boxes["reliable"]
    boxes["plain_stationary"] = boxes["near_plain"] & (boxes["streak"] >= min_streak)

    veh = boxes[boxes["class"].notna()]
    frames = boxes.groupby("camera_id")["frame"].nunique().rename("frames")
    by_cam = veh.groupby("camera_id").agg(
        vehicles=("class", "size"), near_rw=("near_rw", "sum"), candidates=("candidate", "sum"),
        plain_stationary=("plain_stationary", "sum"), dark_share=("is_dark", "mean"),
        median_rw_dist_cw=("rw_dist_cw", "median"))
    by_cam = frames.to_frame().join(by_cam).fillna({"vehicles": 0, "near_rw": 0, "candidates": 0})
    by_cam["has_red_white"] = by_cam.index.map(lambda c: bool(geo.get(str(c), {}).get("red_white")))
    by_cam["candidates_per_100_frames"] = by_cam["candidates"] / by_cam["frames"] * 100
    by_cam["geometry_status"] = by_cam.index.map(lambda c: geo.get(str(c), {}).get("status", "missing"))

    rw_frames = boxes[boxes["has_red_white"]].groupby("hour")["frame"].nunique().rename("frames")
    by_hour = rw_frames.to_frame().join(veh[veh["has_red_white"]].groupby("hour")["candidate"].sum())
    by_hour["candidates_per_100_frames"] = by_hour["candidate"] / by_hour["frames"] * 100

    boxes.to_csv(out_dir / "boxes.csv", index=False, encoding="utf-8-sig")
    boxes[boxes["candidate"]].to_csv(out_dir / "candidates.csv", index=False, encoding="utf-8-sig")
    by_cam.to_csv(out_dir / "by_camera.csv", encoding="utf-8-sig")
    by_hour.to_csv(out_dir / "by_hour.csv", encoding="utf-8-sig")
    meta = {"threshold_car_widths": threshold, "threshold_m_approx": threshold * CAR_WIDTH_M,
            "method": method, "min_streak": min_streak, "iou_min": iou_min, "max_gap_min": max_gap_min,
            "min_width_px": min_width_px, "min_conf": min_conf,
            "frames": int(boxes["frame"].nunique()), "vehicles": int(len(veh)),
            "duplicate_boxes_dropped": n_dupes, "reliable_boxes": int(boxes["reliable"].sum()),
            "cameras_with_geometry": len(geo),
            "cameras_with_red_white": sum(bool(g["red_white"]) for g in geo.values()),
            "candidates": int(boxes["candidate"].sum())}
    (out_dir / "threshold.json").write_text(json.dumps(meta, indent=2))
    return boxes, by_cam, by_hour, meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detections", required=True)
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--out", default="analysis/data/kerb")
    ap.add_argument("--threshold", type=float, help="car widths; default: chosen from data")
    ap.add_argument("--min-streak", type=int, default=2)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--max-gap-min", type=float, default=20)
    ap.add_argument("--min-width-px", type=int, default=25)
    ap.add_argument("--min-conf", type=float, default=0.35)
    a = ap.parse_args()
    *_, meta = run(a.detections, a.geometry, a.out, a.threshold, a.min_streak, a.iou, a.max_gap_min,
                   a.min_width_px, a.min_conf)
    print(json.dumps(meta, indent=2))
