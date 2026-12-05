"""Build the shared modelling tables from the kerb_parking.py box output.

Input : boxes.csv from `kerb_parking.py --any-kerb` (deduplicated boxes, with streak / candidate).
Output (in --out):
  counts_10min.csv   camera_id, slot (10-min), car, motorcycle, bus, truck, total, dark, observed
                     One row per camera per 10-min slot from 06:00 to 20:50 on every day.
                     observed = 0 when the camera has no frame in that slot (counts then NaN).
  camera_stop_rate.csv  per camera: frames, vehicles, stop_candidates (clean rule), stop_rate
                     (candidates per 100 frames), static_spot_candidates.

Counting rule: vehicles with confidence >= 0.35 (any size). Far vehicles count for traffic volume;
the size filter in kerb_parking.py only matters for kerb distance.

Clean stop rule (see analysis/README.md): candidate with streak 2-6 frames (10-60 min) and not
at a spot that is a candidate on >= 4 of the 7 days (likely a static object or a habitual spot).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["car", "motorcycle", "bus", "truck"]


def main(boxes_path, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    b = pd.read_csv(boxes_path, low_memory=False, dtype={"camera_id": str})
    b["time"] = pd.to_datetime(b["time"])
    frames = b.drop_duplicates("frame")[["camera_id", "frame", "time", "is_dark"]]
    veh = b[b["class"].notna() & (b["conf"] >= 0.35)]

    per_frame = (veh.pivot_table(index="frame", columns="class", values="conf", aggfunc="size")
                 .reindex(columns=CLASSES).fillna(0))
    f = frames.set_index("frame").join(per_frame).fillna({c: 0 for c in CLASSES})
    f["total"] = f[CLASSES].sum(axis=1)
    f["slot"] = f["time"].dt.floor("10min")
    slot = (f.groupby(["camera_id", "slot"])[CLASSES + ["total"]].mean()
            .join(f.groupby(["camera_id", "slot"])["is_dark"].mean().rename("dark")))

    # full grid 06:00-20:50 each day so missing frames are explicit
    days = pd.to_datetime(sorted(f["time"].dt.normalize().unique()))
    slots = pd.DatetimeIndex([d + pd.Timedelta(minutes=m) for d in days for m in range(360, 1260, 10)])
    grid = pd.MultiIndex.from_product([sorted(f["camera_id"].unique()), slots], names=["camera_id", "slot"])
    slot = slot.reindex(grid)
    slot["observed"] = slot["total"].notna().astype(int)
    slot.reset_index().to_csv(out / "counts_10min.csv", index=False)

    # stop rate per camera
    c = b[b["candidate"].fillna(False).astype(bool)].copy()
    c["spot"] = c["camera_id"] + "_" + ((c.x1 + c.x2) // 20).astype(int).astype(str) + "_" + (c.y2 // 20).astype(int).astype(str)
    days_seen = c.groupby("spot")["time"].apply(lambda s: s.dt.normalize().nunique())
    static = set(days_seen[days_seen >= 4].index)
    c["static"] = c["spot"].isin(static)
    clean = c[(c["streak"] <= 6) & ~c["static"]]
    n_frames = frames.groupby("camera_id").size().rename("frames")
    rate = n_frames.to_frame()
    rate["vehicles"] = veh.groupby("camera_id").size()
    rate["stop_candidates"] = clean.groupby("camera_id").size()
    rate["static_spot_candidates"] = c[c["static"]].groupby("camera_id").size()
    rate = rate.fillna(0)
    rate["stop_rate"] = rate["stop_candidates"] / rate["frames"] * 100
    rate.to_csv(out / "camera_stop_rate.csv")

    print(f"counts_10min: {len(slot)} rows, observed {slot['observed'].mean():.1%}")
    print(f"stop candidates (clean): {int(rate['stop_candidates'].sum())} on "
          f"{int((rate['stop_candidates'] > 0).sum())} cameras")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", required=True)
    ap.add_argument("--out", default="analysis/data/model")
    a = ap.parse_args()
    main(a.boxes, a.out)
