"""Tables for the Power BI dashboard (analysis/data/powerbi/).

cameras.csv          one row per camera: location, typology, context, image quality, stop rate,
                     mean traffic, forecast error. Map on latitude/longitude, slice on cluster_name.
camera_hour.csv      camera x hour of day: mean vehicles per frame, stop candidates, frames, dark share.
stop_candidates.csv  every clean roadside-stop candidate (one row per box) with time, class, streak,
                     distance to the road edge and camera location.
model_results.csv    GNN forecast comparison (test MAE per model).
Inputs: boxes.csv from kerb_parking.py --any-kerb, analysis/data/model/*, analysis/gnn/*.
"""
import argparse
from pathlib import Path

import pandas as pd

A = Path(__file__).resolve().parent


def main(boxes_path):
    out = A / "data" / "powerbi"
    out.mkdir(parents=True, exist_ok=True)
    prof = pd.read_csv(A / "data" / "camera_profile.csv", dtype={"camera_id": str})
    rate = pd.read_csv(A / "data" / "model" / "camera_stop_rate.csv", dtype={"camera_id": str})
    counts = pd.read_csv(A / "data" / "model" / "counts_10min.csv", dtype={"camera_id": str}, parse_dates=["slot"])
    gmae = pd.read_csv(A / "gnn" / "per_camera_mae.csv", dtype={"camera_id": str})
    b = pd.read_csv(boxes_path, low_memory=False, dtype={"camera_id": str}, parse_dates=["time"])

    traffic = counts.groupby("camera_id")["total"].mean().rename("mean_vehicles_per_frame")
    cams = (prof.merge(rate, on="camera_id", how="left").merge(traffic, on="camera_id", how="left")
            .merge(gmae, on="camera_id", how="left"))
    cams.to_csv(out / "cameras.csv", index=False, encoding="utf-8-sig")

    # clean candidates, same rule as prep_model_data.py
    c = b[b["candidate"].fillna(False).astype(bool)].copy()
    c["spot"] = c["camera_id"] + "_" + ((c.x1 + c.x2) // 20).astype(int).astype(str) + "_" + (c.y2 // 20).astype(int).astype(str)
    days = c.groupby("spot")["time"].apply(lambda s: s.dt.normalize().nunique())
    c = c[(c["streak"] <= 6) & ~c["spot"].isin(days[days >= 4].index)]
    c = c.merge(prof[["camera_id", "location_en", "latitude", "longitude", "cluster_name"]], on="camera_id", how="left")
    c["hour"] = c["time"].dt.hour
    c[["camera_id", "location_en", "latitude", "longitude", "cluster_name", "time", "hour", "frame", "class", "conf",
       "streak", "rw_dist_m_approx", "is_dark"]].rename(columns={"rw_dist_m_approx": "dist_to_edge_m_approx"}).to_csv(
        out / "stop_candidates.csv", index=False, encoding="utf-8-sig")

    counts["hour"] = counts["slot"].dt.hour
    ch = counts.groupby(["camera_id", "hour"]).agg(mean_vehicles_per_frame=("total", "mean"), dark_share=("dark", "mean"))
    fr = b.drop_duplicates("frame").assign(hour=lambda d: d["time"].dt.hour).groupby(["camera_id", "hour"]).size().rename("frames")
    st = c.groupby(["camera_id", "hour"]).size().rename("stop_candidates")
    ch = ch.join(fr).join(st).fillna({"stop_candidates": 0}).reset_index()
    ch["stops_per_100_frames"] = ch["stop_candidates"] / ch["frames"] * 100
    ch.to_csv(out / "camera_hour.csv", index=False, encoding="utf-8-sig")

    res = pd.read_csv(A / "gnn" / "results.csv")
    res.to_csv(out / "model_results.csv", index=False)
    for f in sorted(out.glob("*.csv")):
        print(f.name, len(pd.read_csv(f)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", required=True)
    main(ap.parse_args().boxes)
