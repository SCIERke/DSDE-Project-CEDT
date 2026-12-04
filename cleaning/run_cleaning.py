"""Bangkok CCTV image cleansing pipeline.

Input : cctv_project/cctv_images/<camera_id>/<...>_<YYYYMMDD>_<HHMMSS>.jpg
Output: cctv_project/output/
    image_quality_raw.csv      measurements of every image (slow step, reused on later runs)
    image_quality_final.csv    every image with is_valid / reject_reason / is_dark
    valid_images.csv           usable images (for CV)
    rejected_images.csv        removed images with reason
    summary_by_camera.csv      one row per camera (dashboard)
    coverage_by_date_hour.csv  data completeness per date and hour (dashboard)

Usage:
    python cleaning/run_cleaning.py              # measures images only if the raw csv is missing
    python cleaning/run_cleaning.py --rescan     # measure all images again
    python cleaning/run_cleaning.py --workers 4

Images are never modified or deleted; rejection is only a flag in the tables.
"""
import argparse
import hashlib
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

CONTRAST_MIN = 15                 # below this the image is blank or flat
BAD_SIZES = {(246, 205)}          # image sizes found broken by visual check
DARK_BELOW = 70                   # flagged is_dark, but kept
IMAGES_PER_CAMERA_PER_HOUR = 6
PARTIAL_HOURS = {21}              # collection stops at 21:01

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "cctv_images"
OUT = ROOT / "output"


def timestamp_from_name(name):
    date_part, time_part = Path(name).stem.split("_")[-2:]
    return datetime.strptime(date_part + time_part, "%Y%m%d%H%M%S")


def analyze_image(path):
    with Image.open(path) as im:
        width, height = im.size
        gray = im.convert("L")
    a = np.asarray(gray, dtype=float)
    lap = a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:] - 4 * a[1:-1, 1:-1]
    return {
        "width": width,
        "height": height,
        "bytes": path.stat().st_size,
        "brightness": round(a.mean(), 1),
        "contrast": round(a.std(), 1),
        "sharpness": round(lap.var(), 1),
    }


def scan_one(path_str):
    p = Path(path_str)
    row = {"camera_id": p.parent.name, "file": p.name}
    try:
        # taken from the file name so that an unreadable image still has its time slot
        row["time"] = timestamp_from_name(p.name)
    except Exception:
        pass
    try:
        row.update(analyze_image(p))
        row["is_corrupt"] = False
    except Exception as e:
        row["is_corrupt"] = True
        row["error"] = str(e)[:80]
    return row


def scan(workers):
    files = sorted(IMAGES.glob("*/*.jpg"))
    if not files:
        raise SystemExit(f"No .jpg found under {IMAGES}")
    print(f"[1/5] measuring {len(files)} images with {workers} workers ...")
    start = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(scan_one, [str(f) for f in files], chunksize=64))
    print(f"      done in {time.time() - start:.0f}s")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "image_quality_raw.csv", index=False, encoding="utf-8-sig")
    return df


def apply_rules(df):
    print("[2/5] applying quality rules ...")
    df["path"] = "cctv_images/" + df["camera_id"].astype(str) + "/" + df["file"]
    bad_size = pd.Series(False, index=df.index)
    for w, h in BAD_SIZES:
        bad_size |= (df["width"] == w) & (df["height"] == h)
    conditions = [df["is_corrupt"], df["contrast"] < CONTRAST_MIN, bad_size]
    df["reject_reason"] = np.select(conditions, ["corrupt", "low_contrast", "bad_size"], default="")
    df["is_dark"] = df["brightness"] < DARK_BELOW
    df["date"] = df["time"].dt.date
    df["hour"] = df["time"].dt.hour.astype("Int64")
    return df


def mark_duplicates(df):
    print("[3/5] looking for exact duplicate files (MD5) ...")
    valid = df[df["reject_reason"] == ""]
    md5s = [hashlib.md5((IMAGES / str(c) / f).read_bytes()).hexdigest()
            for c, f in zip(valid["camera_id"], valid["file"])]
    df["md5"] = ""
    df.loc[valid.index, "md5"] = md5s
    v = df.loc[valid.index].sort_values(["camera_id", "time"])
    dup = v.duplicated(["camera_id", "md5"], keep="first")   # earliest copy is kept
    df.loc[dup[dup].index, "reject_reason"] = "duplicate"
    df["is_valid"] = df["reject_reason"] == ""
    return df


def export(df):
    print("[4/5] writing tables ...")
    kw = dict(index=False, encoding="utf-8-sig")
    cols = ["camera_id", "file", "path", "time", "date", "hour", "width", "height", "bytes",
            "brightness", "contrast", "sharpness", "is_dark", "is_valid", "reject_reason"]
    df[cols].to_csv(OUT / "image_quality_final.csv", **kw)

    valid = df[df["is_valid"]]
    valid[["camera_id", "path", "time", "date", "hour", "is_dark", "brightness"]].to_csv(
        OUT / "valid_images.csv", **kw)
    df[~df["is_valid"]][["camera_id", "path", "time", "reject_reason"]].to_csv(
        OUT / "rejected_images.csv", **kw)

    by_cam = df.groupby("camera_id").agg(total=("file", "size"), valid=("is_valid", "sum"),
                                         first_time=("time", "min"), last_time=("time", "max"))
    by_cam["rejected"] = by_cam["total"] - by_cam["valid"]
    by_cam["valid_pct"] = (by_cam["valid"] / by_cam["total"] * 100).round(1)
    by_cam["dark_valid"] = valid.groupby("camera_id")["is_dark"].sum()
    by_cam.fillna({"dark_valid": 0}).to_csv(OUT / "summary_by_camera.csv", encoding="utf-8-sig")

    cov = df.groupby(["date", "hour"]).agg(total=("file", "size"), valid=("is_valid", "sum")).reset_index()
    cov["valid_pct"] = (cov["valid"] / cov["total"] * 100).round(1)
    n_cam = df["camera_id"].nunique()
    cov["expected"] = np.where(cov["hour"].isin(PARTIAL_HOURS), np.nan, n_cam * IMAGES_PER_CAMERA_PER_HOUR)
    cov["captured_pct"] = (cov["total"] / cov["expected"] * 100).round(1)
    cov.to_csv(OUT / "coverage_by_date_hour.csv", **kw)
    return by_cam, cov


def report(df, by_cam, cov):
    valid = df[df["is_valid"]]
    print("[5/5] summary")
    print(f"  cameras: {df['camera_id'].nunique()} | period: {df['time'].min()} -> {df['time'].max()}")
    print(f"  images: {len(df)} | valid: {len(valid)} ({len(valid) / len(df):.1%})")
    print(f"  rejected: {df[~df['is_valid']]['reject_reason'].value_counts().to_dict()}")
    print(f"  dark (kept): {int(valid['is_dark'].sum())}")
    print(f"  valid per camera min/max: {int(by_cam['valid'].min())}/{int(by_cam['valid'].max())}")
    low = cov[cov["captured_pct"] < 90].sort_values("captured_pct")
    if len(low):
        print("  hours with < 90% of expected images captured:")
        print(low[["date", "hour", "total", "captured_pct"]].to_string(index=False))
    print(f"  files written to: {OUT}")


def main():
    ap = argparse.ArgumentParser(description="Bangkok CCTV image cleansing pipeline")
    ap.add_argument("--rescan", action="store_true", help="measure all images even if the raw csv exists")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    raw = OUT / "image_quality_raw.csv"
    if args.rescan or not raw.exists():
        df = scan(args.workers)
    else:
        print(f"[1/5] reusing {raw.name} (use --rescan to measure again)")
        df = pd.read_csv(raw)
    df["time"] = pd.to_datetime(df["time"])
    df["is_corrupt"] = df["is_corrupt"].astype(bool)

    df = apply_rules(df)
    df = mark_duplicates(df)
    by_cam, cov = export(df)
    report(df, by_cam, cov)


if __name__ == "__main__":      # needed for multiprocessing on Windows
    main()