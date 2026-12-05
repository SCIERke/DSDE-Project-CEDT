"""Extract YOLO boxes for every stop-candidate frame into dashboard/data/candidate_frames.json.

The full annotation file (81 MB) lives on branch `vision/streamlit-poc`; the dashboard only needs the
~2k frames that contain a stop candidate. Run from the repo root:

  python dashboard/build_frames.py                       # reads the jsonl straight from git
  python dashboard/build_frames.py --jsonl path/to/vehicle_annotations.jsonl
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GIT_REF = "origin/vision/streamlit-poc:reports/vision_demo/full_dataset/vehicle_annotations.jsonl"
OUT = ROOT / "dashboard/data/candidate_frames.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", type=Path, help="local vehicle_annotations.jsonl (default: read from git)")
    args = ap.parse_args()

    with open(ROOT / "analysis/data/powerbi/stop_candidates.csv", encoding="utf-8-sig") as f:
        cands = list(csv.DictReader(f))
    want = {f"{c['camera_id']}/{c['frame']}" for c in cands}

    if args.jsonl:
        stream = open(args.jsonl, encoding="utf-8")
    else:
        raw = subprocess.run(["git", "show", GIT_REF], cwd=ROOT, capture_output=True, check=True).stdout
        stream = io.StringIO(raw.decode("utf-8"))

    frames = {}
    for line in stream:
        r = json.loads(line)
        if r["image"] in want:
            frames[r["image"]] = {
                "w": r["width"], "h": r["height"],
                "det": [[d["class"], round(d["confidence"], 5), *d["bbox_xyxy"]] for d in r["detections"]],
            }
    OUT.write_text(json.dumps(frames, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{len(frames)} / {len(want)} candidate frames written to {OUT.relative_to(ROOT)} "
          f"({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
