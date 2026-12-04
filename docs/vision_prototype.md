# CCTV violation vision prototype

This is an image-level triage prototype, not an automated legal decision. It detects vehicles and draws bounding boxes, can overlay hand-calibrated road/lane/restricted polygons, and flags low-light, blur/occlusion and glare cases for review.

## Run

Install the isolated vision dependencies and execute from the repository root:

```bash
uv run --with ultralytics --with opencv-python python src/vision/analyze.py \
  --image images/sample/frame.jpg \
  --config src/vision/camera_config.example.json \
  --out output/violations
```

Weights are in `models/yolo11n.pt` (YOLO11n pretrained on COCO). It detects common vehicle classes but was not trained on Bangkok CCTV angles, Thai motorcycles/road scenes, lane boundaries, curb colors or parking violations. Do not treat its detections as validated accuracy.

Output consists of an annotated image and JSON per input image. The bottom-center of each vehicle box approximates its tire/road contact point. A point falling in a manually defined restricted polygon is only a candidate for review.

For a bounded multi-camera sample, the runner loads the model once and selects evenly spaced files from each camera folder:

```bash
uv run --with ultralytics --with opencv-python python src/vision/batch_analyze.py \
  --input-root 100_cameras/cctv_images \
  --camera-id 1028 --camera-id 36 --camera-id 123 \
  --sample-per-camera 5 --out reports/vision_demo/real_data_sample
```

It writes annotated frames under `frames/` plus `batch_summary.json` and `batch_summary.csv`. A bad frame is recorded as an error and does not stop the rest of the batch.

## What the difficult cases need

- **Dark road / night:** use day/night exposure normalization only as a detection aid; it cannot restore absent detail. Flag low-light, lower the confidence threshold only for human review, and collect labeled night/rain examples to fine-tune/validate. The current quality flag is a rough heuristic.
- **Car occlusion:** single-frame boxes cannot recover hidden vehicle parts or identity. Track detections across adjacent frames (e.g. ByteTrack), keep an occlusion state, and abstain when box/contact point is unreliable. Do not merge two overlapped vehicles into a legal claim.
- **Tilted/oblique camera:** use a per-camera calibration: mark the road ROI, lane dividers and prohibited curb polygons on representative frames. Perspective makes pixel distances nonuniform; use a homography from surveyed road points before comparing physical widths or lane occupancy. Recalibrate after camera movement.
- **Crossing a lane line:** determine polygon/line crossing with the vehicle footprint/contact region across time, not the center of a single bounding box. Use several consecutive frames and lane-specific geometry; report candidate event + evidence clip for review.
- **Stopping/parking:** one frame cannot distinguish stopped from slow-moving traffic or establish legal duration. Track the same vehicle across time and require a policy-defined dwell period; retain the time window and frames.
- **White-red curb / no-parking zone:** color thresholding is fragile under night lighting, rain, paint wear, compression and shadows. Calibrate zone from a clear frame or authoritative geospatial rule data; inspect multiple frames. The sample config is a template only, not calibrated for any camera.

## Current input gap

The workspace now contains 61,319 still images in `100_cameras/cctv_images/` across 100 camera folders, plus `100_cameras/cctv_info.csv`. It has no labeled violation events and no verified per-camera lane or restricted-curb calibration. The detector output is therefore vehicle-box evidence only. Do not report legal violation accuracy or issue a violation verdict from these outputs.

## Next validation step

Build a small annotation set balanced across day/night/rain, near/far vehicles, motorcycles, occlusion and camera tilt; annotate vehicle boxes, road/lane geometry, curb no-parking polygons and event labels separately. Split by camera when evaluating generalization. Review candidate events manually; do not publish driver identities or issue penalties from this prototype.

A generic upstream bus example was used for a smoke run only (stored under `reports/vision_demo/`): the detector found one bus at confidence 0.8223 and generated a bounding box. This verifies the code path, not CCTV accuracy. A 15-frame real-data smoke sample and a three-frame nighttime preprocessing comparison are documented in `reports/vision_demo/real_data_sample/experiment_report.md`; neither is a labeled accuracy evaluation. Synthetic darkened/occluded/rotated variants are also not evidence of robustness.
