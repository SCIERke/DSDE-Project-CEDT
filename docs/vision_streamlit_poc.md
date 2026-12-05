# CCTV vision processing pipeline and Streamlit PoC

This prototype runs vehicle detection and image-quality triage against the CCTV frames. It does not classify a legal violation. A trained violation model is not available because the project has no violation labels or human-verified camera geometry.

## Install and launch

From the repository root:

```bash
python -m venv .venv-vision
source .venv-vision/bin/activate
python -m pip install -r requirements-vision.txt
PYTHONPATH=src streamlit run src/vision/streamlit_app.py
```

By default, the UI reads from `100_cameras/cctv_images/` and uses the local checkpoint `models/yolo11n.pt`. The sidebar allows changing the image root, model file, confidence, and inference preprocessing. The source image is preserved; gamma/CLAHE are applied to the inference input only.

## Batch processing

The deterministic batch pipeline samples sorted frames evenly within each selected camera folder, loads the detector once, isolates errors per frame, and emits per-frame JSON/CSV plus annotated images:

```bash
PYTHONPATH=src python src/vision/batch_analyze.py \
  --input-root 100_cameras/cctv_images \
  --sample-per-camera 5 \
  --preprocessing raw \
  --model models/yolo11n.pt \
  --out reports/vision_demo/pipeline_run
```

Use `--preprocessing gamma` or `--preprocessing clahe` to compare enhancement inputs. Optional camera configs are loaded from `--config-dir`; files must be named `camera_<id>_geometry.json` and use normalized image coordinates in `[0,1]`.

## Full-dataset annotations

To export compact bounding-box proposals for every image without duplicating all source frames as rendered files:

```bash
PYTHONPATH=src python src/vision/export_annotations.py \
  --input-root 100_cameras/cctv_images \
  --out reports/vision_demo/full_dataset/vehicle_annotations.jsonl \
  --model models/yolo11n.pt \
  --batch-size 64 --imgsz 960 \
  --samples-dir reports/vision_demo/full_dataset/annotated_samples \
  --render-samples-per-camera 1
```

The JSONL file has one record per source frame, with pixel and normalized vehicle boxes, confidence, and image-quality review flags. It also writes a summary JSON. Optional annotated sample images are rendered for visual review; source images are never changed. These are pretrained detector proposals, not human-reviewed labels or legal violation findings.

## Camera road and lane geometry drafts

Generate normalized road-area, road-edge, and lane-marking candidates for all cameras, with three deterministic random frames per camera for review:

```bash
PYTHONPATH=src python src/vision/annotate_camera_geometry.py \
  --input-root 100_cameras/cctv_images \
  --out-dir reports/vision_demo/road_geometry/full_dataset \
  --samples-per-camera 3 --seed 20261205
```

The output contains one draft geometry JSON per camera, 300 per-frame sample annotations and overlays, three contact sheets, and a sample-review report. Yellow tint is the estimated road area, magenta lines are road-edge candidates, and blue lines are lane-marking candidates. Collinear dashed-line fragments are joined and extended across the estimated road region to make candidates continuous. This uses OpenCV color/edge heuristics rather than a trained road-segmentation model. All results are low-confidence and unverified; sampled visual review found false lane candidates and edge spill onto sidewalks/intersections. Correct each camera's geometry manually before using it in a violation or parking decision.

## Model and output semantics

- Baseline checkpoint: YOLO11n pretrained on COCO; the prototype retains car, motorcycle, bus and truck classes.
- Low-light enhancement is an inference-time view, not a replacement for the source frame. Detection counts after enhancement are candidates and can include false positives.
- Geometry JSON may include `road_polygon`, `curb_lines`, `lane_lines` and `restricted_zones`. Draft geometry is not verified and must be checked across representative daylight, night, rain and occlusion frames.
- The app can show a restricted-zone overlap as a candidate for human review. There is no automatic legal verdict.
- The app can compare up to five nearby frames (capped at 20-minute gaps) with greedy bounding-box IoU association. It flags repeated same-location presence as a review candidate only. Source images are usually about 10 minutes apart; this coarse association cannot prove vehicle identity or exact parking duration.
- Lane crossing needs a calibrated boundary and a reliable trajectory; fine-tuning needs human-reviewed labels.

## Reproducible model improvement path

Create a labeled set with vehicle boxes and per-camera road/curb/lane/no-parking geometry, split training and evaluation by camera, report precision/recall by lighting and occlusion, then fine-tune a detector only if the held-out-camera results beat the pretrained baseline. Do not train or report a violation classifier until violations themselves have human-reviewed labels and temporal evidence.

Review results and caveats for the all-camera geometry run are in `reports/vision_demo/road_geometry/full_dataset/sample_review_notes.md` and `camera_sample_review.json`.
