# CCTV image processing smoke experiment

**Status:** Real-image pipeline ran successfully; violation classification is not validated.

## Sample and method

- Source: `100_cameras/cctv_images/` and camera metadata in `100_cameras/cctv_info.csv`.
- Dataset inventory: 61,319 JPEGs in 100 camera folders.
- Bounded sample: 5 evenly spaced, lexically sorted filenames each from cameras `1028`, `36`, and `123` (15 frames total, spanning 25–31 Aug 2026).
- Detector: YOLO11n pretrained on COCO; confidence threshold 0.20; model loaded once and reused.
- No per-camera calibration or violation labels were supplied.

## Results

- 15/15 frames processed; 0 read/inference failures.
- 69 vehicle boxes total: camera 1028 = 13, camera 36 = 53, camera 123 = 3.
- The updated low-light review heuristic flagged 3/15 frames, all from 31 Aug around 20:55–21:00.
- In the contact sheet, those nighttime frames contain visible road users, but the raw detector returned 0 vehicles in each. This is a visible miss, not an accuracy estimate; the whole sample has no manual ground-truth annotations.

## Night enhancement probe

On the three nighttime frames, at confidence 0.05:

| Camera | Raw boxes | Gamma correction (γ=0.5) | CLAHE |
|---|---:|---:|---:|
| 1028 | 0 | 1 | 0 |
| 36 | 0 | 0 | 0 |
| 123 | 0 | 0 | 2 |

Gamma/CLAHE exposed candidate boxes in two frames, but still missed the visibly busy camera-36 frame. These enhancements can help route frames for review; they do not establish recall or legal violations and can add false positives.

## Practical handling

- **Dark scenes:** mark for review; gamma/CLAHE may be tested as a detector input, but retain the original frame and abstain when detections are absent or uncertain. Current low-light thresholds are rough and were adjusted only to catch this three-frame sample.
- **Occlusion:** do not infer a vehicle's full footprint or identity from one box. Use multi-frame tracking and abstain when the road-contact point is obscured. Parking duration requires timestamps and temporal evidence.
- **Oblique/tilted views:** define and review a road ROI, lane lines, and prohibited-zone polygons per camera; use perspective calibration before measuring physical lane occupancy. No camera was calibrated in this run.
- **Violation labels:** create a small human-reviewed set with frame/time evidence and split evaluation by camera before training or reporting classifier metrics.

## Artifacts

- [Annotated contact sheet](contact_sheet.jpg)
- [Per-frame machine-readable result](batch_summary.json)
- [Per-frame CSV](batch_summary.csv)
- [Night preprocessing comparison](night_preprocess_comparison.json)

Legal verdicts remain `null`; these are vehicle detections and triage flags only.
