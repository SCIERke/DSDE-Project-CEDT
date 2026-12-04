# Vision processing PoC build summary

## Delivered

- Reusable image preprocessing in `src/vision/analyze.py`: raw, gamma correction and CLAHE inference views; source pixels remain unchanged for annotation/output.
- Deterministic batch processing in `src/vision/batch_analyze.py`: evenly sampled frames, model loaded once, per-frame errors isolated, optional camera geometry configs, CSV/JSON and annotated-frame outputs.
- Streamlit review app in `src/vision/streamlit_app.py`: camera/frame selectors, confidence and preprocessing controls, editable/downloadable geometry JSON, detector overlay, quality flags and detection detail.
- Coarse temporal review in `src/vision/temporal_review.py`: greedily associates adjacent-frame boxes by IoU and labels repeated same-location observations as candidates, not vehicle identity or illegal parking.
- Optional vision dependencies in `requirements-vision.txt`; run instructions and limits in `docs/vision_streamlit_poc.md`.
- Whole-dataset EDA and vision sample summary in `reports/vision_demo/full_dataset/eda_and_image_processing_report.md`.

## Model choice

The PoC uses the supplied local YOLO11n checkpoint pretrained on COCO for car, motorcycle, bus and truck detection. This is a suitable baseline for vehicle localization and human review. It is not a traffic-violation classifier. No labeled violation examples or verified per-camera lane/no-parking boundaries are present, so fine-tuning or a measured violation score would be unsupported. The UI displays zone overlap only as a review candidate and labels current camera geometry as unverified.

## Verification performed

- Dataset EDA: 61,319 / 61,319 images decoded across 100 cameras.
- Batch detector: 500 / 500 frames processed; 2,919 vehicle boxes; 0 inference failures.
- Low-light comparison: raw/gamma/CLAHE detector counts compared on 91 low-light sample images at confidence 0.20.
- Pipeline smoke run: camera 123, gamma preprocessing, two frames, 2 / 2 processed, 0 failures.
- Streamlit app: local server health endpoint returned `ok`; Streamlit AppTest rendered without app exceptions; clicking the detection action returned 2 vehicle boxes and displayed `draft_unverified` geometry.
- Temporal logic smoke check: same-location synthetic pair at a 10-minute interval is flagged; a frame gap above 20 minutes ends the sequence.
- Streamlit temporal action on camera 1028: 5 real frames spanning about 41 minutes, 17 coarse box associations, 0 same-location candidates; app rendered without exceptions. The zero means only that no pair met the conservative overlap/drift rule.

## Limits

The app and pipeline support triage and review only. There is no labeled ground truth to calculate precision/recall, no human-verified road/sidewalk/lane/no-parking geometry for the full camera set, and no reliable identity tracker to establish parking duration or lane crossing. The coarse same-location association can confuse different vehicles at the roughly 10-minute source cadence. The sampled enhancement count increases may include false positives.
