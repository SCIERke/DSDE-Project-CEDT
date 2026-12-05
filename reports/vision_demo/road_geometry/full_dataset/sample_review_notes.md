# All-camera road and lane geometry draft review

- Coverage: 100 camera folders; 3 deterministic pseudo-random stills per camera (seed `20261205`); 300 sample-frame annotations and overlays.
- Deliverables: one per-camera normalized geometry JSON, per-frame JSONL candidates, overlays and three contact sheets.
- Continuity fix: collinear lane-marking fragments are grouped, joined, and extended to the visible top/bottom of the estimated road region; the JSON records source fragment counts and the extension method.
- Visual review: all three 100-camera contact sheets were inspected. The OpenCV heuristics outline plausible road surfaces in many fixed-view highway scenes, but road boundaries spill onto sidewalks/intersections in some views and some blue lane candidates are false detections. The images show a first-pass proposal, not accepted annotation truth.
- Status: all camera files remain `draft_auto_needs_human_review`, all boundary/lane candidates are low confidence, and manual correction is required before any law-enforcement or parking-violation decision.
- Method: low-chroma connected component touching the bottom of frame for road-area proposals; bright/low-chroma or yellow pixels plus Hough lines for lane-marking candidates. No trained road segmentation model, official curb maps, or reviewed labels were available.
- Sample consistency: `camera_sample_review.json` records mask coverage, pairwise polygon IoU across the 3 sampled frames, lane-candidate counts, selected frames, and cameras needing manual inspection. Similar masks across three frames measure view stability only, not correctness.
