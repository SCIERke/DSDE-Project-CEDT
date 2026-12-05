# Handoff: Shokul (data science) → Jean (Power BI dashboard + insight)

Everything below is on branch `analysis/eda`. The data is ready to load; no Python needed on your side.

## TL;DR

- We measured **roadside stopping**: a vehicle box near the road edge that stays in the same place for 10-60 min.
  2,034 candidates over 100 cameras, 25-31 Aug 2026.
- **Main story for the dashboard:** stopping depends on the *kind of street*, not on the neighbours.
  Old-town / commercial cameras have about **6×** more stopping than outer arterials, and more near BMA
  paid-parking streets. Nearby cameras do not predict each other, so show per-camera points, not a smooth heat map.
- Full write-up with diagrams: the findings page (Shokul will share the link) and `analysis/report/index.html`
  (open it in a browser).

## Files to load (`analysis/data/powerbi/`)

| File | Rows | One row per | Use for |
|---|---|---|---|
| `cameras.csv` | 100 | camera | map, slicers, camera ranking |
| `camera_hour.csv` | 1,500 | camera × hour (6-20) | hourly heat map, peak hours |
| `stop_candidates.csv` | 2,034 | stopped vehicle box | drill-down table, class mix, map dots |
| `model_results.csv` | 7 | forecast model | model comparison chart |

All files are UTF-8 with BOM (Thai text opens correctly in Excel and Power BI). Relationship: `camera_id`
(text) from `cameras` to the other two tables. **Load `camera_id` as text**, not a number.

### Key columns

`cameras.csv`
- `latitude`, `longitude`: map position. `location_en`: label.
- `cluster_name`: camera type: *Old town / commercial*, *Signalised junction*, *Wide inner arterial*,
  *Outer arterial*. The main slicer.
- `stop_rate`: roadside-stop candidates per 100 frames. **The headline measure.** `stop_candidates` is the
  count, `frames` the denominator (604-631 per camera).
- `static_spot_candidates`: boxes at a spot that is "stopped" on 4+ of 7 days, excluded from `stop_rate`
  (probably static objects, maybe habitual parking; unverified).
- `mean_vehicles_per_frame`: traffic level from YOLO.
- `low_light_pct`: % of the camera's frames that are dark. Show it next to counts: dark cameras under-count.
- Context: `dist_paid_parking_m`, `dist_vendor_zone_m`, `road_width_m`, `max_lanes`, `n_bus_stops`,
  `traffic_vol` (BMA survey, coarse), `dist_center_km` (from Siam). NULL means unknown, not zero.
- `mae_ha`, `mae_gru`: forecast error of the historical average vs the GRU per camera (test days).

`camera_hour.csv`: `hour`, `mean_vehicles_per_frame`, `stop_candidates`, `frames`,
`stops_per_100_frames`, `dark_share`.

`stop_candidates.csv`: `time`, `hour`, `class` (car / truck / bus / motorcycle), `streak` (frames in a row it
stayed, 2-6 = 10-60 min), `dist_to_edge_m_approx`, `is_dark`, `frame` (image file name, to look the image up).

## Suggested dashboard pages

1. **Overview map:** bubble map of `cameras`, size = `stop_rate`, colour = `cluster_name`; cards: 61,319 frames,
   289,031 vehicles, 2,034 stop candidates, 100 cameras.
2. **Where:** bar of median `stop_rate` by `cluster_name` (expect about 4.1 / 2.8 / 0.8 / 0.65), scatter of
   `stop_rate` vs `dist_paid_parking_m` (log axis), top-10 camera table.
3. **When:** heat map camera × hour from `camera_hour` (`stops_per_100_frames`), plus a line of all cameras by hour.
   Put `dark_share` on a tooltip: evening frames are darker.
4. **Traffic + model:** `mean_vehicles_per_frame` by hour per type; `model_results` bar of `mae_mean`
   (GRU 1.843 best, historical average 1.934, graph variants 1.85-1.87).
5. **Data quality:** `low_light_pct` per camera; a note that stops are candidates, not confirmed violations.

## Insights you can quote (numbers checked)

1. Old-town / commercial cameras: median 4.07 stops per 100 frames vs 0.65 for outer arterials (≈6×; Kruskal-Wallis p = 0.002).
2. Closer to BMA paid parking means more stopping (Spearman ρ = −0.35, p < 0.001); the only significant feature
   in the regression, which explains R² = 0.18 overall.
3. Per 1,000 vehicles, stopping is lowest at 10:00 (13) and highest 17:00-20:00 (up to 27 at 19:00).
   Caveat: dark frames cluster after 18:00 and may add false stops.
4. A GRU forecast beats the historical average by 4.7% (MAE 1.843 vs 1.934 vehicles per frame); adding a graph
   of neighbouring cameras does not help.
5. Why: after removing the daily pattern, linked cameras correlate no more than random pairs (0.04 vs 0.04);
   kriging cannot predict a new location either. So no interpolated heat map.
6. Image darkness depends on the camera (0-98% dark frames, median 17%), not its location.

## Must say on the dashboard or slides

- "Stop candidate" = stopped near the **auto-drafted road edge**, not a verified red-white (แดงขาว) kerb.
  Not confirmed illegal parking.
- No human labels yet; a 10-minute gap can make two cars in one spot look like one parked car.
- One week of data, 100 cameras.

## Open items (not blocking the dashboard)

- **Red-white kerbs:** if anyone marks them (Pogus's Streamlit geometry editor, line name containing `red_white`),
  re-running takes a minute and gives real แดงขาว stops. Ask Shokul.
- 200 hand labels would give precision / recall for the slides.

## Regenerate (Shokul)

```bash
uv run --no-project --with pandas --with numpy --with scikit-learn python analysis/kerb_parking.py \
  --detections <vehicle_annotations.jsonl> --geometry <geometry dir> --out <dir> --any-kerb
uv run --no-project --with pandas --with numpy python analysis/prep_model_data.py --boxes <dir>/boxes.csv
uv run --no-project --with pandas python analysis/export_powerbi.py --boxes <dir>/boxes.csv
```

Inputs come from branch `vision/streamlit-poc`: `reports/vision_demo/full_dataset/vehicle_annotations.jsonl`
and `reports/vision_demo/full_dataset/camera_*_geometry.json`.
