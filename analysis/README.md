# Analysis: EDA of cameras, context and image quality

Notebook: [eda.ipynb](eda.ipynb) (source: [eda.py](eda.py), jupytext percent format; edit the `.py` and re-sync).

## Run

```bash
cd analysis
uv run --no-project --with jupytext --with nbconvert --with ipykernel --with pandas --with pyarrow \
  --with matplotlib --with seaborn --with scikit-learn --with scipy \
  bash -c "jupytext --to ipynb eda.py -o eda.ipynb && jupyter nbconvert --to notebook --execute --inplace eda.ipynb"
```

## Inputs

- `data/gold_features.parquet`: DE pipeline output, one row per camera (OSM + BMA context).
- `analysis/data/camera_image_quality.csv`: copy of `reports/vision_demo/full_dataset/camera_eda.csv` from
  the `vision/streamlit-poc` branch (scan of all 61,319 images).

## Outputs (for the dashboard and the slides)

- `analysis/data/camera_profile.csv`: one row per camera with context, `cluster_name` typology,
  `dist_center_km`, `low_light_pct`. Load it into Power BI: map on latitude/longitude, slicer on `cluster_name`.
- `analysis/data/cluster_profile.csv`: median profile per typology.
- `analysis/figures/01-10_*.png`.

## Key findings

1. **Data is complete and balanced.** 100 cameras, 604-631 images each, none unreadable. Only cameras 123
   and 36 lack OSM features (Overpass failed); `max_lanes` / `road_width_m` are NULL for 8 cameras.
2. **Mainly arterial-road junction cameras.** Median 4 lanes, ~31 m registered width, 50-60 km/h limits;
   64% are within 300 m of a BMA intersection.
3. **BMA parking and vendor layers are redundant and sparse.** Distances to paid parking and vendor zones
   correlate at rho = 0.84; only 21% / 8% of cameras are within 300 m of one. Paid parking is on narrower
   inner streets (rho = 0.70 between distance to paid parking and road width).
4. **`traffic_vol` is coarse.** 17 distinct values (nearest of a few survey junctions), highest around
   Silom/Sathorn and falling with distance from Siam (rho = -0.63).
5. **Four camera typologies:** Outer arterial (29), Wide inner arterial (27), Old town / commercial (24),
   Signalised junction (20). Silhouette is low (~0.15), so this is a stratification aid, not natural clusters.
6. **Low-light is a camera property, not a location property.** 0-98% of a camera's frames are flagged
   (median 17%), unrelated to any context feature or typology (Kruskal-Wallis p = 0.60). Vehicle counts
   from the CV step must be quality-controlled per camera, or dark cameras will look like quiet roads.

## Waiting on

Per-image detections from the CV step (`camera_id`, `time`, `vehicle_count`, per class), joined with
`valid_images.csv` from `cleaning/run_cleaning.py`. Planned analyses are in section 8 of the notebook.
