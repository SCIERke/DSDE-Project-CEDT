# Spatial kriging / "virtual cameras"

Question: can we predict a camera's traffic or roadside-stopping rate from **other cameras** (spatial
interpolation) and/or from its **surroundings** (OSM/BMA context), so we could estimate places with no camera?

Short answer: **no, not at the camera level with this data.** Neither target has usable spatial
autocorrelation, and context explains only a little. This is a negative result worth reporting, and it
tells us what the dashboard map can and cannot show.

## Run

```bash
uv run --no-project --with pandas --with numpy --with scipy --with scikit-learn \
    --with matplotlib --with seaborn --with torch python analysis/kriging/kriging.py
```

About 7 minutes on a laptop CPU, mostly from the 2 × 100 GraphSAGE fits.

## Data

| Target | Definition | Source |
|---|---|---|
| `traffic` | mean vehicles (conf ≥ 0.35) per observed 10-min slot | `analysis/data/model/counts_10min.csv` |
| `stop_rate` | clean roadside-stop candidates per 100 frames | `analysis/data/model/camera_stop_rate.csv` |

Context: 19 OSM/BMA features from `analysis/data/camera_profile.csv` (distances log-transformed,
NULLs median-imputed inside each fold). Models are fit on `log1p(target)` and scored on the original scale.

## Validation

- **LOO:** leave one camera out.
- **Block:** leave one camera out **and** drop every training camera within 500 m of it. 49 camera pairs are
  closer than 500 m (often the same junction, other approach), so plain LOO is optimistic.

Note: `global_mean` has a negative R² because the mean is taken on the log scale (a geometric mean) and
the targets are right-skewed. It is the reference to beat, not a broken model.

## Results (MAE, lower is better; R²)

| Method | traffic MAE (LOO / block) | traffic R² block | stop_rate MAE (LOO / block) | stop_rate R² (LOO / block) |
|---|---|---|---|---|
| global_mean | 1.58 / 1.58 | −0.08 | 2.85 / 2.85 | −0.13 / −0.13 |
| idw_k5 | 1.82 / 1.73 | −0.24 | 2.82 / 2.94 | −0.01 / −0.15 |
| gp_coords | 1.53 / 1.58 | −0.08 | 2.66 / 2.85 | +0.05 / −0.13 |
| ridge_context | 1.58 / 1.58 | −0.02 | 2.75 / 2.76 | −0.05 / −0.07 |
| rf_context | 1.59 / 1.61 | −0.11 | 2.61 / 2.74 | +0.08 / −0.08 |
| gp_coords+context_ard | 1.58 / **1.53** | **+0.05** | 2.54 / 2.76 | +0.08 / −0.12 |
| regression_kriging | 1.62 / 1.61 | −0.10 | 2.64 / 2.74 | 0.00 / −0.09 |
| graphsage_knn6 | 1.91 / 1.90 | −0.48 | **2.44** / **2.71** | **+0.21** / −0.01 |

Full table: `results.csv`; per-camera predictions: `loo_predictions.csv`; chart: `mae_by_method.png`.

## Findings

1. **No spatial autocorrelation at camera spacing.** Cameras under 500 m apart barely agree (Spearman
   0.05 for traffic, 0.16 for stop rate, 49 pairs). The GP fitted on coordinates learns a length-scale of
   about 20 m, so between cameras it falls back to the mean. Inverse-distance weighting is no better than the global mean (worse in 3 of 4 settings).
   A camera's numbers depend on what it looks at (angle, zoom, which approach of the junction), not
   on where it is.
2. **Traffic is not predictable from location or surroundings.** The best block-CV model (GP on
   coordinates + context) reaches R² = +0.05, which is noise level.
3. **Stop rate has a weak signal that does not survive spatial blocking.** GraphSAGE on a 6-nearest-neighbour
   graph is the best under plain LOO (MAE 2.44, R² 0.21), but under block CV it drops to R² ≈ 0. Most of
   its gain came from very close cameras (same junction), so it does not generalise to a new location.
   This fits the EDA: stop rate differs between camera *typologies* on average (Kruskal-Wallis p = 0.002;
   rho = −0.35 with distance to paid parking), but that group-level effect is too weak to predict a single
   camera.
4. **GNNs do not help with 100 nodes.** GraphSAGE is the worst method for traffic and only wins on stop rate
   in the leaky LOO setting. More cameras, or a road-network graph rather than straight-line kNN,
   would be needed.

## Maps (`map_traffic.png`, `map_stop_rate.png`, `grid_*.csv`)

The grid CSVs (`lat, lon, pred, pred_low, pred_high, std_log, dist_nearest_camera_m`, cells within 3 km
of a camera) use the **coordinates-only GP**, because context features are unknown between cameras.
Given finding 1, the surface is **flat at the city mean** with small bumps at the cameras themselves.
**Do not present it as a risk map.** For the dashboard, show the per-camera values as points
(and typology averages) instead. The grid files are kept so the negative result can be shown.

## Caveats

- n = 100 cameras, one week (25–31 Aug 2026). Every R² here has wide uncertainty.
- `stop_rate` comes from candidates built on auto-drafted road edges (not red-white kerbs) with no labels;
  see `analysis/kerb_parking.py`. Errors in that step are noise in this target.
- Vehicle counts under-count on dark cameras; mean traffic is not corrected for that.
- GraphSAGE: 2 layers, 16 hidden units, 300 epochs, fixed seed, no tuning (tuning on 100 points would
  overfit the CV). The neighbour-target input uses training nodes only, so held-out targets never leak.
