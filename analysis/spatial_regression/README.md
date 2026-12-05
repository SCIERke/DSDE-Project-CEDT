# Spatial regression: what explains a camera's roadside-stopping rate?

Script: [spatial_regression.py](spatial_regression.py) · numbers: [results.json](results.json) · figures: [figures/](figures/)

```bash
uv run --no-project --with pandas --with numpy --with scipy --with scikit-learn --with statsmodels \
  --with matplotlib --with seaborn --with libpysal --with esda --with spreg \
  python analysis/spatial_regression/spatial_regression.py
```

## Setup

- **Target:** `stop_rate` = clean stop candidates per 100 frames per camera (`analysis/data/model/camera_stop_rate.csv`),
  modelled as `log1p(stop_rate)`. 100 cameras; median 1.8, mean 3.3, max 19.6; 17 cameras have 0.
- **Features** (standardised): log distance to paid parking (vendor-zone distance dropped, rho 0.84 with it),
  log bus stops, log `traffic_vol`, log distance to Siam, log `n_roads`, road width, and `low_light_pct` as a
  control. 8 cameras had a NULL (bus stops / roads / road width), median-imputed with a `missing_any` flag.
- **Spatial weights:** 6 nearest neighbours, and a 2 km distance band, on projected coordinates.

## Findings

1. **Closer to paid on-street parking means more roadside stopping.** It is the only feature significant
   at 5% in OLS (−0.23 per SD of log distance, HC3 p = 0.046). `n_roads` (+0.16, p = 0.09) and
   `low_light_pct` (+0.16, p = 0.08) are borderline; road width, bus stops, `traffic_vol` and distance to
   the centre add nothing once the others are in.
2. **The model explains little.** OLS R² = 0.18 (adjusted 0.11). Out of sample it barely beats predicting the
   mean: OLS cross-validated R² ≈ 0.01-0.04; a random forest does a bit better (R² 0.12 with 10-fold CV, 0.15
   leave-one-out; MAE 2.62 against 2.82 for the mean). Context sets the *risk level* of an area, but most of
   the camera-to-camera difference comes from things the static features do not capture (camera angle, kerb
   use, shops).
3. **Stopping is spatially clustered, but the features explain the clustering.** The raw stop rate has
   positive Moran's I (kNN-6: I = 0.12, p = 0.013; 2 km band: I = 0.13, p = 0.008): high-stop cameras sit near
   each other (old town). OLS residuals show none (I = −0.03, p = 0.36), so the spatial pattern is accounted
   for by the features, chiefly paid-parking distance.
4. **Spatial models are not needed.** Spatial lag rho = 0.04 (p = 0.81); spatial error lambda = −0.35
   (p = 0.10). AIC: OLS 249.9, lag 251.8, error 248.7, a difference too small to matter. The robust LM tests
   are borderline (p ≈ 0.03-0.04) but the non-robust ones are not (p > 0.5), so plain OLS is the honest choice.
5. **Random forest importance** puts road width first (0.23), then paid-parking distance (0.17), low light
   (0.17) and `n_roads` (0.16). Road width matters non-linearly even though its linear effect is flat.

GWR/MGWR was not fitted: with 100 cameras and a weak global signal (R² 0.18), local coefficients would be
mostly noise.

## Caveats

- Stop candidates are a **proxy**: vehicles that stay within ~0.5 m of an auto-drafted road edge for 2-6
  frames (10-60 min). They are not checked against red-white kerbs and include queues and look-alike cars at
  ~10-minute frame spacing.
- `low_light_pct` is borderline positive: dark cameras may produce more false stationary boxes. Keep it as a
  control and treat dark cameras' rates with care.
- n = 100, cross-sectional, one week of data. Associations, not causes.

## Figures

- `figures/coefficients.png`: OLS standardised coefficients with 95% CI.
- `figures/residual_map.png`: OLS residuals on the map, with Moran's I.
- `figures/observed_vs_predicted.png`: leave-one-out predictions, OLS against random forest.
