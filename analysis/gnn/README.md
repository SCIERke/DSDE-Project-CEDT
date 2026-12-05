# Spatio-temporal GNN: forecasting vehicles per frame, 10-60 min ahead

## Question

Does knowing what is happening at *other* cameras (nearby, or upstream on the same road) help forecast
traffic at a camera, compared with that camera's own history?

## Setup

- **Data:** `analysis/data/model/counts_10min.csv`: 100 cameras × 10-min slots, 06:00-20:50, 25-31 Aug 2026.
  Value = mean YOLO vehicles per frame (confidence ≥ 0.35). 96.8% of slots observed.
- **Task:** last 12 slots (2 h) → next 6 slots (10-60 min), all cameras at once.
- **Split by day** (each day is its own sequence; no images 21:00-06:00): train Mon 25, Tue 26, Fri 29, Sat 30;
  validate Wed 27; test Thu 28 and Sun 31 (one weekday, one weekend day).
- **Graphs** ([build_graphs.py](build_graphs.py)):
  - `knn`: 4 nearest cameras by distance (Gaussian weight, σ = 0.83 km).
  - `flow`: directed upstream → downstream links parsed from the Thai descriptions ("รถมาจากแยก X"
    links the cameras at junction X to this camera) plus same-junction links. 55 edges covering 35 cameras,
    because `cctv_info.csv` truncates the descriptions. Review the links in `flow_edges.csv`.
  - `adaptive`: adjacency learned from node embeddings (Graph WaveNet style).
- **Model** ([train.py](train.py)): each 10-min step mixes a camera's features with its neighbours' (one
  graph-conv per support, both directions for `flow`), then a GRU shared across cameras, then a head that
  predicts the deviation from the historical average. Inputs per step: count, historical average, their
  difference, observed flag, dark-frame share, time of day, weekend flag. Early stopping on validation; 3 seeds.

## Results (test days, MAE in vehicles per frame; mean ± sd over 3 seeds)

| Model | MAE | RMSE | MAE @10 min | MAE @60 min |
|---|---|---|---|---|
| Historical average (camera × slot × weekday/weekend) | 1.934 | 2.691 | 1.961 | 1.909 |
| Persistence (last value) | 2.018 | 2.926 | 1.917 | 2.080 |
| **GRU, no graph** | **1.843 ± 0.003** | **2.597** | **1.841** | **1.838** |
| Graph-GRU, adaptive | 1.853 ± 0.011 | 2.609 | 1.847 | 1.847 |
| Graph-GRU, kNN | 1.854 ± 0.016 | 2.606 | 1.858 | 1.848 |
| Graph-GRU, flow | 1.860 ± 0.010 | 2.609 | 1.859 | 1.856 |
| Graph-GRU, kNN + flow | 1.869 ± 0.005 | 2.616 | 1.873 | 1.861 |

Full numbers: `results.csv`, `results_by_seed.csv`; per camera: `per_camera_mae.csv`.

## Findings

1. **Learning from recent history helps:** every learned model beats the historical average by 3-5%
   and persistence by about 9%.
2. **The graph does not help.** The plain GRU is best and most stable; all graph versions are equal or
   slightly worse, and the gaps are within about 1-2 seed standard deviations.
3. **Why** ([neighbour_correlation.py](neighbour_correlation.py), `neighbour_correlation.csv`): after removing
   each camera's daily pattern, linked cameras move together no more than random pairs:

   | Pair type | Mean residual correlation |
   |---|---|
   | Random pairs | 0.036 |
   | kNN neighbours | 0.043 |
   | Flow upstream → downstream | 0.045 |
   | Flow, 10-min lag | 0.025 |
   | Same junction | 0.085 |

   There is no shared spatial signal for the graph to pass on. A snapshot every ~10 minutes, at ~4 vehicles per
   frame, is too coarse and noisy to see a traffic wave travel between cameras 0.5-2 km apart. This agrees with
   the kriging result (`analysis/kriging/`): cameras < 500 m apart barely agree on level either.

## Caveats

- One week of data, 4 training days: a small sample for a neural model; results are close and seed-dependent.
- Counts are YOLO detections on single frames (no human labels); dark frames under-count.
- The flow graph is partial (35 / 100 cameras) because descriptions are truncated.
- What would make a graph useful: denser sampling (every 1 min or video), counts per direction or lane, and a
  complete road graph (e.g. OSM routing between cameras).

## Reproduce

```bash
# 1. boxes.csv from the full annotation export (see analysis/kerb_parking.py)
uv run --no-project --with pandas --with numpy --with scikit-learn python analysis/kerb_parking.py \
  --detections <vehicle_annotations.jsonl> --geometry <full_dataset geometry dir> --out <dir> --any-kerb
# 2. modelling tables
uv run --no-project --with pandas --with numpy python analysis/prep_model_data.py --boxes <dir>/boxes.csv
# 3. graphs, training (~8 min on a laptop CPU), correlation check
uv run --no-project --with pandas --with numpy python analysis/gnn/build_graphs.py
uv run --no-project --with pandas --with numpy --with torch python analysis/gnn/train.py
cd analysis/gnn && uv run --no-project --with pandas --with numpy --with torch python neighbour_correlation.py
```
