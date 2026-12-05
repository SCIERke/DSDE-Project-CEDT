"""Spatial regression: which surroundings explain a camera's roadside-stopping rate?

Target: stop_rate (clean stop candidates per 100 frames, analysis/data/model/camera_stop_rate.csv),
modelled as log1p(stop_rate). Features from analysis/data/camera_profile.csv.

Steps: OLS (HC3 robust SEs) -> Moran's I on residuals (kNN k=6, distance band) -> spatial lag /
spatial error (spreg ML) if residuals are spatially correlated -> 10-fold and leave-one-out CV of
OLS vs random forest. Figures in figures/, numbers in results.json.

Run from the repo root:
  uv run --no-project --with pandas --with numpy --with scipy --with scikit-learn --with statsmodels \
    --with matplotlib --with seaborn --with libpysal --with esda --with spreg \
    python analysis/spatial_regression/spatial_regression.py
"""
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from esda.moran import Moran
from libpysal.weights import DistanceBand, KNN
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import spreg

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

rate = pd.read_csv(ROOT / "analysis/data/model/camera_stop_rate.csv", dtype={"camera_id": str})
prof = pd.read_csv(ROOT / "analysis/data/camera_profile.csv", dtype={"camera_id": str})
df = prof.merge(rate, on="camera_id", validate="one_to_one")
assert len(df) == 100
df["y"] = np.log1p(df["stop_rate"])

# Non-redundant set: dist_paid_parking_m kept, dist_vendor_zone_m dropped (rho 0.84).
LOG = ["dist_paid_parking_m", "n_bus_stops", "traffic_vol", "dist_center_km", "n_roads"]
LIN = ["road_width_m", "low_light_pct"]
X = pd.DataFrame(index=df.index)
for c in LOG:
    X[f"log_{c}"] = np.log1p(df[c])
for c in LIN:
    X[c] = df[c]
na_cols = [c for c in X if X[c].isna().any()]
X["missing_any"] = X[na_cols].isna().any(axis=1).astype(int)
X = X.fillna(X.median())
FEATS = list(X.columns)
Z = (X - X.mean()) / X.std()  # standardised: coefficients comparable
Z["missing_any"] = X["missing_any"]  # keep indicator as 0/1

res = {"n": len(df), "features": FEATS, "imputed_for": na_cols,
       "n_imputed_rows": int(X["missing_any"].sum()),
       "stop_rate": df["stop_rate"].describe().round(2).to_dict(),
       "zero_rate_cameras": int((df["stop_rate"] == 0).sum())}

# ---- OLS ----
ols = sm.OLS(df["y"], sm.add_constant(Z)).fit(cov_type="HC3")
print(ols.summary())
coef = pd.DataFrame({"coef": ols.params, "ci_lo": ols.conf_int()[0], "ci_hi": ols.conf_int()[1],
                     "p": ols.pvalues}).drop("const")
res["ols"] = {"r2": ols.rsquared, "adj_r2": ols.rsquared_adj, "aic": ols.aic,
              "coef": coef.round(4).to_dict("index")}

# ---- Moran's I ----
coords = df[["longitude", "latitude"]].to_numpy()
# project to metres (equirectangular, fine at city scale)
xy = np.column_stack([coords[:, 0] * 111_320 * np.cos(np.radians(13.75)), coords[:, 1] * 110_574])
w_knn = KNN.from_array(xy, k=6); w_knn.transform = "r"
w_band = DistanceBand.from_array(xy, threshold=2000, binary=True, silence_warnings=True); w_band.transform = "r"
res["moran"] = {}
for name, w in [("knn6", w_knn), ("band_2km", w_band)]:
    for what, v in [("y", df["y"].to_numpy()), ("ols_resid", ols.resid.to_numpy())]:
        m = Moran(v, w, permutations=999)
        res["moran"][f"{name}_{what}"] = {"I": m.I, "p_sim": m.p_sim}
        print(f"Moran {name} {what}: I={m.I:.3f} p={m.p_sim:.3f}")
res["moran"]["band_2km_islands"] = len(w_band.islands)

# ---- spatial lag / error (ML) ----
yv = df[["y"]].to_numpy()
Xv = Z.to_numpy()
lag = spreg.ML_Lag(yv, Xv, w=w_knn, name_x=FEATS, name_y="log1p_stop_rate")
err = spreg.ML_Error(yv, Xv, w=w_knn, name_x=FEATS, name_y="log1p_stop_rate")
res["spatial_lag"] = {"rho": float(lag.rho), "rho_p": float(lag.z_stat[-1][1]),
                      "aic": float(lag.aic), "pseudo_r2": float(lag.pr2)}
res["spatial_error"] = {"lambda": float(err.lam), "lambda_p": float(err.z_stat[-1][1]),
                        "aic": float(err.aic), "pseudo_r2": float(err.pr2)}
# OLS AIC on the same ML basis via spreg
ols_sp = spreg.OLS(yv, Xv, w=w_knn, spat_diag=True, moran=True, name_x=FEATS)
res["ols_spreg"] = {"aic": float(ols_sp.aic),
                    "lm_lag": list(map(float, ols_sp.lm_lag)), "lm_error": list(map(float, ols_sp.lm_error)),
                    "rlm_lag": list(map(float, ols_sp.rlm_lag)), "rlm_error": list(map(float, ols_sp.rlm_error))}
print("AIC OLS/lag/error:", ols_sp.aic, lag.aic, err.aic)

# ---- predictive CV ----
models = {"ols": make_pipeline(StandardScaler(), LinearRegression()),
          "random_forest": RandomForestRegressor(n_estimators=500, min_samples_leaf=3, random_state=0)}
res["cv"] = {}
preds = {}
for name, mdl in models.items():
    for cvname, cv in [("kfold10", KFold(10, shuffle=True, random_state=0)), ("loo", LeaveOneOut())]:
        p = cross_val_predict(mdl, X, df["y"], cv=cv)
        res["cv"][f"{name}_{cvname}"] = {"r2": r2_score(df["y"], p), "mae_log": mean_absolute_error(df["y"], p),
                                        "mae_rate": mean_absolute_error(df["stop_rate"], np.expm1(p))}
        if cvname == "loo":
            preds[name] = p
p0 = np.full(len(df), df["y"].mean())
res["cv"]["mean_baseline_mae_rate"] = mean_absolute_error(df["stop_rate"], np.expm1(p0))
rf = models["random_forest"].fit(X, df["y"])
res["rf_importance"] = dict(sorted(zip(FEATS, rf.feature_importances_.round(3)), key=lambda t: -t[1]))
print(json.dumps(res["cv"], indent=1))

# ---- figures ----
c = coef.sort_values("coef")
fig, ax = plt.subplots(figsize=(7, 4.5))
colors = ["#d1495b" if p < 0.05 else "#9aa5b1" for p in c["p"]]
ax.errorbar(c["coef"], range(len(c)), xerr=[c["coef"] - c["ci_lo"], c["ci_hi"] - c["coef"]],
            fmt="none", ecolor="#555", capsize=3)
ax.scatter(c["coef"], range(len(c)), c=colors, zorder=3, s=45)
ax.set_yticks(range(len(c)), c.index)
ax.axvline(0, c="k", lw=0.8)
ax.set(title=f"OLS on log1p(stop rate), standardised coefs, 95% CI (HC3)\nR² = {ols.rsquared:.2f}; red = p < 0.05",
       xlabel="effect of +1 SD")
fig.savefig(FIG / "coefficients.png", dpi=150, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(6.5, 6))
v = np.abs(ols.resid).max()
sc = ax.scatter(df["longitude"], df["latitude"], c=ols.resid, cmap="RdBu_r", vmin=-v, vmax=v, s=60, edgecolor="k", lw=0.3)
fig.colorbar(sc, ax=ax, label="OLS residual (log1p stop rate)")
m = res["moran"]["knn6_ols_resid"]
ax.set(title=f"OLS residuals; Moran's I (kNN-6) = {m['I']:.2f}, p = {m['p_sim']:.3f}", xlabel="longitude", ylabel="latitude")
ax.set_aspect(1 / np.cos(np.radians(13.75)))
fig.savefig(FIG / "residual_map.png", dpi=150, bbox_inches="tight")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
for ax, name in zip(axes, ["ols", "random_forest"]):
    ax.scatter(np.expm1(preds[name]), df["stop_rate"], s=30, alpha=0.8)
    lim = [0, df["stop_rate"].max() * 1.05]
    ax.plot(lim, lim, "k--", lw=0.8)
    r = res["cv"][f"{name}_loo"]
    ax.set(title=f"{name} (leave-one-out): R² = {r['r2']:.2f} (log scale)", xlabel="predicted stop rate",
           ylabel="observed stop rate")
fig.savefig(FIG / "observed_vs_predicted.png", dpi=150, bbox_inches="tight")


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return round(float(o), 4)
    if isinstance(o, np.integer):
        return int(o)
    return o


(HERE / "results.json").write_text(json.dumps(clean(res), indent=2))
print("wrote", HERE / "results.json")
