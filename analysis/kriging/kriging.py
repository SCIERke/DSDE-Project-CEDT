"""Spatial kriging / "virtual cameras": predict a camera's traffic or stop rate from other cameras.

Targets (one value per camera, n = 100):
  traffic    mean vehicles per observed 10-min slot   (analysis/data/model/counts_10min.csv)
  stop_rate  roadside-stop candidates per 100 frames  (analysis/data/model/camera_stop_rate.csv)

Methods, all evaluated two ways:
  loo    leave-one-camera-out
  block  leave-one-out, also dropping every training camera within 500 m of the test camera
         (close cameras often watch the same junction, so plain LOO leaks)

Models are fit on log1p(target) and scored on the original scale (MAE, R2).

Run from the repo root:
  uv run --no-project --with pandas --with numpy --with scipy --with scikit-learn \
      --with matplotlib --with seaborn --with torch python analysis/kriging/kriging.py
"""
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis" / "kriging"
SEED = 42
BLOCK_M = 500

CONTEXT = ["n_roads", "n_bus_stops", "n_subway_entrances", "n_parking", "n_schools", "n_hospitals",
           "n_marketplaces", "n_traffic_signals", "n_crossings", "n_oneway", "max_lanes",
           "max_speed_kmh", "road_width_m", "dist_intersection_m", "dist_vendor_zone_m",
           "dist_paid_parking_m", "dist_traffic_site_m", "traffic_vol", "dist_center_km"]
LOG_COLS = ["dist_intersection_m", "dist_vendor_zone_m", "dist_paid_parking_m", "dist_traffic_site_m"]


# ---------- data ----------

def load():
    prof = pd.read_csv(ROOT / "analysis/data/camera_profile.csv", dtype={"camera_id": str})
    cnt = pd.read_csv(ROOT / "analysis/data/model/counts_10min.csv", dtype={"camera_id": str})
    stop = pd.read_csv(ROOT / "analysis/data/model/camera_stop_rate.csv", dtype={"camera_id": str})
    traffic = cnt[cnt["observed"] == 1].groupby("camera_id")["total"].mean().rename("traffic")
    df = (prof.set_index("camera_id").join(traffic).join(stop.set_index("camera_id")["stop_rate"])
          .reset_index())
    assert df[["traffic", "stop_rate"]].notna().all().all()
    lat0 = np.radians(df["latitude"].mean())
    df["x_km"] = (df["longitude"] - df["longitude"].mean()) * 111.32 * np.cos(lat0)
    df["y_km"] = (df["latitude"] - df["latitude"].mean()) * 110.57
    X = df[CONTEXT].astype(float).copy()
    X[LOG_COLS] = np.log1p(X[LOG_COLS])
    return df, X


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000 * np.arcsin(np.sqrt(a))


# ---------- models: fit(train_idx) -> predict(test_idx), on log1p scale ----------

def m_mean(ctx, tr, te):
    return np.full(len(te), ctx["y"][tr].mean())


def m_idw(ctx, tr, te, k=5, p=2):
    D = ctx["D"][np.ix_(te, tr)]
    out = []
    for row in D:
        nn = np.argsort(row)[:k]
        w = 1 / np.maximum(row[nn], 50) ** p
        out.append((w * ctx["y"][tr][nn]).sum() / w.sum())
    return np.array(out)


def _gp(dims, length=2.0):
    return GaussianProcessRegressor(
        C(1.0) * RBF(length_scale=[length] * dims, length_scale_bounds=(1e-2, 1e3)) + WhiteKernel(0.5),
        normalize_y=True, n_restarts_optimizer=2, random_state=SEED)


def m_gp_coords(ctx, tr, te):
    xy = ctx["xy"]
    return _gp(1).fit(xy[tr], ctx["y"][tr]).predict(xy[te])


def _ctx_matrix(ctx, tr):
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(ctx["X"][tr])
    return pipe


def m_ridge(ctx, tr, te):
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          RidgeCV(alphas=np.logspace(-2, 3, 30)))
    return model.fit(ctx["X"][tr], ctx["y"][tr]).predict(ctx["X"][te])


def m_rf(ctx, tr, te):
    model = make_pipeline(SimpleImputer(strategy="median"),
                          RandomForestRegressor(400, min_samples_leaf=3, random_state=SEED, n_jobs=-1))
    return model.fit(ctx["X"][tr], ctx["y"][tr]).predict(ctx["X"][te])


def m_gp_ard(ctx, tr, te):
    pipe = _ctx_matrix(ctx, tr)
    Z = np.hstack([ctx["xy"] / 3.0, pipe.transform(ctx["X"])])  # coords scaled to ~unit variance
    return _gp(Z.shape[1], 3.0).fit(Z[tr], ctx["y"][tr]).predict(Z[te])


def m_rk(ctx, tr, te):
    """Regression-kriging: RF on context, GP on coordinates for the RF's out-of-bag residuals."""
    rf = make_pipeline(SimpleImputer(strategy="median"),
                       RandomForestRegressor(400, min_samples_leaf=3, random_state=SEED, n_jobs=-1,
                                             oob_score=True))
    rf.fit(ctx["X"][tr], ctx["y"][tr])
    resid = ctx["y"][tr] - rf[-1].oob_prediction_
    gp = _gp(1).fit(ctx["xy"][tr], resid)
    return rf.predict(ctx["X"][te]) + gp.predict(ctx["xy"][te])


class SAGE(torch.nn.Module):
    """Two GraphSAGE-mean layers (self and neighbour-mean weights) and a linear head."""

    def __init__(self, d, h=16):
        super().__init__()
        self.s1, self.n1 = torch.nn.Linear(d, h), torch.nn.Linear(d, h, bias=False)
        self.s2, self.n2 = torch.nn.Linear(h, h), torch.nn.Linear(h, h, bias=False)
        self.head = torch.nn.Linear(h, 1)
        self.drop = torch.nn.Dropout(0.2)

    def forward(self, x, A):
        h = torch.relu(self.s1(x) + self.n1(A @ x))
        h = self.drop(h)
        h = torch.relu(self.s2(h) + self.n2(A @ h))
        return self.head(h).squeeze(-1)


def m_sage(ctx, tr, te, k=6, epochs=300):
    """Transductive GraphSAGE: all cameras are nodes, only training nodes' targets are used.

    Node input = standardised context + coords + neighbour target mean (from training nodes only).
    """
    torch.manual_seed(SEED)
    n = len(ctx["y"])
    D = ctx["D"].copy()
    np.fill_diagonal(D, np.inf)
    A = np.zeros((n, n))
    for i in range(n):
        A[i, np.argsort(D[i])[:k]] = 1
    # neighbour target feature from training nodes only (held-out targets never leak)
    known = np.zeros(n, bool)
    known[tr] = True
    Ak = A * known[None, :]
    nb_y = np.where(Ak.sum(1) > 0, (Ak * ctx["y"][None, :]).sum(1) / np.maximum(Ak.sum(1), 1),
                    ctx["y"][tr].mean())
    pipe = _ctx_matrix(ctx, tr)
    feats = np.hstack([pipe.transform(ctx["X"]), ctx["xy"] / 3.0,
                       ((nb_y - ctx["y"][tr].mean()) / ctx["y"][tr].std())[:, None]])
    x = torch.tensor(feats, dtype=torch.float32)
    An = torch.tensor(A / A.sum(1, keepdims=True), dtype=torch.float32)
    mu, sd = ctx["y"][tr].mean(), ctx["y"][tr].std()
    y = torch.tensor((ctx["y"] - mu) / sd, dtype=torch.float32)
    tr_t = torch.tensor(tr)
    model = SAGE(x.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-3)
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x, An)[tr_t], y[tr_t])
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return model(x, An)[torch.tensor(te)].numpy() * sd + mu


METHODS = {
    "global_mean": m_mean,
    "idw_k5": m_idw,
    "gp_coords": m_gp_coords,
    "ridge_context": m_ridge,
    "rf_context": m_rf,
    "gp_coords+context_ard": m_gp_ard,
    "regression_kriging": m_rk,
    "graphsage_knn6": m_sage,
}


# ---------- evaluation ----------

def evaluate(df, X, target):
    y_raw = df[target].to_numpy(float)
    ctx = {"y": np.log1p(y_raw), "X": X.to_numpy(float), "xy": df[["x_km", "y_km"]].to_numpy(),
           "D": haversine_m(df["latitude"].to_numpy()[:, None], df["longitude"].to_numpy()[:, None],
                            df["latitude"].to_numpy()[None], df["longitude"].to_numpy()[None])}
    n = len(df)
    rows, preds = [], {}
    for scheme in ("loo", "block"):
        for name, fn in METHODS.items():
            p = np.empty(n)
            for i in range(n):
                tr = np.array([j for j in range(n) if j != i
                               and (scheme == "loo" or ctx["D"][i, j] > BLOCK_M)])
                p[i] = fn(ctx, tr, np.array([i]))[0]
            pr = np.clip(np.expm1(p), 0, None)
            preds[(scheme, name)] = pr
            rows.append({"target": target, "cv": scheme, "method": name,
                         "MAE": mean_absolute_error(y_raw, pr), "R2": r2_score(y_raw, pr)})
            print(f"  {target:9s} {scheme:5s} {name:22s} MAE={rows[-1]['MAE']:.3f} R2={rows[-1]['R2']:+.3f}",
                  flush=True)
    return pd.DataFrame(rows), preds, ctx


def grid_map(df, ctx, target, method, results):
    """City map from coordinates only (context is unknown between cameras): GP on lat/lon."""
    gp = _gp(1).fit(ctx["xy"], ctx["y"])
    lat0 = np.radians(df["latitude"].mean())
    lats = np.linspace(df["latitude"].min() - 0.01, df["latitude"].max() + 0.01, 90)
    lons = np.linspace(df["longitude"].min() - 0.01, df["longitude"].max() + 0.01, 110)
    LO, LA = np.meshgrid(lons, lats)
    gx = np.column_stack([((LO - df["longitude"].mean()) * 111.32 * np.cos(lat0)).ravel(),
                          ((LA - df["latitude"].mean()) * 110.57).ravel()])
    mu, sd = gp.predict(gx, return_std=True)
    # distance to nearest camera, to mask areas the model knows nothing about
    dmin = haversine_m(LA.ravel()[:, None], LO.ravel()[:, None],
                       df["latitude"].to_numpy()[None], df["longitude"].to_numpy()[None]).min(1)
    grid = pd.DataFrame({"lat": LA.ravel(), "lon": LO.ravel(), "pred": np.expm1(mu),
                         "pred_low": np.expm1(mu - 1.96 * sd), "pred_high": np.expm1(mu + 1.96 * sd),
                         "std_log": sd, "dist_nearest_camera_m": dmin})
    grid = grid[grid["dist_nearest_camera_m"] <= 3000]
    grid.round(5).to_csv(OUT / f"grid_{target}.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 7))
    Z = np.where(dmin.reshape(LA.shape) <= 3000, np.expm1(mu).reshape(LA.shape), np.nan)
    vmin, vmax = df[target].quantile([0.02, 0.98])  # one scale for surface and cameras
    im = ax.pcolormesh(LO, LA, Z, cmap="magma_r", shading="auto", vmin=vmin, vmax=vmax)
    ax.scatter(df["longitude"], df["latitude"], c=df[target], cmap="magma_r", edgecolor="k", s=40,
               vmin=vmin, vmax=vmax)
    print(f"  map {target}: surface range {np.nanmin(Z):.2f}-{np.nanmax(Z):.2f}, "
          f"camera range {df[target].min():.2f}-{df[target].max():.2f}, "
          f"fitted kernel {gp.kernel_}")
    fig.colorbar(im, ax=ax, label=target)
    ax.set_aspect(1 / np.cos(lat0))
    r = results.query("target == @target and cv == 'block' and method == 'gp_coords'").iloc[0]
    ax.set(title=f"Virtual cameras: {target} (GP on coordinates only)\n"
                 f"block-CV MAE {r.MAE:.2f}, R2 {r.R2:+.2f}; masked > 3 km from a camera",
           xlabel="longitude", ylabel="latitude")
    fig.savefig(OUT / f"map_{target}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    df, X = load()
    print(f"{len(df)} cameras; pairs within {BLOCK_M} m: "
          f"{int(((haversine_m(df.latitude.values[:, None], df.longitude.values[:, None], df.latitude.values[None], df.longitude.values[None]) < BLOCK_M).sum() - len(df)) / 2)}")
    all_res, all_pred = [], {}
    for target in ("traffic", "stop_rate"):
        res, preds, ctx = evaluate(df, X, target)
        all_res.append(res)
        for (scheme, name), p in preds.items():
            all_pred[f"{target}|{scheme}|{name}"] = p
        grid_map(df, ctx, target, "gp_coords", res)
    results = pd.concat(all_res)
    results.round(4).to_csv(OUT / "results.csv", index=False)
    pd.DataFrame(all_pred, index=df["camera_id"]).assign(
        traffic=df["traffic"].values, stop_rate=df["stop_rate"].values).round(4).to_csv(OUT / "loo_predictions.csv")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, target in zip(axes, ("traffic", "stop_rate")):
        sub = results[results["target"] == target].pivot(index="method", columns="cv", values="MAE")
        sub = sub.loc[list(METHODS)]
        sub[["loo", "block"]].plot.barh(ax=ax, color=["#30638e", "#edae49"])
        ax.axvline(sub.loc["global_mean", "block"], ls="--", c="grey", lw=1)
        ax.set(title=f"{target}: MAE per method (lower is better)", xlabel="MAE", ylabel="")
        ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(OUT / "mae_by_method.png", dpi=150)
    print(results.pivot_table(index=["target", "method"], columns="cv", values=["MAE", "R2"]).round(3))


if __name__ == "__main__":
    main()
