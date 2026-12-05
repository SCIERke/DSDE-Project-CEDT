"""Spatio-temporal GNN: forecast vehicles per frame at every camera, 10-60 min ahead.

Data   : analysis/data/model/counts_10min.csv (camera x 10-min slot, 06:00-20:50, 7 days).
Target : `total` = mean vehicles per frame in the slot (YOLO, conf >= 0.35).
Task   : from the last 12 slots (2 h), predict the next 6 slots (10..60 min).
Split  : each day is its own sequence (no frames 21:00-06:00). Train Mon/Tue/Fri/Sat (25, 26, 29, 30
         Aug), validate Wed 27, test Thu 28 + Sun 31 (one weekday, one weekend day).

Models (all predict the deviation from the historical average HA, on per-camera standardised scale):
  ha          per camera x slot-of-day x weekday/weekend mean of the train days (no learning)
  persistence last observed value carried forward
  gru         GRU per camera, weights shared, no graph
  gcn_<g>     graph-GRU: each step mixes a camera's input with its neighbours' (graph g) before the GRU.
              g in knn (distance), flow (upstream links from descriptions, both directions),
              knnflow (both), adaptive (adjacency learned from node embeddings, Graph WaveNet style)
Metrics: MAE / RMSE in vehicles per frame on observed test slots, per horizon; 3 seeds.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
T_IN, T_OUT = 12, 6
TRAIN_DAYS = ["2026-08-25", "2026-08-26", "2026-08-29", "2026-08-30"]
VAL_DAYS = ["2026-08-27"]
TEST_DAYS = ["2026-08-28", "2026-08-31"]
SEEDS = [0, 1, 2]
torch.set_num_threads(4)

# ---------------- data ----------------
g = np.load(HERE / "graphs.npz")
ids = [str(x) for x in g["ids"]]
c = pd.read_csv(ROOT / "analysis" / "data" / "model" / "counts_10min.csv", dtype={"camera_id": str},
                parse_dates=["slot"])
c["day"] = c["slot"].dt.strftime("%Y-%m-%d")
c["tod"] = (c["slot"].dt.hour * 60 + c["slot"].dt.minute - 360) // 10  # 0..89
c["weekend"] = (c["slot"].dt.day_of_week >= 5).astype(int)
days = sorted(c["day"].unique())
S = 90
N = len(ids)


def cube(col):
    p = c.pivot_table(index=["day", "tod"], columns="camera_id", values=col, dropna=False)
    p = p.reindex(pd.MultiIndex.from_product([days, range(S)]), columns=ids)
    return p.to_numpy().reshape(len(days), S, N)


Y = cube("total")                    # (D, S, N) NaN where unobserved
DARK = np.nan_to_num(cube("dark"))
OBS = ~np.isnan(Y)
day_idx = {d: i for i, d in enumerate(days)}
WEEKEND = np.array([pd.Timestamp(d).day_of_week >= 5 for d in days])
tr = [day_idx[d] for d in TRAIN_DAYS]
va = [day_idx[d] for d in VAL_DAYS]
te = [day_idx[d] for d in TEST_DAYS]

# historical average from train days: camera x tod x daytype, fallback camera x tod, then camera
with np.errstate(all="ignore"):
    ha_all = np.nanmean(Y[tr], axis=0)                          # (S, N)
    ha_type = {w: np.nanmean(Y[[d for d in tr if WEEKEND[d] == w]], axis=0) for w in (False, True)}
    cam_mean = np.nanmean(Y[tr], axis=(0, 1))
ha_all = np.where(np.isnan(ha_all), cam_mean[None], ha_all)
HA = np.stack([np.where(np.isnan(ha_type[WEEKEND[d]]), ha_all, ha_type[WEEKEND[d]]) for d in range(len(days))])
mu = cam_mean
sd = np.nanstd(Y[tr], axis=(0, 1)) + 1e-3

Z = (np.where(OBS, Y, HA) - mu) / sd            # standardised, gaps filled with HA
ZHA = (HA - mu) / sd
tod_sin = np.sin(2 * np.pi * np.arange(S) / S)
tod_cos = np.cos(2 * np.pi * np.arange(S) / S)


def windows(day_ids):
    X, H, T, M, R = [], [], [], [], []
    for d in day_ids:
        for t0 in range(0, S - T_IN - T_OUT + 1):
            ti, to = slice(t0, t0 + T_IN), slice(t0 + T_IN, t0 + T_IN + T_OUT)
            feats = np.stack([Z[d, ti], ZHA[d, ti], Z[d, ti] - ZHA[d, ti], OBS[d, ti].astype(float), DARK[d, ti],
                              np.repeat(tod_sin[ti, None], N, 1), np.repeat(tod_cos[ti, None], N, 1),
                              np.full((T_IN, N), float(WEEKEND[d]))], axis=-1)          # (T_IN, N, F)
            X.append(feats)
            H.append(ZHA[d, to].T)                                                    # (N, T_OUT)
            T.append(((np.where(OBS[d, to], Y[d, to], 0) - mu) / sd).T)
            M.append(OBS[d, to].T)
            R.append(Y[d, to].T)
    f = lambda a, dt=torch.float32: torch.tensor(np.array(a), dtype=dt)
    return f(X), f(H), f(T), f(M, torch.bool), np.array(R)


DATA = {k: windows(v) for k, v in (("train", tr), ("val", va), ("test", te))}
F = DATA["train"][0].shape[-1]


def norm_adj(A):
    A = A + np.eye(len(A))
    return torch.tensor(A / A.sum(1, keepdims=True), dtype=torch.float32)


SUPPORTS = {
    "knn": [norm_adj(g["knn"])],
    "flow": [norm_adj(g["flow"]), norm_adj(g["flow"].T)],
    "knnflow": [norm_adj(g["knn"]), norm_adj(g["flow"]), norm_adj(g["flow"].T)],
}


# ---------------- models ----------------
class GraphGRU(nn.Module):
    def __init__(self, supports=None, adaptive=False, hidden=32, emb=8):
        super().__init__()
        self.supports = supports or []
        self.adaptive = adaptive
        n_sup = len(self.supports) + int(adaptive)
        if adaptive:
            self.e1 = nn.Parameter(torch.randn(N, emb) * 0.1)
            self.e2 = nn.Parameter(torch.randn(N, emb) * 0.1)
        self.inp = nn.Linear(F * (1 + n_sup), hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + T_OUT, hidden), nn.ReLU(), nn.Linear(hidden, T_OUT))
        self.drop = nn.Dropout(0.1)

    def adj(self):
        sup = list(self.supports)
        if self.adaptive:
            sup.append(torch.softmax(torch.relu(self.e1 @ self.e2.T), dim=1))
        return sup

    def forward(self, x, ha):            # x (B, T, N, F), ha (B, N, T_OUT)
        parts = [x] + [torch.einsum("nm,btmf->btnf", A, x) for A in self.adj()]
        h = torch.relu(self.inp(torch.cat(parts, -1)))             # (B, T, N, H)
        B, T, Nn, Hd = h.shape
        _, last = self.gru(self.drop(h).permute(0, 2, 1, 3).reshape(B * Nn, T, Hd))
        last = last[-1].reshape(B, Nn, Hd)
        return ha + self.head(torch.cat([last, ha], -1))           # residual on HA


def train_model(model, seed, epochs=300, patience=30, lr=3e-3):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    Xtr, Htr, Ttr, Mtr, _ = DATA["train"]
    Xva, Hva, Tva, Mva, _ = DATA["val"]
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), 32):
            b = perm[i:i + 32]
            loss = (model(Xtr[b], Htr[b]) - Ttr[b]).abs()[Mtr[b]].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = (model(Xva, Hva) - Tva).abs()[Mva].mean().item()
        if v < best - 1e-4:
            best, bad, best_state = v, 0, {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, ep + 1


def metrics(pred_z, split="test"):
    _, _, _, M, R = DATA[split]
    pred = pred_z * sd[None, :, None] + mu[None, :, None]
    M = M.numpy()
    out = {}
    for h in range(T_OUT):
        e = (pred[..., h] - R[..., h])[M[..., h]]
        out[f"mae_{(h + 1) * 10}min"] = float(np.abs(e).mean())
    e = (pred - R)[M]
    out["mae"] = float(np.abs(e).mean())
    out["rmse"] = float(np.sqrt((e ** 2).mean()))
    return out, pred


def main():
    rows, preds = [], {}
    Xte, Hte, *_ = DATA["test"]
    # baselines
    m, p = metrics(Hte.numpy())
    rows.append({"model": "ha", "seed": 0, **m}); preds["ha"] = p
    last = Xte[:, -1, :, 0].numpy()[..., None].repeat(T_OUT, -1)
    m, p = metrics(last)
    rows.append({"model": "persistence", "seed": 0, **m}); preds["persistence"] = p

    configs = {"gru": dict(), "gcn_knn": dict(supports=SUPPORTS["knn"]),
               "gcn_flow": dict(supports=SUPPORTS["flow"]), "gcn_knnflow": dict(supports=SUPPORTS["knnflow"]),
               "gcn_adaptive": dict(adaptive=True)}
    for name, kw in configs.items():
        for seed in SEEDS:
            torch.manual_seed(seed)
            model, n_ep = train_model(GraphGRU(**kw), seed)
            with torch.no_grad():
                m, p = metrics(model(Xte, Hte).numpy())
            rows.append({"model": name, "seed": seed, "epochs": n_ep, **m})
            preds.setdefault(name, []).append(p)
            print(f"{name:13s} seed {seed}: MAE {m['mae']:.3f}  RMSE {m['rmse']:.3f}  ({n_ep} epochs)", flush=True)
            if name == "gcn_adaptive" and seed == 0:
                np.save(HERE / "adaptive_adj.npy", model.adj()[-1].detach().numpy())

    res = pd.DataFrame(rows)
    res.to_csv(HERE / "results_by_seed.csv", index=False)
    summ = res.groupby("model").agg(["mean", "std"]).drop(columns=["seed", "epochs"], errors="ignore")
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    order = ["ha", "persistence", "gru", "gcn_knn", "gcn_flow", "gcn_knnflow", "gcn_adaptive"]
    summ = summ.reindex(order)
    summ.round(4).to_csv(HERE / "results.csv")
    print(summ[["mae_mean", "mae_std", "rmse_mean", "mae_10min_mean", "mae_60min_mean"]].round(4).to_string())

    # per-camera test MAE of the best learned model vs HA (seed-averaged predictions)
    _, _, _, M, R = DATA["test"]
    M = M.numpy()
    best = summ.drop(index=["ha", "persistence"])["mae_mean"].idxmin()
    pb = np.mean(preds[best], axis=0)
    err = lambda p: np.nanmean(np.where(M, np.abs(p - np.nan_to_num(R)), np.nan), axis=(0, 2))
    pd.DataFrame({"camera_id": ids, "mae_ha": err(preds["ha"]), f"mae_{best}": err(pb)}).to_csv(
        HERE / "per_camera_mae.csv", index=False)
    np.savez_compressed(HERE / "test_predictions.npz", ids=np.array(ids), truth=R, mask=M,
                        ha=preds["ha"], best=pb, best_name=best)
    json.dump({"train_days": TRAIN_DAYS, "val_days": VAL_DAYS, "test_days": TEST_DAYS,
               "n_train_windows": len(DATA["train"][0]), "n_test_windows": len(Xte), "best_learned": best},
              open(HERE / "run_info.json", "w"), indent=2)


if __name__ == "__main__":
    main()
