"""Why the graph does not help: do linked cameras co-move beyond their daily pattern?

Residual = vehicles per frame minus the camera's slot-of-day x daytype average (train days only, same
HA as train.py). Pearson correlation of residual series (all 7 days, observed slots), for pairs that are
flow-linked, kNN-linked, or random. Also lagged: upstream residual at t vs downstream at t+1 (10 min).
"""
from pathlib import Path
import numpy as np, pandas as pd
import train as T  # reuses the exact cubes and HA

R = np.where(T.OBS, T.Y - T.HA, np.nan).transpose(2, 0, 1).reshape(T.N, -1)  # (N, D*S)
g = np.load(Path(__file__).with_name("graphs.npz"))


def corr(i, j, lag=0):
    a, b = R[i], R[j]
    if lag:
        # shift within each day so the lag never crosses the overnight gap
        a = R[i].reshape(len(T.days), -1)[:, :-lag].ravel()
        b = R[j].reshape(len(T.days), -1)[:, lag:].ravel()
    m = ~np.isnan(a) & ~np.isnan(b)
    return np.corrcoef(a[m], b[m])[0, 1] if m.sum() > 30 else np.nan


rows = []
flow = g["flow"]
for i, j in zip(*np.nonzero(np.triu(g["knn"]))):
    rows.append(("knn neighbours", corr(i, j)))
for d, s in zip(*np.nonzero(flow)):  # row = receiver d, col = sender s
    same = flow[d, s] == 1.0
    rows.append(("same junction" if same else "flow upstream->downstream", corr(s, d)))
    if not same:
        rows.append(("flow, lag 10 min", corr(s, d, lag=1)))
rng = np.random.default_rng(0)
for _ in range(500):
    i, j = rng.choice(T.N, 2, replace=False)
    rows.append(("random pairs", corr(i, j)))
df = pd.DataFrame(rows, columns=["pair_type", "r"]).dropna()
out = df.groupby("pair_type")["r"].agg(["count", "mean", "median"]).round(3)
out.to_csv(Path(__file__).with_name("neighbour_correlation.csv"))
print(out.to_string())
