"""Camera graphs for the spatio-temporal GNN.

knn   : undirected, each camera to its k nearest cameras, Gaussian kernel on haversine distance.
flow  : directed upstream -> downstream links parsed from the Thai camera descriptions:
        "รถมาจาก<X>" (traffic comes from junction X) links every camera located at X to this
        camera; cameras at the same junction (same location prefix "แยกX-ด้าน..." / identical
        location) are linked both ways. Descriptions are truncated in cctv_info.csv, so the
        graph is partial; cameras with no link keep only a self loop.
Writes adjacency matrices (camera order = sorted camera_id as str) to analysis/gnn/graphs.npz
and the parsed flow edges to analysis/gnn/flow_edges.csv for review.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
info = pd.read_csv(ROOT / "data" / "cctv_info.csv", dtype={"camera_id": str})
info = info.sort_values("camera_id", key=lambda s: s.astype(str)).reset_index(drop=True)
ids = info["camera_id"].tolist()
n = len(ids)


def norm(s):
    s = str(s).replace("ทางแยก", "แยก").replace("ห้าแยก", "แยก")
    s = re.sub(r"[\s\-\(\)\.]", "", s)
    return s


def junction(loc):
    """Junction the camera sits at: 'แยกรัชดา-ลาดพร้าว-ด้านถนน...' -> 'แยกรัชดาลาดพร้าว'."""
    loc = str(loc)
    loc = re.sub(r"^(TF2?-[A-Z]+-[A-Z0-9]+-(\d+-)?|BR-\d+-\d+-)", "", loc)
    m = re.match(r"((?:ทาง)?แยก[^()]*?)(?:-ด้าน|\(|$)", loc)
    return norm(m.group(1)) if m else None


def origin(detail):
    m = re.search(r"มาจาก(.*?)(?:มุ่ง|$)", str(detail))
    if not m:
        return None
    o = norm(m.group(1))
    return o if len(o) >= 4 else None


info["junction"] = info["location"].map(junction)
info["origin"] = info["location_detail"].map(origin).fillna("")
info["junction"] = info["junction"].fillna("")

edges = []
for i, r in info.iterrows():
    for j, s in info.iterrows():
        if i == j:
            continue
        if r["junction"] and r["junction"] == s["junction"]:
            edges.append((s["camera_id"], r["camera_id"], "same_junction"))
        elif r["origin"] and s["junction"] and (s["junction"].startswith(r["origin"]) or r["origin"].startswith(s["junction"])):
            edges.append((s["camera_id"], r["camera_id"], "upstream"))  # s is upstream of r
E = pd.DataFrame(edges, columns=["src", "dst", "type"]).drop_duplicates(["src", "dst"])

lat, lon = np.radians(info["latitude"].values), np.radians(info["longitude"].values)
dlat, dlon = lat[:, None] - lat[None], lon[:, None] - lon[None]
a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None]) * np.sin(dlon / 2) ** 2
D = 2 * 6371 * np.arcsin(np.sqrt(a))  # km

K = 4
knn = np.zeros((n, n))
sigma = np.median(np.sort(D, axis=1)[:, 1:K + 1])
for i in range(n):
    for j in np.argsort(D[i])[1:K + 1]:
        knn[i, j] = knn[j, i] = np.exp(-(D[i, j] / sigma) ** 2)

flow = np.zeros((n, n))
pos = {c: k for k, c in enumerate(ids)}
for s, d, t in E.itertuples(index=False):
    flow[pos[d], pos[s]] = np.exp(-(D[pos[d], pos[s]] / max(sigma, 0.5)) ** 2) if t == "upstream" else 1.0  # row = receiver

np.savez(Path(__file__).with_name("graphs.npz"), ids=np.array(ids), knn=knn, flow=flow, dist_km=D)
E.assign(src_loc=E["src"].map(info.set_index("camera_id")["location"]),
         dst_loc=E["dst"].map(info.set_index("camera_id")["location"]),
         dist_km=[D[pos[s], pos[d]] for s, d in zip(E["src"], E["dst"])]).to_csv(
    Path(__file__).with_name("flow_edges.csv"), index=False, encoding="utf-8-sig")

linked = set(E["src"]) | set(E["dst"])
print(f"cameras {n} | knn sigma {sigma:.2f} km | flow edges {len(E)} "
      f"({(E['type'] == 'upstream').sum()} upstream, {(E['type'] == 'same_junction').sum()} same-junction) "
      f"| cameras with any flow link {len(linked)}")
print("origins parsed:", (info["origin"] != "").sum(), "| junctions parsed:", (info["junction"] != "").sum())
