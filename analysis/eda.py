# %% [markdown]
# # EDA: Bangkok CCTV cameras, location context and image quality
#
# **Owner:** Shokul (Data Science / Analysis). **Inputs:**
#
# | File | Rows | Built by |
# |---|---|---|
# | `data/gold_features.parquet` | 1 per camera (100) | DE pipeline (`src/gold.py`): OSM + BMA context |
# | `analysis/data/camera_image_quality.csv` | 1 per camera (100) | Vision branch (`reports/vision_demo/full_dataset/camera_eda.csv`): scan of all 61,319 images |
#
# Per-image vehicle detections from the CV step are not available yet. This notebook covers what can
# be analysed now and ends with the joins and questions to run once detections land (section 8).
#
# Conventions from `docs/gold_features.md`: NULL means *unknown*, never zero; distances are straight-line metres.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path.cwd() if (Path.cwd() / "data" / "gold_features.parquet").exists() else Path.cwd().parent
FIG = ROOT / "analysis" / "figures"
OUT = ROOT / "analysis" / "data"
FIG.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight"})
pd.set_option("display.width", 160, "display.max_columns", 40)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=150)


gold = pd.read_parquet(ROOT / "data" / "gold_features.parquet")
quality = pd.read_csv(ROOT / "analysis" / "data" / "camera_image_quality.csv", dtype={"camera_id": str})
gold["camera_id"] = gold["camera_id"].astype(str)
df = gold.merge(quality, on="camera_id", how="left", validate="one_to_one")
print(gold.shape, quality.shape, "->", df.shape)
assert df["image_count"].notna().all(), "every gold camera should have image-quality stats"

# %% [markdown]
# ## 1. Data overview and missingness

# %%
COUNT_COLS = ["n_roads", "n_bus_stops", "n_subway_entrances", "n_parking", "n_schools", "n_hospitals",
              "n_marketplaces", "n_traffic_signals", "n_crossings", "n_oneway"]
ROAD_COLS = ["max_lanes", "max_speed_kmh", "road_width_m"]
DIST_COLS = ["dist_intersection_m", "dist_vendor_zone_m", "dist_paid_parking_m", "dist_traffic_site_m"]
CONTEXT_COLS = COUNT_COLS + ROAD_COLS + DIST_COLS + ["traffic_vol"]

missing = df[CONTEXT_COLS].isna().sum().rename("n_missing").to_frame()
missing["pct"] = missing["n_missing"] / len(df) * 100
display(missing[missing["n_missing"] > 0])
print("Cameras with no OSM data (Overpass failed):",
      df.loc[df["n_roads"].isna(), ["camera_id", "location_en"]].to_dict("records"))

fig, ax = plt.subplots(figsize=(10, 3.2))
sns.heatmap(df.set_index("camera_id")[CONTEXT_COLS].isna().T, cbar=False, cmap=["#eef2f7", "#d1495b"], ax=ax)
ax.set(title="Missing values by camera (red = NULL/unknown)", xlabel="camera", ylabel="")
ax.set_xticks([])
save(fig, "01_missingness")
plt.show()

# %% [markdown]
# **Findings.** Cameras 123 and 36 have no OSM features (their Overpass downloads failed), so every
# OSM count is NULL for them. `max_lanes` and `road_width_m` are NULL for 8 cameras and `max_speed_kmh`
# for 5, because those tags or register matches are sparse. BMA distances and `traffic_vol` are complete.
# The rest of the notebook drops NULLs per analysis and does not impute zeros.

# %%
print("traffic_vol distinct values:", df["traffic_vol"].nunique(),
      "| nearest survey sites shared by cameras:", df.groupby("traffic_vol").size().max(), "cameras at most")
print("image_count range:", df["image_count"].min(), "-", df["image_count"].max(),
      "| unreadable:", int(df["unreadable_count"].sum()))

# %% [markdown]
# `traffic_vol` has only 17 distinct values: cameras inherit the count from the nearest of a few survey
# junctions, so it is a coarse area-level proxy, not a per-camera measurement.

# %% [markdown]
# ## 2. Distributions

# %%
fig, axes = plt.subplots(3, 5, figsize=(17, 9))
for ax, col in zip(axes.flat, COUNT_COLS + ROAD_COLS + ["traffic_vol", "brightness_mean_avg"]):
    sns.histplot(df[col].dropna(), ax=ax, bins=20, color="#30638e")
    ax.set(title=col, xlabel="", ylabel="")
fig.suptitle("Context features per camera (n = 100)", y=1.01, fontsize=14)
fig.tight_layout()
save(fig, "02_distributions")
plt.show()

skew = df[CONTEXT_COLS].skew().sort_values(ascending=False).round(2).rename("skew")
display(skew.to_frame().T)

# %%
fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
for ax, col in zip(axes, DIST_COLS):
    sns.histplot(df[col], ax=ax, bins=25, log_scale=True, color="#edae49")
    ax.axvline(300, ls="--", c="grey", lw=1)
    ax.set(title=f"{col} (log scale)", xlabel="metres", ylabel="")
fig.suptitle("Distance to nearest BMA object; dashed line = 300 m", y=1.03)
save(fig, "03_distances")
plt.show()

near = (df[DIST_COLS] <= 300).mean().mul(100).round(0).rename("% cameras within 300 m")
display(near.to_frame().T)

# %% [markdown]
# **Findings.**
# - Most count features are right-skewed with many zeros (`n_subway_entrances`, `n_hospitals`,
#   `n_traffic_signals`, `n_marketplaces`), so the analysis uses `log1p` or rank-based (Spearman) statistics.
# - The camera set is road-heavy: median `max_lanes` 4, median registered road width about 31 m, and most
#   `max_speed_kmh` values are 50-60 km/h. These are mainly arterial-road cameras, not soi cameras.
# - 64% of cameras are within 300 m of a BMA-listed intersection (cameras sit at junctions). Only 21% are
#   within 300 m of a paid-parking street, 8% of a vendor zone and 3% of a traffic-survey site, so those
#   BMA layers describe the *area* around most cameras, not the camera's own kerb.

# %% [markdown]
# ## 3. Where the cameras are

# %%
CENTER = (13.7466, 100.5393)  # Siam / Ratchaprasong area, used as a reference for "central Bangkok"


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6_371_000
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


df["dist_center_km"] = haversine_m(df["latitude"], df["longitude"], *CENTER) / 1000

fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), sharex=True, sharey=True)
for ax, (col, cmap, title) in zip(axes, [
    ("n_roads", "viridis", "OSM road ways within 150 m"),
    ("traffic_vol", "magma_r", "traffic_vol (nearest survey junction)"),
    ("brightness_mean_avg", "cividis", "Mean image brightness"),
]):
    sc = ax.scatter(df["longitude"], df["latitude"], c=df[col], cmap=cmap, s=55, edgecolor="k", lw=0.3)
    ax.scatter(*CENTER[::-1], marker="*", s=220, c="red", label="Siam (reference)")
    fig.colorbar(sc, ax=ax, shrink=0.8)
    ax.set(title=title, xlabel="longitude")
    ax.set_aspect(1 / np.cos(np.radians(13.75)))
axes[0].set_ylabel("latitude")
axes[0].legend(loc="lower left", fontsize=8)
save(fig, "04_map")
plt.show()
print(df["dist_center_km"].describe().round(1))

# %% [markdown]
# **Findings.** Cameras lie within 0.4-16 km of Siam (median 4.6 km); most follow a SW-NE corridor from
# Rattanakosin / Yaowarat through Phaya Thai to Lat Phrao, with a few outliers to the west and east.
# The highest `traffic_vol` values sit just south of Siam (Silom/Sathorn survey junctions), and it falls
# off with distance from the centre (Spearman rho = -0.63). `n_roads` is mixed: dense pockets appear both
# in the old town and around Phaya Thai. Brightness shows no spatial pattern, which points to camera setup
# (angle, exposure, shade) rather than location (tested in section 6).

# %% [markdown]
# ## 4. Correlations between features

# %%
corr_cols = CONTEXT_COLS + ["dist_center_km"]
rho = df[corr_cols].corr(method="spearman")
fig, ax = plt.subplots(figsize=(12, 10))
mask = np.triu(np.ones_like(rho, dtype=bool))
sns.heatmap(rho, mask=mask, cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f",
            annot_kws={"size": 7}, ax=ax, cbar_kws={"shrink": 0.7})
ax.set_title("Spearman correlation of context features (pairwise complete)")
save(fig, "05_correlation")
plt.show()

pairs = (rho.where(~mask).stack().rename("rho").reset_index()
         .assign(abs_rho=lambda d: d["rho"].abs()).sort_values("abs_rho", ascending=False))
display(pairs.head(12).drop(columns="abs_rho").round(2))

# %% [markdown]
# **Findings.**
# - `dist_paid_parking_m` and `dist_vendor_zone_m` are nearly the same signal (rho = 0.84): both BMA layers
#   are concentrated in the old town / commercial core. Use one, or combine them, in a model.
# - Cameras far from paid parking are on wider, faster roads (rho = 0.70 with `road_width_m`, 0.60 with
#   `max_speed_kmh`): paid kerb parking exists on narrower inner streets, not on arterials.
# - `traffic_vol` falls with distance from Siam (rho = -0.63), so it partly encodes "central or not".
# - Road-network density features correlate only moderately (`n_roads` with `n_oneway` 0.57 and with
#   `n_crossings` 0.52), so they carry partly different information.

# %% [markdown]
# ## 5. Camera typology (clustering)
#
# Group cameras by their static surroundings so the dashboard and the later detection analysis can
# compare like with like (for example busy junctions against arterial roads). Features are
# `log1p`-transformed (skew), median-imputed for the few NULLs (only for clustering, and flagged), then
# standardised.

# %%
CLUSTER_FEATS = ["n_roads", "n_bus_stops", "n_parking", "n_crossings", "n_oneway", "n_traffic_signals",
                 "n_marketplaces", "n_schools", "max_lanes", "road_width_m",
                 "dist_intersection_m", "dist_paid_parking_m", "dist_vendor_zone_m", "dist_center_km"]
X = np.log1p(df[CLUSTER_FEATS].astype(float))
df["imputed_for_cluster"] = X.isna().any(axis=1)
X = X.fillna(X.median())
Xs = StandardScaler().fit_transform(X)

scores = {}
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=50, random_state=42).fit(Xs)
    scores[k] = (km.inertia_, silhouette_score(Xs, km.labels_))
sel = pd.DataFrame(scores, index=["inertia", "silhouette"]).T
display(sel.round(3))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
sel["inertia"].plot(marker="o", ax=ax[0], title="Elbow (inertia)")
sel["silhouette"].plot(marker="o", ax=ax[1], title="Silhouette", color="#d1495b")
for a in ax:
    a.set_xlabel("k")
save(fig, "06_k_selection")
plt.show()

# %%
K = 4  # silhouette is low for every k (0.15-0.19): no natural clusters, see note below
km = KMeans(n_clusters=K, n_init=50, random_state=42).fit(Xs)
df["cluster"] = km.labels_

profile = df.groupby("cluster")[CLUSTER_FEATS + ["traffic_vol"]].median()
profile.insert(0, "n_cameras", df["cluster"].value_counts().sort_index())
display(profile.round(1))

# z-scored cluster centres for naming
centres = pd.DataFrame(km.cluster_centers_, columns=CLUSTER_FEATS)
fig, ax = plt.subplots(figsize=(13, 3.6))
sns.heatmap(centres, cmap="RdBu_r", center=0, annot=True, fmt=".1f", ax=ax, cbar_kws={"label": "z-score"})
ax.set(title="Cluster centres (standardised log features)", ylabel="cluster")
save(fig, "07_cluster_centres")
plt.show()

# %% [markdown]
# **About cluster quality.** Silhouette stays between 0.15 and 0.19 for every k, so cameras form a
# continuum, not separate groups. k = 4 is kept because it is the most useful to read: each group has a
# clear profile (heatmap above) and 20-29 cameras, enough to compare. Treat it as a **typology for
# stratifying and filtering**, not as a discovered structure.
#
# **Naming.** Each name goes to the cluster that is most extreme on its defining feature, so names do
# not depend on KMeans label order. Recheck against the heatmap if the data changes.

# %%
rules = [  # (name, feature, pick the cluster with the highest (+1) or lowest (-1) centre)
    ("Outer arterial", "dist_center_km", +1),
    ("Old town / commercial", "dist_paid_parking_m", -1),
    ("Signalised junction", "n_traffic_signals", +1),
]
names, left = {}, set(range(K))
for name, feat, sign in rules:
    c = (centres.loc[sorted(left), feat] * sign).idxmax()
    names[c] = name
    left.remove(c)
for c in left:
    names[c] = "Wide inner arterial"
df["cluster_name"] = df["cluster"].map(names)
display(df["cluster_name"].value_counts().to_frame())

pcs = PCA(n_components=2, random_state=42).fit(Xs)
xy = pcs.transform(Xs)
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
sns.scatterplot(x=xy[:, 0], y=xy[:, 1], hue=df["cluster_name"], s=70, ax=axes[0], palette="Set2")
axes[0].set(title=f"PCA of context features (explained {pcs.explained_variance_ratio_.sum():.0%})",
            xlabel="PC1", ylabel="PC2")
sns.scatterplot(data=df, x="longitude", y="latitude", hue="cluster_name", s=70, ax=axes[1], palette="Set2",
                legend=False)
axes[1].set_aspect(1 / np.cos(np.radians(13.75)))
axes[1].set(title="Camera typology on the map")
save(fig, "08_clusters")
plt.show()

loadings = pd.DataFrame(pcs.components_.T, index=CLUSTER_FEATS, columns=["PC1", "PC2"]).round(2)
display(loadings.sort_values("PC1"))

# %% [markdown]
# **Typologies (medians in the profile table):**
#
# | Typology | What sets it apart |
# |---|---|
# | Outer arterial | ~7.6 km from Siam, no mapped crossings, lowest `traffic_vol` |
# | Old town / commercial | ~150 m from paid parking, ~450 m from a vendor zone, most bus stops and schools, narrower roads (~23 m) |
# | Signalised junction | ~30 m from a BMA intersection, most signals, crossings, one-way segments and road ways |
# | Wide inner arterial | widest roads (~40 m, 5 lanes), inner city but far from parking/vendor zones |
#
# PC1 (45% with PC2) runs from "central, many amenities" to "far from the core"; PC2 is road-network size.

# %% [markdown]
# ## 6. Image quality per camera
#
# From the full scan of 61,319 images (vision branch). `low_light_flag_count` is a heuristic flag;
# the vision report notes it fires on almost every frame for a few cameras because of shade or fixed
# exposure, not because of night.

# %%
df["low_light_pct"] = df["low_light_flag_count"] / df["image_count"] * 100
df["flag_other_pct"] = (df[["blur_or_obstruction_flag_count", "possible_occlusion_or_shadow_flag_count",
                            "low_contrast_or_glare_flag_count"]].sum(axis=1) / df["image_count"] * 100)

fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
sns.histplot(df["low_light_pct"], bins=20, ax=axes[0], color="#00798c")
axes[0].set(title="% of a camera's images flagged low-light", xlabel="%")
top = df.nlargest(15, "low_light_pct")
sns.barplot(data=top, y="camera_id", x="low_light_pct", ax=axes[1], color="#d1495b")
axes[1].set(title="Most low-light cameras", xlabel="% flagged", ylabel="camera")
sns.scatterplot(data=df, x="brightness_mean_avg", y="low_light_pct", hue="cluster_name", ax=axes[2],
                palette="Set2", s=50)
axes[2].set(title="Brightness vs low-light share")
save(fig, "09_image_quality")
plt.show()

# %% [markdown]
# ### Does image quality depend on location?

# %%
rows = []
for col in CONTEXT_COLS + ["dist_center_km"]:
    sub = df[[col, "low_light_pct"]].dropna()
    r, p = stats.spearmanr(sub[col], sub["low_light_pct"])
    rows.append((col, r, p, len(sub)))
qc = pd.DataFrame(rows, columns=["feature", "spearman_rho", "p_value", "n"]).sort_values("p_value")
qc["p_bonferroni"] = (qc["p_value"] * len(qc)).clip(upper=1)
display(qc.round(3).head(8))

kw = stats.kruskal(*[g["low_light_pct"].values for _, g in df.groupby("cluster_name")])
print(f"Kruskal-Wallis low_light_pct across clusters: H={kw.statistic:.2f}, p={kw.pvalue:.3f}")

fig, ax = plt.subplots(figsize=(8, 4))
sns.boxplot(data=df, x="cluster_name", y="low_light_pct", ax=ax, palette="Set2", hue="cluster_name")
sns.stripplot(data=df, x="cluster_name", y="low_light_pct", ax=ax, color="k", size=3)
ax.set(title="Low-light share by camera typology", xlabel="", ylabel="% images flagged")
save(fig, "10_quality_by_cluster")
plt.show()

# %% [markdown]
# **Findings.** Image counts are even (604-631 per camera, none unreadable), so cameras can be compared
# without reweighting. Low-light share varies a lot between cameras, from 0 to almost 100% (median 17%).
# No context feature is related to it (largest |rho| = 0.16, all Bonferroni p = 1) and it does not
# differ between typologies (Kruskal-Wallis p = 0.60), so it comes from camera setup, not location. For the CV step this means detection
# reliability must be tracked **per camera**: a camera with a high low-light share will under-count
# vehicles, and that must not be read as "quiet road".

# %% [markdown]
# ## 7. Outputs for the team

# %%
export_cols = (["camera_id", "location_en", "latitude", "longitude", "cluster", "cluster_name",
                "imputed_for_cluster", "dist_center_km"] + CONTEXT_COLS +
               ["image_count", "brightness_mean_avg", "low_light_pct", "flag_other_pct"])
df[export_cols].to_csv(OUT / "camera_profile.csv", index=False, encoding="utf-8-sig")
profile.round(1).to_csv(OUT / "cluster_profile.csv", encoding="utf-8-sig")
print("wrote", OUT / "camera_profile.csv", "and cluster_profile.csv")

# %% [markdown]
# - `analysis/data/camera_profile.csv`: one row per camera with context, typology and image-quality
#   columns. Ready for Power BI (map visual on latitude/longitude, slicer on `cluster_name`).
# - `analysis/data/cluster_profile.csv`: median profile of each typology.
# - `analysis/figures/*.png`: figures for slides.
#
# ## 8. Next: when CV detections arrive
#
# Expected input: one row per image with `camera_id`, `time` (from the file name), `vehicle_count`
# (and per-class counts), plus `is_valid` / `is_dark` from `cleaning/run_cleaning.py`.
#
# 1. **Temporal pattern:** vehicles per frame by hour of day and weekday, per camera and per typology.
#    Peak hours and how they differ between typologies (e.g. `Signalised junction` against `Outer arterial`).
# 2. **Data-quality control:** compare counts on dark against non-dark frames of the same camera and
#    hour; if dark frames under-count, either exclude them or use the gamma/CLAHE view.
# 3. **Context vs congestion:** median vehicles per frame against `n_roads`, `max_lanes`,
#    `road_width_m`, `traffic_vol` (Spearman, n = 100 cameras), and a simple regression or random forest
#    with grouped cross-validation by camera to find which surroundings predict busier frames.
# 4. **Anomalies:** frames or hours far above the camera's usual level (robust z-score per
#    camera × hour) as candidates for incidents or illegal parking, for the dashboard.
# 5. **Validate `traffic_vol`:** do cameras near busy survey junctions actually see more vehicles?
