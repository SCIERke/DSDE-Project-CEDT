"""Bangkok CCTV — roadside-stopping dashboard (detected + predicted).

Reads the outputs on branch `analysis/eda`:
  analysis/data/powerbi/{cameras,camera_hour,stop_candidates}.csv
  analysis/kriging/{loo_predictions,results}.csv
  data/cctv_info.csv (Thai camera names)

Run from the repo root:
  uv run --no-project --with-requirements dashboard/requirements.txt streamlit run dashboard/app.py
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import unicodedata
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
import streamlit.components.v1 as components
from streamlit import config as st_config
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "analysis"
CLEAN = ROOT / "cleaned"  # image-cleaning output: valid_images.csv / rejected_images.csv
FRAMES_JSON = ROOT / "dashboard/data/candidate_frames.json"  # built by dashboard/build_frames.py
_IMG_CANDIDATES = [ROOT / "cctv_images", ROOT / "100_cameras/cctv_images"]
DEFAULT_IMG_ROOT = Path(os.environ.get("CCTV_IMAGE_ROOT")
                        or next((p for p in _IMG_CANDIDATES if p.is_dir()), _IMG_CANDIDATES[0]))

# ---------- look ----------
FONT = "IBM Plex Sans Thai"
# Two themes. Ramps are single-hue ordinal and validated against each surface
# (dataviz validate_palette.js --ordinal --mode dark|light): low value = closest to the surface.
THEMES = {
    "dark": dict(
        SURFACE="#0f1115", PANEL="#15181d", LINE="#262a31", INK="#efefef", MUTE="#9c9c9c",
        GRID="#23272e", AXIS="#474747", DIM_BAR="#353a42", THUMB_BG="#1a1d23", THUMB_ROAD="#2c3038",
        ORANGE=["#7a3a14", "#b2501c", "#e76624", "#f59a5c", "#ffc9a0"],
        BLUE=["#1b4f8f", "#2370cd", "#338ced", "#6aabf1", "#b6d5f8"],
        ZERO=[70, 74, 82], DOT=[239, 239, 239, 170], LABEL=[255, 255, 255], LABEL_OUT=[11, 11, 11, 255],
        HL=[255, 255, 255, 60], HI_TXT="#0b0b0b", MAP=pdk.map_styles.CARTO_DARK, SHADOW="rgba(0,0,0,.45)",
        st=dict(base="dark", backgroundColor="#0f1115", secondaryBackgroundColor="#16191e",
                textColor="#efefef", borderColor="#262a31")),
    "light": dict(
        SURFACE="#f6f6f4", PANEL="#ffffff", LINE="#e1e1dc", INK="#1b1d21", MUTE="#6b6e73",
        GRID="#e8e8e4", AXIS="#b5b5b0", DIM_BAR="#d9d9d4", THUMB_BG="#e9e9e5", THUMB_ROAD="#d3d3ce",
        ORANGE=["#f09858", "#e57230", "#c85a1c", "#9a4415", "#68300f"],
        BLUE=["#7cb0ec", "#4f95e3", "#2c78d2", "#205eb0", "#16437e"],
        ZERO=[190, 190, 186], DOT=[60, 60, 60, 170], LABEL=[20, 20, 20], LABEL_OUT=[255, 255, 255, 255],
        HL=[0, 0, 0, 40], HI_TXT="#ffffff", MAP=pdk.map_styles.CARTO_LIGHT, SHADOW="rgba(0,0,0,.12)",
        st=dict(base="light", backgroundColor="#f6f6f4", secondaryBackgroundColor="#ecece8",
                textColor="#1b1d21", borderColor="#dcdcd6")),
}
THEME_NAMES = {"dark": "มืด", "light": "สว่าง"}
THEME = "dark"
globals().update({k: v for k, v in THEMES["dark"].items() if k != "st"})


def apply_theme(name: str) -> None:
    """Point the module colour globals at a theme and keep Streamlit's own theme in step."""
    global THEME
    THEME = name
    t = THEMES[name]
    globals().update({k: v for k, v in t.items() if k != "st"})
    changed = False
    for k, v in t["st"].items():
        if st_config.get_option(f"theme.{k}") != v:
            st_config.set_option(f"theme.{k}", v)
            changed = True
    if changed:  # the browser picks the new theme up on the next run
        st.rerun()

TYPE_TH = {
    "Old town / commercial": "เมืองเก่า / ย่านการค้า",
    "Signalised junction": "ทางแยกสัญญาณไฟ",
    "Wide inner arterial": "ถนนสายหลักกว้าง (ในเมือง)",
    "Outer arterial": "ถนนสายหลัก (รอบนอก)",
}
CLASS_TH = {"car": "รถยนต์", "truck": "รถบรรทุก", "bus": "รถบัส", "motorcycle": "จักรยานยนต์"}
MODELS = {
    "graphsage_knn6": "GraphSAGE · กล้องใกล้เคียง + บริบทพื้นที่",
    "rf_context": "Random forest · บริบทพื้นที่ (OSM/BMA)",
    "gp_coords+context_ard": "Gaussian process · พิกัด + บริบท",
    "regression_kriging": "Regression kriging",
}
MAP_TYPES = ["Heatmap", "Scatter", "Hexagon"]
HIGH, MID = 5.0, 2.0  # risk bands, stops per 100 frames


def rgb(h: str) -> list[int]:
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", str(s))


def clean_th(s: str) -> str:
    s = re.sub(r"^(TF2?-[A-Z]+-[A-Z0-9]+-(\d+-)?|BR-\d+-\d+-)", "", str(s))
    return s.replace("-", " ").strip()


# ---------- data ----------
@st.cache_data
def load():
    cams = pd.read_csv(A / "data/powerbi/cameras.csv", dtype={"camera_id": str})
    info = pd.read_csv(ROOT / "data/cctv_info.csv", dtype={"camera_id": str})
    cams = cams.merge(info[["camera_id", "location"]].assign(name_th=lambda d: d["location"].map(clean_th))
                      [["camera_id", "name_th"]], on="camera_id", how="left")
    cams["type_th"] = cams["cluster_name"].map(TYPE_TH)
    cams["location_en"] = cams["location_en"].fillna("—")
    hour = pd.read_csv(A / "data/powerbi/camera_hour.csv", dtype={"camera_id": str})
    cand = pd.read_csv(A / "data/powerbi/stop_candidates.csv", dtype={"camera_id": str})
    cand["frame"] = cand["frame"].map(nfc)
    cleaned = (CLEAN / "valid_images.csv").exists()
    if cleaned:
        # Use the cleaned image list: drop candidates on rejected frames (frozen/corrupt/low contrast/bad size),
        # take is_dark from cleaning, and count only valid frames as the denominator.
        val = pd.read_csv(CLEAN / "valid_images.csv", dtype={"camera_id": str},
                          usecols=["camera_id", "path", "hour", "is_dark"])
        val["frame"] = val["path"].str.rsplit("/", n=1).str[-1].map(nfc)
        cand = cand.drop(columns="is_dark").merge(val[["camera_id", "frame", "is_dark"]], on=["camera_id", "frame"],
                                                  how="inner")
        vf = val.groupby(["camera_id", "hour"]).size().rename("frames")
        hour = hour.drop(columns="frames").merge(vf.reset_index(), on=["camera_id", "hour"], how="left")
        st_h = cand.groupby(["camera_id", "hour"]).size().rename("n")
        hour = hour.merge(st_h.reset_index(), on=["camera_id", "hour"], how="left")
        hour["stop_candidates"] = hour["n"].fillna(0).astype(int)
        hour["stops_per_100_frames"] = (hour["stop_candidates"] / hour["frames"] * 100).fillna(0)
        hour = hour.drop(columns="n")
        tot = val.groupby("camera_id").size()
        cams["frames"] = cams["camera_id"].map(tot)
        cams["stop_candidates"] = cams["camera_id"].map(cand.groupby("camera_id").size()).fillna(0).astype(int)
        cams["stop_rate"] = cams["stop_candidates"] / cams["frames"] * 100
    cand = cand[cand["hour"].between(6, 20)]  # images stop at 21:01, so hour 21 has no denominator
    cams.attrs["cleaned"] = cleaned
    loo = pd.read_csv(A / "kriging/loo_predictions.csv", dtype={"camera_id": str})
    res = pd.read_csv(A / "kriging/results.csv")
    return cams, hour, cand, loo, res


@st.cache_data
def hour_factor(hour: pd.DataFrame, cams: pd.DataFrame) -> pd.Series:
    """Relative stopping by hour for each camera type (1 = that type's daily average), 3-h smoothed."""
    h = hour.merge(cams[["camera_id", "cluster_name"]], on="camera_id")
    g = h.groupby(["cluster_name", "hour"])[["stop_candidates", "frames"]].sum()
    rate = g["stop_candidates"] / g["frames"]
    tot = h.groupby("cluster_name")[["stop_candidates", "frames"]].sum()
    f = (rate / (tot["stop_candidates"] / tot["frames"])).rename("factor").reset_index()
    f["factor"] = f.groupby("cluster_name")["factor"].transform(
        lambda s: s.rolling(3, center=True, min_periods=1).mean())
    return f.set_index(["cluster_name", "hour"])["factor"]


# ---------- small UI pieces ----------
def css(thumbs: dict[str, str], kind: str, theme_thumbs: dict[str, str]) -> str:
    btn = "".join(
        f".st-key-mapbtn_{k} button {{ background-image: url(data:image/png;base64,{v}) !important; }}\n"
        for k, v in thumbs.items())
    btn += "".join(f".st-key-themebtn_{k} button {{ background-image: url(data:image/png;base64,{v}) !important; }}\n"
                   for k, v in theme_thumbs.items())
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Thai:wght@300;400;500;600&display=swap');
.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp input, .stApp textarea {{
  font-family: '{FONT}', sans-serif; }}
.block-container {{ padding: 2.6rem 1.6rem 2rem; max-width: 100%; }}
.brand {{ line-height: 1.15; padding-bottom: 6px; }}
.brand .t {{ font-size: 1.15rem; font-weight: 600; }}
.nav-rule {{ border-bottom: 1px solid {LINE}; margin: .35rem 0 .7rem; }}
div[data-testid="stDeckGlJsonChart"], div[data-testid="stDeckGlJsonChart"] > div {{
  height: calc(100vh - 128px) !important; min-height: 460px; border-radius: 10px; overflow: hidden; }}
div[data-testid="stDeckGlJsonChart"] {{ margin-top: 8px; }}
section[data-testid="stSidebar"] .side-h {{ color: {MUTE}; font-size: .74rem; letter-spacing: .12em;
  text-transform: uppercase; margin: 1.1rem 0 .2rem; }}
.pagesub {{ color: {MUTE}; font-size: .88rem; margin: .9rem 0 .2rem; max-width: 95ch; }}
header[data-testid="stHeader"] {{ background: transparent; }}
section[data-testid="stSidebar"] {{ border-right: 1px solid {LINE}; }}
.eyebrow {{ color: {MUTE}; font-size: .78rem; letter-spacing: .14em; text-transform: uppercase; }}
.title {{ font-size: 1.85rem; font-weight: 600; margin: .1rem 0 .2rem; line-height: 1.2; }}
.sub {{ color: {MUTE}; font-size: .98rem; max-width: 70ch; margin-bottom: 1.1rem; }}
.kpis {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: .4rem 0 1.1rem; }}
.kpi {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 12px; padding: 14px 16px 12px; }}
.kpi .l {{ color: {MUTE}; font-size: .82rem; }}
.kpi .v {{ font-size: 1.75rem; font-weight: 600; line-height: 1.25; margin-top: 2px; font-variant-numeric: tabular-nums; }}
.kpi .s {{ color: {MUTE}; font-size: .8rem; margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.kpi .bar {{ height: 2px; border-radius: 2px; margin-bottom: 10px; width: 28px; }}
.sec {{ font-size: 1.05rem; font-weight: 600; margin: 1.3rem 0 .15rem; }}
.secsub {{ color: {MUTE}; font-size: .86rem; margin-bottom: .5rem; }}
.legend {{ display: flex; align-items: center; gap: 10px; color: {MUTE}; font-size: .8rem; margin: .45rem 0 0; flex-wrap: wrap; }}
.legend .sw {{ display: flex; gap: 2px; }}
.legend .sw span {{ display: block; width: 34px; height: 8px; border-radius: 2px; }}
.legend .ticks {{ display: flex; gap: 2px; }}
.legend .ticks span {{ width: 34px; text-align: center; font-variant-numeric: tabular-nums; }}
.note {{ color: {MUTE}; font-size: .78rem; border-top: 1px solid {LINE}; padding-top: .7rem; margin-top: 1.6rem; }}
div[data-testid="stPopover"] button, div[data-testid="stSegmentedControl"] button {{ border-radius: 8px; }}
.topbar {{ display: flex; align-items: baseline; justify-content: space-between; gap: 16px; flex-wrap: wrap; }}
.topbar .t {{ font-size: 1.2rem; font-weight: 600; }}
.chips {{ display: flex; gap: 6px; flex-wrap: wrap; }}
.chip {{ border: 1px solid {LINE}; background: {PANEL}; color: {MUTE}; border-radius: 999px; padding: 2px 10px;
  font-size: .78rem; }}
.chip b {{ color: {INK}; font-weight: 500; }}
section[data-testid="stSidebar"] details {{ border-color: {LINE}; border-radius: 10px; }}
section[data-testid="stSidebar"] details summary p {{ font-weight: 600; }}
/* map-type picker: image buttons, name appears on hover */
div[class*="st-key-themebtn_"] button {{ height: 58px; width: 100%; padding: 0; border-radius: 10px;
  background-size: cover; background-position: center; border: 1px solid {LINE}; transition: transform .12s; }}
div[class*="st-key-themebtn_"] button [data-testid="stMarkdownContainer"] {{ overflow: visible; }}
div[class*="st-key-themebtn_"] button p {{ opacity: 0; transition: opacity .12s; font-size: .76rem; font-weight: 600;
  color: #fff; background: rgba(10,12,15,.72); padding: 2px 8px; border-radius: 999px; }}
div[class*="st-key-themebtn_"] button:hover {{ transform: translateY(-1px); border-color: {MUTE}; }}
div[class*="st-key-themebtn_"] button:hover p {{ opacity: 1; }}
.st-key-themebtn_{THEME} button {{ border: 2px solid {ORANGE[2]}; box-shadow: 0 0 0 3px {ORANGE[2]}33; }}
div[class*="st-key-vbtn_"] button {{ height: 46px; border-radius: 10px; padding: 0; }}
div[class*="st-key-vbtn_"] button span, div[class*="st-key-vbtn_"] button [data-testid="stIconMaterial"] {{
  font-size: 1.55rem !important; line-height: 1; }}
.mini-l {{ font-size: .875rem; margin-bottom: .3rem; }}
.mini-l span {{ color: {MUTE}; font-size: .78rem; }}
div[class*="st-key-mapbtn_"] button {{ height: 68px; width: 100%; padding: 0; border-radius: 10px;
  background-size: cover; background-position: center; border: 1px solid {LINE};
  position: relative; overflow: hidden; transition: transform .12s, border-color .12s; }}
div[class*="st-key-mapbtn_"] button [data-testid="stMarkdownContainer"] {{ overflow: visible; }}
div[class*="st-key-mapbtn_"] button p {{ opacity: 0; transition: opacity .12s; font-size: .76rem; font-weight: 600;
  color: #fff; background: rgba(10,12,15,.72); padding: 2px 8px; border-radius: 999px; }}
div[class*="st-key-mapbtn_"] button:hover {{ transform: translateY(-1px); border-color: {MUTE}; }}
div[class*="st-key-mapbtn_"] button:hover p {{ opacity: 1; }}
.st-key-mapbtn_{kind} button {{ border: 2px solid {ORANGE[2]}; box-shadow: 0 0 0 3px {ORANGE[2]}33; }}
.mapcap {{ color: {MUTE}; font-size: .78rem; margin: -.2rem 0 .4rem; }}
.mapcap b {{ color: {INK}; font-weight: 500; }}
{btn}
@media (max-width: 900px) {{ .kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
</style>
"""


def kpis(items: list[tuple[str, str, str]], ramp: list[str]) -> None:
    """KPI cards; the big number wears the map's colour (lighter step on dark, darker step on light)."""
    num = ramp[3] if THEME == "dark" else ramp[2]
    cards = "".join(
        f'<div class="kpi"><div class="bar" style="background:{num}"></div>'
        f'<div class="l">{l}</div><div class="v" style="color:{num}">{v}</div><div class="s">{s}</div></div>'
        for l, v, s in items)
    st.markdown(f'<div class="kpis">{cards}</div>', unsafe_allow_html=True)


def section(title: str, sub: str = "") -> None:
    st.markdown(f'<div class="sec">{title}</div>' + (f'<div class="secsub">{sub}</div>' if sub else ""),
                unsafe_allow_html=True)


def legend(ramp: list[str], breaks: list[str] | None, caption: str) -> None:
    sw = "".join(f'<span style="background:{c}"></span>' for c in ramp)
    ticks = ("<div class='ticks'>" + "".join(f"<span>{b}</span>" for b in breaks) + "</div>") if breaks else ""
    st.markdown(f'<div class="legend"><span>{caption}</span><div><div class="sw">{sw}</div>{ticks}</div></div>',
                unsafe_allow_html=True)


def style_chart(ch):
    return (ch.configure(background="transparent", font=FONT)
            .configure_view(strokeWidth=0)
            .configure_axis(gridColor=GRID, domainColor=AXIS, tickColor=AXIS, labelColor=MUTE, titleColor=MUTE,
                            labelFontSize=12, titleFontSize=12, titleFontWeight=400)
            .configure_legend(disable=True))


# ---------- map ----------
def tooltip_style() -> dict:
    return {"backgroundColor": PANEL, "color": INK, "border": f"1px solid {LINE}", "borderRadius": "8px",
            "padding": "10px 12px", "fontFamily": f"{FONT}, sans-serif", "fontSize": "13px",
            "boxShadow": f"0 6px 24px {SHADOW}"}


def color_bins(v: pd.Series, vmax: float, ramp: list[str]) -> tuple[list, list[float]]:
    edges = [vmax * k / len(ramp) for k in range(1, len(ramp))]
    idx = np.digitize(v.to_numpy(float), edges)
    cols = [rgb(ramp[i]) + [235] if val > 0 else ZERO + [200] for i, val in zip(idx, v)]
    return cols, edges


LAT0, LON0 = 13.762, 100.528
MX, MY = 111_320 * np.cos(np.radians(LAT0)), 110_540  # metres per degree


def hex_bin(src: pd.DataFrame, radius: float, agg: str, decimals: int) -> pd.DataFrame:
    """Aggregate points (longitude, latitude, w, name_th) into flat-top hexagons of `radius` metres.

    Done here rather than in deck.gl so every cell has an exact value for its tooltip and label.
    """
    if src.empty:
        return pd.DataFrame(columns=["longitude", "latitude", "value", "n_cams", "names", "camera_id"])
    x = (src["longitude"].to_numpy() - LON0) * MX
    y = (src["latitude"].to_numpy() - LAT0) * MY
    q = (2 / 3 * x) / radius
    r = (-1 / 3 * x + np.sqrt(3) / 3 * y) / radius
    # cube rounding
    cx, cz = q, r
    cy = -cx - cz
    rx, ry, rz = np.round(cx), np.round(cy), np.round(cz)
    dx, dy, dz = np.abs(rx - cx), np.abs(ry - cy), np.abs(rz - cz)
    fix_x = (dx > dy) & (dx > dz)
    fix_y = ~fix_x & (dy > dz)
    rx = np.where(fix_x, -ry - rz, rx)
    rz = np.where(~fix_x & ~fix_y, -rx - ry, rz)
    d = src.assign(q=rx.astype(int), r=rz.astype(int))
    g = d.groupby(["q", "r"]).agg(value=("w", "sum" if agg == "SUM" else "max"),
                                  n_cams=("name_th", "nunique"),
                                  names=("name_th", lambda s: " · ".join(s.value_counts().index[:3]))).reset_index()
    top = (d.groupby(["q", "r", "camera_id"])["w"].sum().reset_index().sort_values("w")
           .drop_duplicates(["q", "r"], keep="last")[["q", "r", "camera_id"]])
    g = g.merge(top, on=["q", "r"], how="left")
    hx = radius * 1.5 * g["q"]
    hy = radius * np.sqrt(3) * (g["r"] + g["q"] / 2)
    g["longitude"] = LON0 + hx / MX
    g["latitude"] = LAT0 + hy / MY
    g["value"] = g["value"].round(decimals)
    return g


def kde_image(pts: pd.DataFrame, sigma_m: float, ramp: list[str], px: int = 520) -> tuple[str, list[float]]:
    """Weighted Gaussian KDE of the camera values, rendered as a transparent PNG (data URL) + [w, s, e, n].

    Drawn in numpy instead of deck.gl's HeatmapLayer, which needs GPU float textures that some
    browsers/GPUs lack (the map then goes blank).
    """
    p = pts[pts["value"] > 0]
    pad = 3 * sigma_m
    x = (p["longitude"].to_numpy() - LON0) * MX
    y = (p["latitude"].to_numpy() - LAT0) * MY
    x0, x1, y0, y1 = x.min() - pad, x.max() + pad, y.min() - pad, y.max() + pad
    w = px
    h = max(2, int(px * (y1 - y0) / (x1 - x0)))
    gx = np.linspace(x0, x1, w, dtype=np.float32)
    gy = np.linspace(y1, y0, h, dtype=np.float32)  # top row = north
    dens = np.zeros((h, w), np.float32)
    for xi, yi, vi in zip(x, y, p["value"].to_numpy(np.float32)):
        dens += vi * np.exp(-((gy[:, None] - yi) ** 2 + (gx[None, :] - xi) ** 2) / (2 * sigma_m ** 2))
    t = dens / dens.max() if dens.max() > 0 else dens
    stops = np.array([rgb(c) for c in ramp], np.float32)
    pos = np.linspace(0, 1, len(stops))
    img = np.zeros((h, w, 4), np.uint8)
    for ch in range(3):
        img[..., ch] = np.interp(t, pos, stops[:, ch]).astype(np.uint8)
    img[..., 3] = (np.clip((t - 0.04) / 0.5, 0, 1) ** 0.8 * 225).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img, "RGBA").save(buf, "PNG")
    bounds = [LON0 + x0 / MX, LAT0 + y0 / MY, LON0 + x1 / MX, LAT0 + y1 / MY]
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), bounds


def declutter(df: pd.DataFrame, n: int, min_m: float) -> pd.DataFrame:
    """Keep up to n rows (already sorted, biggest first), skipping any closer than min_m to a kept one,
    so number labels never sit on top of each other at city zoom."""
    keep, xy = [], []
    for i, lo, la in zip(df.index, df["longitude"], df["latitude"]):
        x, y = (lo - LON0) * MX, (la - LAT0) * MY
        if all((x - a) ** 2 + (y - b) ** 2 >= min_m ** 2 for a, b in xy):
            keep.append(i)
            xy.append((x, y))
            if len(keep) == n:
                break
    return df.loc[keep]


def build_deck(pts: pd.DataFrame, kind: str, ramp: list[str], *, hex_src: pd.DataFrame, hex_agg: str,
               three_d: bool, hex_radius: int, elev: int, top_n: int, heat_px: int, tip_html: str,
               hex_tip: str, decimals: int = 0) -> tuple[pdk.Deck, float]:
    """pts: one row per camera with latitude, longitude, value, label, tooltip fields."""
    if kind == "Hexagon":  # the hexagons become the points: same colour, label and tooltip logic
        pts = hex_bin(hex_src, hex_radius, hex_agg, decimals)
        pts["label"] = pts["value"].map(lambda v: f"{v:.{decimals}f}")
        pts["cams_txt"] = pts["n_cams"].map(lambda n: f"{n} กล้อง")
    vmax = max(float(pts["value"].max()) if len(pts) else 0, 1e-9)
    pts = pts.copy()
    pts["fill"], _ = color_bins(pts["value"], vmax, ramp)
    pts["r"] = np.where(pts["value"] > 0, 70 + 430 * np.sqrt(pts["value"] / vmax), 45)
    ramp_rgb = [rgb(c) for c in ramp]
    layers = []
    pos = ["longitude", "latitude"]

    if kind == "Heatmap":
        if (pts["value"] > 0).any():
            url, bounds = kde_image(pts, heat_px, ramp)
            layers.append(pdk.Layer("BitmapLayer", None, image=f"'{url}'", bounds=bounds, opacity=1.0))  # quoted = literal string for pydeck
        layers.append(pdk.Layer("ScatterplotLayer", pts, id="cams", get_position=pos, get_radius=4, radius_units="'pixels'",
                                get_fill_color=DOT, stroked=False, pickable=True))
    elif kind == "Scatter":
        layers.append(pdk.Layer("ScatterplotLayer", pts.sort_values("value"), id="cams", get_position=pos, get_radius="r",
                                get_fill_color="fill", stroked=True, get_line_color=rgb(SURFACE),
                                line_width_min_pixels=2, radius_min_pixels=4, pickable=True, auto_highlight=True,
                                highlight_color=HL))
    else:  # Hexagon: 6-sided columns, height = value
        top = 2500 * elev / 4 if three_d else 0
        pts["h"] = pts["value"] / vmax * top
        layers.append(pdk.Layer("ColumnLayer", pts, id="cams", get_position=pos, disk_resolution=6, radius=hex_radius,
                                coverage=0.88, extruded=three_d, get_elevation="h", elevation_scale=1,
                                get_fill_color="fill", get_line_color=rgb(SURFACE), stroked=not three_d,
                                line_width_min_pixels=2, pickable=True, auto_highlight=True,
                                highlight_color=[255, 255, 255, 70]))

    if top_n:
        # label colour = the point's own ramp colour (never the faintest steps, so it stays legible)
        bins = np.digitize(pts["value"].to_numpy(float), [vmax * k / len(ramp) for k in range(1, len(ramp))])
        pts["tcol"] = [rgb(ramp[max(int(b), 2)]) for b in bins]
        lab = declutter(pts[pts["value"] > 0].sort_values("value", ascending=False)[pos + ["label", "value", "tcol"]],
                        top_n, min_m=max(1600, hex_radius * 2 if kind == "Hexagon" else 0))
        # in 3D a label sits on top of its own column, so it stays readable
        top = 2500 * elev / 4 if (kind == "Hexagon" and three_d) else 0
        lab = lab.assign(coord=[[lo, la, top * v / vmax + (80 if top else 0)]
                                for lo, la, v in zip(lab["longitude"], lab["latitude"], lab["value"])])
        # default font + SDF outline: custom font_family/background break text rendering in Streamlit's deck.gl
        layers.append(pdk.Layer("TextLayer", lab, get_position="coord", get_text="label", get_size=17,
                                get_color="tcol", get_pixel_offset=[0, -18],
                                font_settings={"sdf": True}, outline_width=4, outline_color=LABEL_OUT,
                                pickable=False))

    tip = hex_tip if kind == "Hexagon" else tip_html
    view = pdk.ViewState(latitude=13.762, longitude=100.528, zoom=11.25,
                         pitch=50 if (kind == "Hexagon" and three_d) else 0,
                         bearing=-12 if (kind == "Hexagon" and three_d) else 0)
    deck = pdk.Deck(layers=layers, initial_view_state=view, map_provider="carto", map_style=MAP,
                    tooltip={"html": tip, "style": tooltip_style()})
    return deck, vmax


MODES = ["ตรวจพบจริง", "พยากรณ์ความเสี่ยง"]
CLEANED = False
MAP_HELP = {"Heatmap": "Heatmap · ความหนาแน่น", "Scatter": "Scatter · จุดตามกล้อง", "Hexagon": "Hexagon · แท่ง 3D"}


@st.cache_data
def map_thumbs(theme: str, lon: tuple, lat: tuple, val: tuple, w: int = 240, h: int = 150) -> dict[str, str]:
    """Small previews of each map type, drawn from the real camera positions and stop rates."""
    t = THEMES[theme]
    ramp = [tuple(rgb(c)) for c in t["ORANGE"]]
    lon, lat, val = np.array(lon), np.array(lat), np.array(val, float)
    x0, x1, y0, y1 = lon.min() - .02, lon.max() + .02, lat.min() - .015, lat.max() + .015
    px = (lon - x0) / (x1 - x0) * w
    py = (1 - (lat - y0) / (y1 - y0)) * h
    vmax = val.max() or 1
    rng = np.random.default_rng(7)

    def base() -> Image.Image:
        im = Image.new("RGB", (w, h), t["THUMB_BG"])
        d = ImageDraw.Draw(im)
        for _ in range(16):  # a few "roads"
            a_, b_ = rng.uniform(0, [w, h]), rng.uniform(0, [w, h])
            d.line([tuple(a_), tuple(b_)], fill=t["THUMB_ROAD"], width=int(rng.integers(1, 3)))
        river = [(w * .32 + 14 * np.sin(k / 3), k * h / 20) for k in range(21)]
        d.line(river, fill=t["THUMB_ROAD"], width=5)
        return im

    def col(v: float) -> tuple:
        return ramp[min(int(v / vmax * len(ramp)), len(ramp) - 1)]

    out = {}
    # heatmap
    im = base()
    gx, gy = np.meshgrid(np.arange(w), np.arange(h))
    dens = np.zeros((h, w))
    for X, Y, V in zip(px, py, val):
        dens += V * np.exp(-((gx - X) ** 2 + (gy - Y) ** 2) / (2 * 9 ** 2))
    tt = dens / dens.max()
    pos = np.linspace(0, 1, len(ramp))
    rgba = np.zeros((h, w, 4), np.uint8)
    for ch in range(3):
        rgba[..., ch] = np.interp(tt, pos, [c[ch] for c in ramp])
    rgba[..., 3] = (np.clip((tt - .05) / .5, 0, 1) ** .8 * 235).astype(np.uint8)
    im.paste(Image.fromarray(rgba, "RGBA"), (0, 0), Image.fromarray(rgba, "RGBA"))
    out["Heatmap"] = im
    # scatter
    im = base()
    d = ImageDraw.Draw(im)
    for i in np.argsort(val):
        r = 2 + 7 * np.sqrt(val[i] / vmax)
        d.ellipse([px[i] - r, py[i] - r, px[i] + r, py[i] + r], fill=col(val[i]), outline=t["THUMB_BG"])
    out["Scatter"] = im
    # hexagon columns (pseudo 3-D)
    im = base()
    d = ImageDraw.Draw(im)
    R = 9
    q = np.round(px / (1.5 * R)).astype(int)
    cy = np.round((py - (q % 2) * R * .866) / (R * 1.732)).astype(int)
    cells = pd.DataFrame({"q": q, "r": cy, "v": val}).groupby(["q", "r"])["v"].sum()
    cmax = cells.max()
    for (qq, rr), v in sorted(cells.items(), key=lambda kv: kv[0][1]):
        X, Y = qq * 1.5 * R, rr * R * 1.732 + (qq % 2) * R * .866 + 8
        hh = 26 * v / cmax
        c = ramp[min(int(v / cmax * len(ramp)), len(ramp) - 1)]
        dark = tuple(int(ch * .6) for ch in c)
        hexpts = lambda yy: [(X + R * .9 * np.cos(np.radians(60 * k)), yy + R * .9 * .55 * np.sin(np.radians(60 * k)))
                             for k in range(6)]
        d.polygon(hexpts(Y), fill=dark)
        d.rectangle([X - R * .9, Y - hh, X + R * .9, Y], fill=dark)
        d.polygon(hexpts(Y - hh), fill=c)
    out["Hexagon"] = im
    res = {}
    for k, im in out.items():
        buf = io.BytesIO()
        im.save(buf, "PNG")
        res[k] = base64.b64encode(buf.getvalue()).decode()
    return res


def map_picker() -> str:
    """1 x 3 grid of image buttons; the map name shows on hover."""
    if "map_kind" not in st.session_state:
        q = st.query_params.get("map", "Hexagon")
        st.session_state["map_kind"] = q if q in MAP_TYPES else "Hexagon"
    cols = st.columns(3, gap="small")
    for c, k in zip(cols, MAP_TYPES):
        with c:
            st.button(k, key=f"mapbtn_{k}", width="stretch",
                      on_click=lambda k=k: st.session_state.__setitem__("map_kind", k))
    kind = st.session_state["map_kind"]
    st.markdown(f'<div class="mapcap">เลือกอยู่: <b>{MAP_HELP[kind]}</b></div>', unsafe_allow_html=True)
    return kind


def sidebar_controls() -> dict:
    """Every setting lives in the sidebar, grouped in collapsible sections."""
    cfg: dict = {}
    sb = st.sidebar
    sb.markdown('<div class="eyebrow">Bangkok CCTV</div><div style="font-size:1.15rem;font-weight:600;'
                'margin:.1rem 0 .8rem">ตรวจการจอดริมถนน</div>', unsafe_allow_html=True)
    with sb.expander("โหมดและข้อมูล", expanded=True, icon=":material/tune:"):
        q_mode = MODES[1] if st.query_params.get("mode") == "predict" else MODES[0]
        cfg["mode"] = mode = st.selectbox("โหมด", MODES, index=MODES.index(q_mode), key="mode")
        if mode == MODES[0]:
            cfg["metric"] = st.selectbox("วัดเป็น", ["จำนวนครั้ง", "ต่อ 100 ภาพ"], key="d_metric")
        else:
            cfg["model"] = st.selectbox("โมเดล", list(MODELS), format_func=MODELS.get, key="p_model")
    with sb.expander("ช่วงเวลา", expanded=True, icon=":material/schedule:"):
        if mode == MODES[0]:
            cfg["h0"], cfg["h1"] = st.slider("ช่วงเวลาที่ดู", 6, 20, (6, 20), format="%d:00", key="d_hours")
        else:
            cfg["hsel"] = st.slider("เวลาที่พยากรณ์", 6, 20, 18, format="%d:00", key="p_hour")
    if mode == MODES[0]:
        with sb.expander("ตัวกรอง", icon=":material/filter_alt:"):
            cfg["classes"] = vehicle_buttons()
            cfg["types"] = st.multiselect("ประเภทพื้นที่", list(TYPE_TH), default=list(TYPE_TH),
                                          format_func=TYPE_TH.get, key="d_types")
            cfg["min_streak"] = st.selectbox("หยุดนิ่งอย่างน้อย", [2, 3, 4, 5, 6],
                                             format_func=lambda v: f"{(v - 1) * 10} นาที", key="d_streak")
            cfg["dark"] = st.selectbox("ภาพที่มืด", [True, False], key="d_dark",
                                       format_func=lambda v: "รวมภาพมืด" if v else "ไม่รวมภาพมืด",
                                       help="ภาพมืดอาจทำให้ตรวจจับผิดพลาดได้มากกว่า")
    with sb.expander("แผนที่", expanded=True, icon=":material/map:"):
        cfg["kind"] = kind = map_picker()
        cfg["three_d"], cfg["hex_radius"], cfg["elev"], cfg["heat_px"] = False, 450, 4, 700
        cfg["top_n"] = st.slider("ตัวเลขบนแผนที่ (N จุดสูงสุด)", 0, 100, 15, 5, key="topn")
        if kind == "Hexagon":
            cfg["three_d"] = st.toggle("มุมมอง 3D", value=True, key="three_d")
            cfg["hex_radius"] = st.slider("ขนาดช่อง hex (ม.)", 200, 1500, 450, 50, key="hexr")
            if cfg["three_d"]:
                cfg["elev"] = st.slider("ความสูงแท่ง", 1, 10, 4, 1, key="elev")
        elif kind == "Heatmap":
            cfg["heat_px"] = st.slider("การกระจายของ heatmap (ม.)", 250, 2000, 700, 50, key="heat")
    with sb.expander("ธีม", icon=":material/contrast:"):
        for c, k in zip(st.columns(2, gap="small"), THEME_NAMES):
            with c:
                st.button(THEME_NAMES[k], key=f"themebtn_{k}", width="stretch",
                          on_click=lambda k=k: st.session_state.__setitem__("theme", k))
        st.markdown(f'<div class="mapcap">เลือกอยู่: <b>{THEME_NAMES[THEME]}</b></div>', unsafe_allow_html=True)
    with sb.expander("แหล่งรูป CCTV", icon=":material/photo_library:"):
        st.text_input("โฟลเดอร์รูป (มีโฟลเดอร์ย่อยตามรหัสกล้อง)", str(DEFAULT_IMG_ROOT), key="img_root")
        st.caption(("พบโฟลเดอร์รูปแล้ว" if img_root().is_dir() else "ยังไม่พบโฟลเดอร์ — จะแสดงเฉพาะกรอบ")
                   + " · ค่าเริ่มต้นตั้งได้ด้วยตัวแปร CCTV_IMAGE_ROOT")
    sb.markdown(f"<div style='color:{MUTE};font-size:.78rem;margin-top:1rem;line-height:1.7'>"
                f"กล้อง 100 ตัว · {'60,192 ภาพที่ผ่านการ clean (ตัด 1,127)' if CLEANED else '61,319 ภาพ (ยังไม่ clean)'}"
                f"<br>25–31 ส.ค. 2026 · 06:00–21:00<br>"
                f"ตรวจจับรถ: YOLO11n · แผนที่ © OpenStreetMap, © CARTO</div>", unsafe_allow_html=True)
    return cfg


CLASS_ICON = {"car": ":material/directions_car:", "truck": ":material/local_shipping:",
              "bus": ":material/directions_bus:", "motorcycle": ":material/two_wheeler:"}


def vehicle_buttons() -> list[str]:
    """Four icon buttons that toggle each vehicle class on/off (orange = included)."""
    if "cls_sel" not in st.session_state:
        st.session_state["cls_sel"] = list(CLASS_TH)

    def flip(k: str) -> None:
        sel = st.session_state["cls_sel"]
        st.session_state["cls_sel"] = [c for c in sel if c != k] if k in sel else sel + [k]

    st.markdown('<div class="mini-l">ประเภทรถ</div>', unsafe_allow_html=True)
    sel = st.session_state["cls_sel"]
    for c, k in zip(st.columns(4, gap="small"), CLASS_TH):
        with c:
            st.button(CLASS_ICON[k], key=f"vbtn_{k}", help=CLASS_TH[k], width="stretch",
                      type="primary" if k in sel else "secondary", on_click=flip, args=(k,))
    names = " · ".join(CLASS_TH[k] for k in CLASS_TH if k in sel) or "ไม่ได้เลือก — ไม่มีข้อมูลแสดง"
    st.markdown(f'<div class="mapcap">{names}</div>', unsafe_allow_html=True)
    return [k for k in CLASS_TH if k in sel]


def topbar(title: str, chips: list[tuple[str, str]]) -> None:
    ch = "".join(f'<span class="chip">{k} <b>{v}</b></span>' for k, v in chips)
    st.markdown(f'<div class="topbar"><div><div class="eyebrow">Bangkok CCTV</div><div class="t">{title}</div></div>'
                f'<div class="chips">{ch}</div></div>', unsafe_allow_html=True)


# ---------- image viewer (click a point) ----------
@st.cache_data
def load_frames() -> dict:
    return json.loads(FRAMES_JSON.read_text(encoding="utf-8")) if FRAMES_JSON.exists() else {}


def img_root() -> Path:
    return Path(st.session_state.get("img_root", str(DEFAULT_IMG_ROOT))).expanduser()


@st.cache_data(max_entries=4000)
def image_b64(path: str) -> str | None:
    """The original JPEG, base64 — boxes are drawn in the browser, so no re-encoding here."""
    p = Path(path)
    return base64.b64encode(p.read_bytes()).decode() if p.exists() else None


PLAYER_JS = r"""
<script>
const F = __FRAMES__;
const n = F.length;
let i = 0, timer = null;
const $ = id => document.getElementById(id);
const img = $("img"), sl = $("sl");
sl.max = n;
function boxes(f) {
  let h = "";
  for (const b of f.boxes) {
    const [x1, y1, x2, y2, stop, label] = b;
    if (!stop) h += `<rect x="${x1}" y="${y1}" width="${x2 - x1}" height="${y2 - y1}" class="o"/>`;
  }
  for (const b of f.boxes) {
    const [x1, y1, x2, y2, stop, label] = b;
    if (!stop) continue;
    const tw = label.length * 3.9 + 6, ty = y1 > 11 ? y1 - 10 : y2 + 1, tx = Math.max(0, Math.min(x1, f.w - tw - 2));
    h += `<rect x="${x1}" y="${y1}" width="${x2 - x1}" height="${y2 - y1}" class="s"/>` +
         `<rect x="${tx}" y="${ty}" width="${tw}" height="9.5" rx="1.5" class="t"/>` +
         `<text x="${tx + 3}" y="${ty + 7.2}">${label}</text>`;
  }
  return h;
}
function show(k) {
  i = (k + n) % n;
  const f = F[i];
  const st = $("stage2");
  st.style.aspectRatio = f.w + " / " + f.h;
  img.src = f.src || "";
  img.style.visibility = f.src ? "visible" : "hidden";
  const svg = $("svg");
  svg.setAttribute("viewBox", `0 0 ${f.w} ${f.h}`);
  svg.innerHTML = boxes(f);
  sl.value = i + 1;
  $("pos").textContent = (i + 1) + " / " + n;
  $("big").innerHTML = (i + 1) + "<span> / " + n + " ภาพ</span>";
  $("time").textContent = f.time;
  $("cls").innerHTML = f.cls;
  $("mins").textContent = f.mins;
  $("dets").textContent = f.dets + " คัน";
  $("dark").style.display = f.dark ? "block" : "none";
  $("file").textContent = f.file;
  $("nf").style.display = f.src ? "none" : "block";
  $("fill").style.width = (n > 1 ? i / (n - 1) * 100 : 100) + "%";
}
function play() {
  if (timer) return pause();
  if (i === n - 1) show(0);
  $("play").innerHTML = ICON_PAUSE; $("play").title = "หยุด (Space)";
  timer = setInterval(() => { if (i === n - 1 && !$("loop").checked) pause(); else show(i + 1); },
                      +$("spd").value);
}
function pause() {
  clearInterval(timer); timer = null;
  $("play").innerHTML = ICON_PLAY; $("play").title = "เล่น (Space)";
}
const ICON_PLAY = '<svg viewBox="0 0 24 24" width="22" height="22"><path d="M8 5v14l11-7z" fill="currentColor"/></svg>';
const ICON_PAUSE = '<svg viewBox="0 0 24 24" width="22" height="22"><path d="M7 5h4v14H7zM13 5h4v14h-4z" fill="currentColor"/></svg>';
$("play").innerHTML = ICON_PLAY;
$("play").onclick = play;
$("prev").onclick = () => { pause(); show(i - 1); };
$("next").onclick = () => { pause(); show(i + 1); };
sl.oninput = () => { pause(); show(+sl.value - 1); };
$("spd").onchange = () => { if (timer) { pause(); play(); } };
document.addEventListener("keydown", e => {
  if (e.code === "Space") { e.preventDefault(); play(); }
  if (e.key === "ArrowRight") { pause(); show(i + 1); }
  if (e.key === "ArrowLeft") { pause(); show(i - 1); }
});
show(0);
</script>
"""


def player_html(frames: list[dict], height: int) -> str:
    """Self-contained slideshow: play/pause, step, scrub, speed, loop. Runs in the browser, no reruns."""
    c = dict(bg=SURFACE, panel=PANEL, line=LINE, ink=INK, mute=MUTE, acc=ORANGE[2], acc2=ORANGE[3])
    img_h = height - 70
    return f"""
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Thai:wght@400;500;600&display=swap" rel="stylesheet">
<style>
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: 'IBM Plex Sans Thai', sans-serif; color: {c['ink']}; background: transparent; }}
.wrap {{ display: grid; grid-template-columns: minmax(0, 1fr) 250px; gap: 18px; }}
.stage {{ position: relative; background: #000; border-radius: 10px; overflow: hidden; height: {img_h}px;
  display: flex; align-items: center; justify-content: center; }}
.stage2 {{ position: relative; height: 100%; max-width: 100%; background: #15181d; }}
.stage2 img, .stage2 svg {{ position: absolute; inset: 0; width: 100%; height: 100%; display: block; }}
svg .o {{ fill: none; stroke: #78c8ff; stroke-width: 1.2; }}
svg .s {{ fill: rgba(231,102,36,.14); stroke: #e76624; stroke-width: 1.8; }}
svg .t {{ fill: #e76624; }}
svg text {{ font: 600 7px Arial, sans-serif; fill: #0f1115; }}
.nf {{ position: absolute; left: 10px; bottom: 10px; font-size: 12px; color: #ddd; background: rgba(0,0,0,.6);
  padding: 3px 8px; border-radius: 6px; display: none; }}
.info .big {{ font-size: 28px; font-weight: 600; font-variant-numeric: tabular-nums; line-height: 1.1; }}
.info .big span {{ font-size: 15px; color: {c['mute']}; font-weight: 400; }}
.k {{ color: {c['mute']}; font-size: 12px; margin-top: 12px; }}
.v {{ font-size: 15px; font-weight: 500; }}
.acc {{ color: {c['acc2']}; }}
.legend {{ color: {c['mute']}; font-size: 12px; margin-top: 16px; line-height: 1.7; }}
.file {{ color: {c['mute']}; font-size: 11px; margin-top: 10px; word-break: break-all; }}
.ctrl {{ display: flex; align-items: center; gap: 10px; margin-top: 12px; }}
button {{ background: {c['panel']}; color: {c['ink']}; border: 1px solid {c['line']}; border-radius: 999px;
  height: 38px; min-width: 38px; display: inline-flex; align-items: center; justify-content: center;
  cursor: pointer; padding: 0 10px; font: inherit; }}
button:hover {{ border-color: {c['mute']}; }}
#play {{ background: {c['acc']}; border-color: {c['acc']}; color: #fff; width: 46px; height: 46px; }}
.track {{ position: relative; flex: 1; height: 38px; display: flex; align-items: center; }}
.bar {{ position: absolute; left: 0; right: 0; height: 4px; border-radius: 4px; background: {c['line']}; }}
#fill {{ position: absolute; left: 0; height: 4px; border-radius: 4px; background: {c['acc']}; }}
input[type=range] {{ position: relative; width: 100%; margin: 0; background: transparent; -webkit-appearance: none; }}
input[type=range]::-webkit-slider-thumb {{ -webkit-appearance: none; width: 16px; height: 16px; border-radius: 50%;
  background: {c['acc']}; border: 2px solid {c['bg']}; cursor: pointer; }}
input[type=range]::-webkit-slider-runnable-track {{ height: 16px; background: transparent; }}
#pos {{ font-variant-numeric: tabular-nums; color: {c['mute']}; font-size: 13px; min-width: 70px; text-align: right; }}
select {{ background: {c['panel']}; color: {c['ink']}; border: 1px solid {c['line']}; border-radius: 8px;
  height: 34px; font: inherit; font-size: 13px; padding: 0 6px; }}
label {{ color: {c['mute']}; font-size: 13px; display: inline-flex; gap: 4px; align-items: center; }}
</style>
<div class="wrap">
  <div>
    <div class="stage"><div class="stage2" id="stage2"><img id="img" alt="">
      <svg id="svg" preserveAspectRatio="none"></svg></div>
      <div class="nf" id="nf">ไม่พบไฟล์รูป · แสดงเฉพาะกรอบ</div></div>
    <div class="ctrl">
      <button id="prev" title="ภาพก่อน (←)"><svg viewBox="0 0 24 24" width="18" height="18"><path d="M6 6h2v12H6zm3.5 6 8.5 6V6z" fill="currentColor"/></svg></button>
      <button id="play" title="เล่น (Space)"></button>
      <button id="next" title="ภาพถัดไป (→)"><svg viewBox="0 0 24 24" width="18" height="18"><path d="M16 6h2v12h-2zM6 18l8.5-6L6 6z" fill="currentColor"/></svg></button>
      <div class="track"><div class="bar"></div><div id="fill"></div><input type="range" id="sl" min="1" value="1"></div>
      <span id="pos"></span>
      <select id="spd" title="ความเร็ว"><option value="700">ช้า</option><option value="300" selected>ปกติ</option><option value="150">เร็ว</option><option value="70">เร็วมาก</option></select>
      <label><input type="checkbox" id="loop" checked>วน</label>
    </div>
  </div>
  <div class="info">
    <div class="big" id="big"></div>
    <div class="k">เวลา</div><div class="v" id="time"></div>
    <div class="k">รถที่หยุดนิ่ง</div><div class="v" id="cls"></div>
    <div class="k">หยุดนิ่งนานประมาณ</div><div class="v" id="mins"></div>
    <div class="k">รถทั้งหมดที่ YOLO เจอในภาพ</div><div class="v" id="dets"></div>
    <div class="k" id="dark" style="display:none">ภาพมืด · อาจคลาดเคลื่อน</div>
    <div class="legend"><span style="color:#e76624">■</span> กรอบส้ม = รถที่หยุดนิ่งใกล้ขอบถนน<br>
      <span style="color:#78c8ff">□</span> กรอบฟ้า = รถคันอื่นที่ตรวจพบ<br>
      Space = เล่น/หยุด · ← → = เลื่อนภาพ</div>
    <div class="file" id="file"></div>
  </div>
</div>
""" + PLAYER_JS.replace("__FRAMES__", json.dumps(frames, ensure_ascii=False))


@st.dialog("ภาพที่ตรวจจับได้", width="large")
def frame_viewer(cam_id: str, rows: pd.DataFrame, scope: str) -> None:
    frames = load_frames()
    name = rows["name_th"].iloc[0] if "name_th" in rows and len(rows) else cam_id
    by_frame = list(rows.groupby("frame", sort=False))
    n = len(by_frame)
    st.markdown(f"<div style='font-size:1.15rem;font-weight:600'>{name}</div>"
                f"<div style='color:{MUTE};font-size:.86rem;margin-bottom:.4rem'>กล้อง {cam_id} · "
                f"พบรถหยุดนิ่ง {len(rows)} คัน ใน <b style='color:{INK}'>{n} ภาพ</b> · {scope}</div>",
                unsafe_allow_html=True)
    if n == 0:
        st.info("กล้องนี้ไม่มีภาพที่พบรถหยุดนิ่งตามตัวกรองตอนนี้ ลองขยายช่วงเวลาหรือตัวกรองดูครับ")
        return
    root = img_root()
    out, missing = [], 0
    for frame, fr in by_frame:
        rec = frames.get(f"{cam_id}/{frame}")
        if rec is None:
            missing += 1
            continue
        targets = [(r["class"], round(float(r["conf"]), 5), int((r["streak"] - 1) * 10)) for _, r in fr.iterrows()]
        bx = []
        for cls, conf, x1, y1, x2, y2 in rec["det"]:
            t = next((t for t in targets if t[0] == cls and abs(t[1] - conf) < 2e-4), None)
            bx.append([x1, y1, x2, y2, bool(t), f"STOPPED {t[2]}-{t[2] + 10} min | {cls} {conf:.2f}" if t else ""])
        b64 = image_b64(str(root / cam_id / frame))
        r0 = fr.iloc[0]
        out.append({
            "src": f"data:image/jpeg;base64,{b64}" if b64 else None, "w": rec["w"], "h": rec["h"], "boxes": bx,
            "time": f"{pd.Timestamp(r0['time']):%d %b %Y · %H:%M} น.",
            "cls": "<br>".join(f"<span class='acc'>{CLASS_TH.get(c, c)}</span> · ความมั่นใจ {cf:.0%}"
                               for c, cf, _ in targets),
            "mins": f"{targets[0][2]}–{targets[0][2] + 10} นาที",
            "dets": len(rec["det"]), "dark": bool(r0["is_dark"]), "file": frame})
    if not out:
        st.warning("ไม่พบข้อมูลกรอบของภาพกล้องนี้ — รัน `python dashboard/build_frames.py` ก่อน")
        return
    components.html(player_html(out, 600), height=600)
    if missing:
        st.caption(f"ข้ามไป {missing} ภาพที่ไม่มีข้อมูลกรอบ")


def picked_camera(ev) -> str | None:
    try:
        objs = ev.selection["objects"].get("cams") or []
    except (AttributeError, KeyError, TypeError):
        return None
    if not objs:
        return None
    cid = objs[0].get("camera_id")
    return str(cid) if cid not in (None, "") else None


def open_viewer_on_click(ev, cand_rows: pd.DataFrame, cams: pd.DataFrame, scope: str,
                         first_hour: int | None = None) -> None:
    cid = picked_camera(ev)
    if cid is None:
        st.session_state["last_pick"] = None
        return
    if st.session_state.get("last_pick") == cid:
        return  # already shown; closing the dialog must not reopen it on the next rerun
    st.session_state["last_pick"] = cid
    rows = cand_rows[cand_rows["camera_id"] == cid].copy()
    rows["name_th"] = cams.set_index("camera_id")["name_th"].get(cid, cid)
    rows = rows.sort_values("time")
    if first_hour is not None:
        rows = pd.concat([rows[rows["hour"] == first_hour], rows[rows["hour"] != first_hour]])
    frame_viewer(cid, rows, scope)


# ---------- pages ----------
def page_detected(cams, hour, cand, cfg):
    metric, h0, h1 = cfg["metric"], cfg["h0"], cfg["h1"]
    classes, types, min_streak, dark = cfg["classes"], cfg["types"], cfg["min_streak"], cfg["dark"]
    kind, three_d, hex_radius, elev, heat_px, top_n = (cfg[k] for k in
                                                       ("kind", "three_d", "hex_radius", "elev", "heat_px", "top_n"))
    topbar("จุดไหนมีรถหยุด/จอดริมถนนมากที่สุด",
           [("โหมด", "ตรวจพบจริง"), ("วัด", metric), ("เวลา", f"{h0:02d}:00–{h1:02d}:59"),
            ("แผนที่", kind + (" 3D" if kind == "Hexagon" and three_d else ""))])

    cam_f = cams[cams["cluster_name"].isin(types)]
    c = cand[cand["camera_id"].isin(cam_f["camera_id"]) & cand["class"].isin(classes)
             & (cand["streak"] >= min_streak) & (dark | ~cand["is_dark"].astype(bool))]
    c_h = c[c["hour"].between(h0, h1)]
    hr = hour[hour["camera_id"].isin(cam_f["camera_id"])]
    frames = hr[hr["hour"].between(h0, h1)].groupby("camera_id")["frames"].sum()
    n = c_h.groupby("camera_id").size()
    peak = (c_h.groupby(["camera_id", "hour"]).size().rename("k").reset_index()
            .sort_values(["camera_id", "k"]).drop_duplicates("camera_id", keep="last").set_index("camera_id")["hour"])
    g = cam_f.set_index("camera_id").join(frames.rename("frames_h")).join(n.rename("count")).join(peak.rename("peak"))
    g["count"] = g["count"].fillna(0).astype(int)
    g["rate"] = (g["count"] / g["frames_h"] * 100).fillna(0)
    is_rate = metric == "ต่อ 100 ภาพ"
    g["value"] = g["rate"] if is_rate else g["count"]
    g["label"] = g["value"].map(lambda v: f"{v:.1f}" if is_rate else f"{v:.0f}")
    g["peak_txt"] = g["peak"].map(lambda h: f"{int(h):02d}:00" if pd.notna(h) else "—")
    g["rate_txt"] = g["rate"].map(lambda v: f"{v:.1f}")
    g = g.reset_index()

    tot = int(g["count"].sum())
    tot_frames = g["frames_h"].sum()
    by_h = c.groupby("hour").size().reindex(range(6, 21), fill_value=0)
    fr_h = hr.groupby("hour")["frames"].sum().reindex(range(6, 21))
    rate_h = by_h / fr_h * 100
    in_rng = rate_h.loc[h0:h1]
    top = g.nlargest(1, "value").iloc[0] if tot else None

    names = cams.set_index("camera_id")["name_th"]
    hex_src = (c_h[["longitude", "latitude", "camera_id"]].assign(w=1, name_th=c_h["camera_id"].map(names).values)
               if not is_rate else g[["longitude", "latitude", "name_th", "camera_id"]].assign(w=g["rate"]))
    unit = "ครั้ง/100 ภาพ" if is_rate else "ครั้ง"
    tip = (f"<div style='font-weight:600;font-size:14px'>{{name_th}}</div>"
           f"<div style='color:{MUTE};margin-bottom:6px'>{{location_en}}</div>"
           f"<div><span style='font-size:20px;font-weight:600'>{{count}}</span> ครั้ง · "
           f"<b>{{rate_txt}}</b> ต่อ 100 ภาพ</div>"
           f"<div style='color:{MUTE}'>พบบ่อยสุด {{peak_txt}} · {{type_th}} · กล้อง {{camera_id}}</div>"
           f"<div style='color:{ORANGE[3]};margin-top:6px;font-size:12px'>คลิกเพื่อดูภาพที่ตรวจจับได้</div>")
    hex_tip = (f"<div><span style='font-size:20px;font-weight:600'>{{label}}</span> "
               f"{'ครั้ง/100 ภาพ (กล้องที่สูงสุดในช่อง)' if is_rate else 'ครั้ง ในช่องนี้'}</div>"
               f"<div style='color:{MUTE};max-width:320px'>{{cams_txt}} · {{names}}</div>"
               f"<div style='color:{ORANGE[3]};margin-top:6px;font-size:12px'>คลิกเพื่อดูภาพที่ตรวจจับได้</div>")
    deck, vmax = build_deck(g, kind, ORANGE, hex_src=hex_src, hex_agg="MAX" if is_rate else "SUM", three_d=three_d,
                      hex_radius=hex_radius, elev=elev, top_n=top_n, heat_px=heat_px, tip_html=tip, hex_tip=hex_tip,
                      decimals=1 if is_rate else 0)
    ev = st.pydeck_chart(deck, height=760, width="stretch", on_select="rerun",
                         selection_mode="single-object", key=f"d_map_{kind}")
    open_viewer_on_click(ev, c_h, cams, f"ช่วง {h0:02d}:00–{h1:02d}:59 · ตามตัวกรองที่เลือก")
    if kind == "Heatmap":
        legend(ORANGE, None, "ความหนาแน่น น้อย → มาก (ชี้จุดเพื่อดูตัวเลขของแต่ละกล้อง)")
    else:
        brk = [f"{vmax * k / 5:.{1 if is_rate else 0}f}" for k in range(1, 6)]
        extra = " · ขนาดวงตามค่า · จุดเทา = ไม่พบ" if kind == "Scatter" else (
            " ต่อช่อง hex" + (" · ความสูงแท่ง = ค่าเดียวกัน" if three_d else ""))
        legend(ORANGE, brk, f"{unit}{extra} · ช่วงสี ≤")
    st.markdown('<div class="pagesub">รถที่ YOLO ตรวจพบว่าหยุดนิ่งชิดขอบถนนตั้งแต่ 10 นาทีขึ้นไป จากกล้อง 100 ตัว '
                'ภาพที่ผ่านการ clean ช่วง 25–31 ส.ค. 2026 (ตัดภาพค้าง/เสียออกแล้ว) ใช้เป็นจุดที่ต้องตรวจสอบเรื่องการจอดผิดกฎหมาย</div>',
                unsafe_allow_html=True)
    kpis([
        ("รถหยุดนิ่งที่ตรวจพบ", f"{tot:,}", f"{h0:02d}:00–{h1:02d}:59 · {len(g)} กล้อง"),
        ("อัตราเฉลี่ย", f"{tot / tot_frames * 100:.1f}" if tot_frames else "0", "ครั้ง ต่อ 100 ภาพ"),
        ("จุดที่พบมากที่สุด", f"{top['label']}" if top is not None else "—",
         f"{top['name_th']}" if top is not None else "ไม่มีข้อมูลตามตัวกรอง"),
        ("ชั่วโมงที่พบบ่อยสุด", f"{int(in_rng.idxmax()):02d}:00" if in_rng.notna().any() and in_rng.max() > 0 else "—",
         f"{in_rng.max():.1f} ครั้ง/100 ภาพ" if in_rng.notna().any() else ""),
    ], ORANGE)

    left, right = st.columns([1, 1.15], gap="large")
    with left:
        section("ช่วงเวลาที่พบบ่อย", "ครั้งต่อ 100 ภาพ ในแต่ละชั่วโมง (ทุกกล้องตามตัวกรอง) · แท่งสีคือช่วงที่เลือก")
        df = pd.DataFrame({"hour": range(6, 21), "rate": rate_h.values, "count": by_h.values})
        df["in"] = df["hour"].between(h0, h1)
        df["h"] = df["hour"].map(lambda h: f"{h:02d}")
        base = alt.Chart(df).encode(x=alt.X("h:O", title="ชั่วโมง", axis=alt.Axis(labelAngle=0)))
        bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=16).encode(
            y=alt.Y("rate:Q", title="ครั้ง / 100 ภาพ", axis=alt.Axis(tickCount=4)),
            color=alt.condition("datum.in", alt.value(ORANGE[2]), alt.value(DIM_BAR)),
            tooltip=[alt.Tooltip("h:O", title="ชั่วโมง"), alt.Tooltip("rate:Q", title="ต่อ 100 ภาพ", format=".1f"),
                     alt.Tooltip("count:Q", title="จำนวนครั้ง")])
        pk = df[df["in"]].nlargest(1, "rate")
        lbl = alt.Chart(pk).mark_text(dy=-8, color=ORANGE[3] if THEME == "dark" else ORANGE[2], fontWeight=600).encode(
            x="h:O", y="rate:Q", text=alt.Text("rate:Q", format=".1f"))
        st.altair_chart(style_chart((bars + lbl).properties(height=270)), width="stretch")
    with right:
        section("10 จุดที่พบมากที่สุด", f"เรียงตาม{metric} · ช่วง {h0:02d}:00–{h1:02d}:59")
        t = g[g["count"] > 0].nlargest(10, "value")
        table = pd.DataFrame({
            "จุด": t["name_th"], "ประเภทพื้นที่": t["type_th"], "ครั้ง": t["count"],
            "ต่อ 100 ภาพ": t["rate"].round(1), "พบบ่อยสุด": t["peak_txt"]})
        st.dataframe(table, hide_index=True, width="stretch", height=390, column_config={
            "จุด": st.column_config.TextColumn(width="medium"),
            "ประเภทพื้นที่": st.column_config.TextColumn(width="small"),
            "ครั้ง": st.column_config.NumberColumn(format="%d", width="small"),
            "ต่อ 100 ภาพ": st.column_config.ProgressColumn(format="%.1f", min_value=0, width="small",
                                                             max_value=float(max(g["rate"].max(), 1))),
            "พบบ่อยสุด": st.column_config.TextColumn(width="small")})

    st.markdown('<div class="note">“รถหยุดนิ่ง” คือกล่องรถที่อยู่ตำแหน่งเดิมต่อเนื่อง 2–6 เฟรม (ประมาณ 10–60 นาที) '
                'ใกล้เส้นขอบถนนที่ระบบร่างอัตโนมัติ ยังไม่ใช่การยืนยันว่าผิดกฎหมาย ต้องให้เจ้าหน้าที่ตรวจภาพก่อน · '
                'ภาพห่างกันประมาณ 10 นาที รถ 2 คันที่จอดจุดเดียวกันอาจถูกนับเป็นคันเดียว</div>',
                unsafe_allow_html=True)


def page_predicted(cams, hour, cand, loo, res, cfg):
    model, hsel = cfg["model"], cfg["hsel"]
    kind, three_d, hex_radius, elev, heat_px, top_n = (cfg[k] for k in
                                                       ("kind", "three_d", "hex_radius", "elev", "heat_px", "top_n"))
    topbar("ช่วงเวลาไหน ที่ไหน เสี่ยงมีรถจอดผิดที่",
           [("โหมด", "พยากรณ์"), ("โมเดล", model.split("_")[0]), ("เวลา", f"{hsel:02d}:00"),
            ("แผนที่", kind + (" 3D" if kind == "Hexagon" and three_d else ""))])

    fac = hour_factor(hour, cams)
    level = loo.set_index("camera_id")[f"stop_rate|loo|{model}"].rename("level")
    g = cams.set_index("camera_id").join(level)
    g["factor"] = [fac.get((cl, hsel), 1.0) for cl in g["cluster_name"]]
    g["value"] = (g["level"] * g["factor"]).clip(lower=0)
    actual = hour[hour["hour"] == hsel].set_index("camera_id")["stops_per_100_frames"]
    g["actual"] = actual.reindex(g.index).fillna(0)
    g["band"] = np.select([g["value"] >= HIGH, g["value"] >= MID], ["สูง", "กลาง"], "ต่ำ")
    g["label"] = g["value"].map(lambda v: f"{v:.1f}")
    g["pred_txt"] = g["label"]
    g["act_txt"] = g["actual"].map(lambda v: f"{v:.1f}")
    g = g.reset_index()

    m = res[(res["target"] == "stop_rate") & (res["cv"] == "loo")].set_index("method")
    top = g.nlargest(1, "value").iloc[0]

    tip = (f"<div style='font-weight:600;font-size:14px'>{{name_th}}</div>"
           f"<div style='color:{MUTE};margin-bottom:6px'>{{location_en}}</div>"
           f"<div>พยากรณ์ <span style='font-size:20px;font-weight:600'>{{pred_txt}}</span> ครั้ง/100 ภาพ"
           f" · ความเสี่ยง<b>{{band}}</b></div>"
           f"<div style='color:{MUTE}'>เกิดจริงชั่วโมงนี้ {{act_txt}} · {{type_th}} · กล้อง {{camera_id}}</div>"
           f"<div style='color:{ORANGE[3]};margin-top:6px;font-size:12px'>คลิกเพื่อดูภาพที่ตรวจจับได้</div>")
    hex_tip = (f"<div>พยากรณ์ <span style='font-size:20px;font-weight:600'>{{label}}</span> ครั้ง/100 ภาพ</div>"
               f"<div style='color:{MUTE};max-width:320px'>จุดที่เสี่ยงสุดในช่อง · {{cams_txt}} · {{names}}</div>"
               f"<div style='color:{ORANGE[3]};margin-top:6px;font-size:12px'>คลิกเพื่อดูภาพที่ตรวจจับได้</div>")
    hex_src = g[["longitude", "latitude", "name_th", "camera_id"]].assign(w=g["value"])
    deck, vmax = build_deck(g, kind, BLUE, hex_src=hex_src, hex_agg="MAX", three_d=three_d, hex_radius=hex_radius,
                      elev=elev, top_n=top_n, heat_px=heat_px, tip_html=tip, hex_tip=hex_tip, decimals=1)
    ev = st.pydeck_chart(deck, height=760, width="stretch", on_select="rerun",
                         selection_mode="single-object", key=f"p_map_{kind}")
    open_viewer_on_click(ev, cand, cams, f"ทุกช่วงเวลา · เวลาที่เลือก {hsel:02d}:00 แสดงก่อน", first_hour=hsel)
    if kind == "Heatmap":
        legend(BLUE, None, "เสี่ยงน้อย → เสี่ยงมาก (ชี้จุดเพื่อดูตัวเลขของแต่ละกล้อง)")
    else:
        legend(BLUE, [f"{vmax * k / 5:.1f}" for k in range(1, 6)],
               "พยากรณ์ ครั้ง/100 ภาพ" + (" (สูงสุดในช่อง hex)" if kind == "Hexagon" else "") + " · ช่วงสี ≤")
    st.markdown('<div class="pagesub">ระดับความเสี่ยงของแต่ละจุดมาจากโมเดลที่ทำนายโดยไม่เห็นข้อมูลของกล้องนั้นเอง '
                '(leave-one-out) แล้วคูณด้วยรูปแบบรายชั่วโมงของพื้นที่ประเภทเดียวกัน</div>', unsafe_allow_html=True)
    kpis([
        ("เวลาที่เลือก", f"{hsel:02d}:00", f"ถึง {hsel:02d}:59 น."),
        ("จุดเสี่ยงสูง", f"{int((g['band'] == 'สูง').sum())}", f"≥ {HIGH:.0f} ครั้ง/100 ภาพ · กลาง {int((g['band'] == 'กลาง').sum())} จุด"),
        ("จุดเสี่ยงที่สุด", top["label"], top["name_th"]),
        ("ความคลาดเคลื่อนโมเดล", f"±{m.loc[model, 'MAE']:.2f}",
         f"MAE ต่อจุด · ถ้าเดาค่าเฉลี่ย ±{m.loc['global_mean', 'MAE']:.2f}"),
    ], BLUE)

    left, right = st.columns([1.1, 1], gap="large")
    with left:
        section("ความเสี่ยงตามประเภทพื้นที่ × ชั่วโมง", "ค่าเฉลี่ยพยากรณ์ ครั้งต่อ 100 ภาพ · กรอบขาวคือเวลาที่เลือก")
        rows = []
        for cl, sub in g.groupby("cluster_name"):
            lv = sub["level"].mean()
            for h in range(6, 21):
                rows.append({"type": TYPE_TH[cl], "h": f"{h:02d}", "v": lv * fac.get((cl, h), 1.0)})
        mdf = pd.DataFrame(rows)
        order = (mdf.groupby("type")["v"].mean().sort_values(ascending=False).index.tolist())
        vmax = mdf["v"].max()
        base = alt.Chart(mdf).encode(x=alt.X("h:O", title="ชั่วโมง", axis=alt.Axis(labelAngle=0)),
                                     y=alt.Y("type:N", title=None, sort=order))
        rect = base.mark_rect(cornerRadius=3, stroke=SURFACE, strokeWidth=2).encode(
            color=alt.Color("v:Q", scale=alt.Scale(range=BLUE, domain=[0, vmax])),
            tooltip=[alt.Tooltip("type:N", title="พื้นที่"), alt.Tooltip("h:O", title="ชั่วโมง"),
                     alt.Tooltip("v:Q", title="พยากรณ์ /100 ภาพ", format=".1f")])
        txt = base.mark_text(fontSize=11).encode(
            text=alt.Text("v:Q", format=".1f"),
            color=alt.condition(f"datum.v > {vmax * 0.6}", alt.value(HI_TXT), alt.value(INK)))
        sel = alt.Chart(mdf[mdf["h"] == f"{hsel:02d}"]).mark_rect(
            fill=None, stroke=INK, strokeWidth=1.5, cornerRadius=3).encode(x="h:O", y=alt.Y("type:N", sort=order))
        st.altair_chart(style_chart((rect + txt + sel).properties(height=230)), width="stretch")
    with right:
        section(f"10 จุดเสี่ยงสูงสุด เวลา {hsel:02d}:00", "ครั้งต่อ 100 ภาพ · เทียบค่าพยากรณ์กับที่เกิดจริงในชั่วโมงเดียวกัน")
        t = g.nlargest(10, "value")
        table = pd.DataFrame({"จุด": t["name_th"], "ระดับ": t["band"], "พยากรณ์": t["value"].round(1),
                              "เกิดจริง": t["actual"].round(1)})
        st.dataframe(table, hide_index=True, width="stretch", height=390, column_config={
            "จุด": st.column_config.TextColumn(width="medium"),
            "ระดับ": st.column_config.TextColumn(width="small"),
            "พยากรณ์": st.column_config.ProgressColumn("พยากรณ์", format="%.1f", min_value=0, width="small",
                                                       max_value=float(g["value"].max())),
            "เกิดจริง": st.column_config.NumberColumn("เกิดจริง", format="%.1f", width="small")})

    with st.expander("โมเดลนี้คำนวณอย่างไร และแม่นแค่ไหน"):
        st.markdown(
            f"- **ระดับของแต่ละจุด** = ค่าที่โมเดลทำนายอัตรารถหยุดนิ่งของกล้องนั้น โดยฝึกจากกล้องอีก 99 ตัว "
            f"(leave-one-out, `analysis/kriging/`) จึงเป็นการทำนายจริง ไม่ได้ลอกค่าที่เกิดขึ้น\n"
            f"- **รูปแบบตามเวลา** = อัตราการหยุดในชั่วโมงนั้นของพื้นที่ประเภทเดียวกัน เทียบกับค่าเฉลี่ยทั้งวัน (ปรับเรียบ 3 ชั่วโมง)\n"
            f"- **ความเสี่ยง** = ระดับ × รูปแบบตามเวลา · สูง ≥ {HIGH:.0f}, กลาง {MID:.0f}–{HIGH:.0f}, ต่ำ < {MID:.0f} ครั้งต่อ 100 ภาพ\n"
            f"- ค่าที่เกิดจริงในหน้านี้ใช้ข้อมูลที่ clean แล้ว แต่โมเดลของทีมฝึกจากข้อมูลก่อน clean "
            f"(ต่างกันราว 2% ของรถหยุดนิ่ง) ถ้าต้องการให้ตรงกันต้องรัน `analysis/kriging/kriging.py` ใหม่\n"
            f"- โมเดลอธิบายความต่างระหว่างจุดได้เพียงบางส่วน (R² ของ GraphSAGE ≈ 0.21) ใช้จัดลำดับจุดที่ควรไปตรวจก่อน "
            f"ไม่ใช่ตัวเลขที่แม่นยำรายจุด")
        mt = m.loc[[k for k in MODELS] + ["global_mean"], ["MAE", "R2"]].rename(
            index={**MODELS, "global_mean": "ค่าเฉลี่ยทั้งเมือง (ฐานเปรียบเทียบ)"}).round(3)
        st.dataframe(mt, width="stretch")


# ---------- app ----------
def main():
    st.set_page_config(page_title="Bangkok CCTV · Parking risk", page_icon="🚦", layout="wide",
                       initial_sidebar_state="expanded")
    need = [A / "data/powerbi/cameras.csv", A / "data/powerbi/stop_candidates.csv", A / "kriging/loo_predictions.csv"]
    if not all(p.exists() for p in need):
        st.error("ไม่พบไฟล์ใน analysis/ — checkout branch `analysis/eda` ก่อน แล้วรันจาก root ของ repo")
        st.stop()
    cams, hour, cand, loo, res = load()
    global CLEANED
    CLEANED = cams.attrs.get("cleaned", False)
    apply_theme(st.session_state.get("theme", "dark"))
    thumbs = map_thumbs(THEME, tuple(cams["longitude"]), tuple(cams["latitude"]), tuple(cams["stop_rate"]))
    css_slot = st.empty()
    cfg = sidebar_controls()
    lo, la, sr = tuple(cams["longitude"]), tuple(cams["latitude"]), tuple(cams["stop_rate"])
    theme_thumbs = {k: map_thumbs(k, lo, la, sr)["Scatter"] for k in THEMES}
    css_slot.markdown(css(thumbs, cfg["kind"], theme_thumbs), unsafe_allow_html=True)

    if cfg["mode"] == MODES[0]:
        page_detected(cams, hour, cand, cfg)
    else:
        page_predicted(cams, hour, cand, loo, res, cfg)


if __name__ == "__main__":
    main()
