"""Streamlit review UI for the Bangkok CCTV vision prototype.

Run from the project root with:
  streamlit run src/vision/streamlit_app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import streamlit as st
from ultralytics import YOLO

from vision.analyze import analyze
from vision.temporal_review import frame_timestamp, link_vehicle_detections, select_consecutive_frames

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMAGE_ROOT = ROOT / "100_cameras/cctv_images"
DEFAULT_MODEL = ROOT / "models/yolo11n.pt"
GEOMETRY_DIR = ROOT / "reports/vision_demo/road_geometry"
OUTPUT_DIR = ROOT / "reports/vision_demo/streamlit_poc"


@st.cache_resource(show_spinner="Loading vehicle detector…")
def load_model(model_path: str):
    return YOLO(model_path)


def read_config(camera_id: str) -> dict:
    config_path = GEOMETRY_DIR / f"camera_{camera_id}_geometry.json"
    if config_path.exists():
        return json.loads(config_path.read_text(encoding="utf-8"))
    return {
        "camera_id": camera_id,
        "status": "draft_unverified",
        "coordinate_note": "Normalized image coordinates [0,1]. Verify on representative day/night/rain frames.",
        "road_polygon": [],
        "lane_lines": [],
        "curb_lines": [],
        "restricted_zones": [],
    }


st.set_page_config(page_title="Bangkok CCTV Review PoC", page_icon="🚦", layout="wide")
st.title("Bangkok CCTV — detection & geometry review")
st.warning(
    "PoC สำหรับช่วยคัดกรองเท่านั้น: YOLO ตรวจรถ ไม่ได้จำแนกการกระทำผิดกฎหมาย; "
    "เส้น/เขตในไฟล์ draft ยังไม่ผ่านการยืนยัน และภาพเดียวใช้ยืนยันการจอดหรือคร่อมเลนไม่ได้"
)
st.info(
    "ภาพชุดนี้ห่างกันโดยทั่วไปประมาณ 10 นาที: temporal review จึงแสดงเพียง candidate ว่าพบรถบริเวณเดิมซ้ำ "
    "ไม่ใช่การติดตามรถคันเดิมหรือเวลาจอดต่อเนื่อง; การคร่อมเลนต้องใช้วิดีโอหรือภาพถี่กว่านี้"
)

with st.sidebar:
    st.header("Input & model")
    image_root = Path(st.text_input("Image root", str(DEFAULT_IMAGE_ROOT))).expanduser()
    model_path = Path(st.text_input("YOLO model file", str(DEFAULT_MODEL))).expanduser()
    confidence = st.slider("Detection confidence", 0.05, 0.90, 0.20, 0.05)
    preprocessing = st.selectbox("Inference preprocessing", ["raw", "gamma", "clahe"], help="Enhancement is used only for inference; the original is shown and retained.")

if not image_root.is_dir():
    st.error(f"Image folder not found: {image_root}")
    st.stop()
camera_ids = sorted(p.name for p in image_root.iterdir() if p.is_dir())
if not camera_ids:
    st.error("No camera folders found under the selected image root.")
    st.stop()

selected_camera = st.selectbox("Camera", camera_ids)
frame_paths = sorted(p for p in (image_root / selected_camera).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
if not frame_paths:
    st.error("No image frames found in this camera folder.")
    st.stop()
selected_frame = st.selectbox("Frame", frame_paths, format_func=lambda p: p.name)

default_config = read_config(selected_camera)
editor_key = f"geometry_json_{selected_camera}"
if editor_key not in st.session_state:
    st.session_state[editor_key] = json.dumps(default_config, ensure_ascii=False, indent=2)

left, right = st.columns([1, 1])
with left:
    st.subheader("Camera geometry config")
    st.caption("Coordinates normalized to 0–1. JSON supports road_polygon, lane_lines, curb_lines, restricted_zones.")
    config_text = st.text_area("Edit geometry JSON", key=editor_key, height=340, label_visibility="collapsed")
    try:
        config_override = json.loads(config_text)
        if not isinstance(config_override, dict):
            raise ValueError("Config must be a JSON object.")
        st.success(f"Geometry status: {config_override.get('status', 'unverified')}")
    except Exception as exc:
        config_override = None
        st.error(f"Invalid geometry JSON: {exc}")
    st.download_button("Download edited config", config_text, file_name=f"camera_{selected_camera}_geometry.json", mime="application/json", disabled=config_override is None)

with right:
    st.subheader("Selected source frame")
    raw = cv2.imread(str(selected_frame))
    if raw is None:
        st.error("Could not decode this image.")
        st.stop()
    st.image(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB), caption=f"{selected_camera} · {selected_frame.name}", width="stretch")

if st.button("Run detection and show geometry", type="primary", disabled=config_override is None):
    if not model_path.is_file():
        st.error(f"Model file not found: {model_path}")
    else:
        try:
            detector = load_model(str(model_path))
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            annotated_path, result_path, result = analyze(
                selected_frame,
                model_path,
                None,
                OUTPUT_DIR,
                confidence,
                model=detector,
                preprocessing=preprocessing,
                config_override=config_override,
            )
            st.session_state["last_result"] = {
                "image": str(annotated_path),
                "json": str(result_path),
                "payload": result,
                "source": str(selected_frame),
                "camera_id": selected_camera,
                "preprocessing": preprocessing,
            }
        except Exception as exc:
            st.exception(exc)

if st.button("Review same-location presence in nearby frames", disabled=config_override is None):
    if not model_path.is_file():
        st.error(f"Model file not found: {model_path}")
    else:
        try:
            detector = load_model(str(model_path))
            start_index = frame_paths.index(selected_frame)
            sequence = select_consecutive_frames(frame_paths, start_index, max_frames=5, max_gap_seconds=1200)
            temporal_frames = []
            for frame_path in sequence:
                _, _, payload = analyze(
                    frame_path,
                    model_path,
                    None,
                    OUTPUT_DIR,
                    confidence,
                    model=detector,
                    preprocessing=preprocessing,
                    config_override=config_override,
                )
                timestamp = frame_timestamp(frame_path)
                temporal_frames.append({
                    "image": str(frame_path),
                    "timestamp": timestamp.isoformat() if timestamp else None,
                    "width": payload["width"],
                    "height": payload["height"],
                    "detections": payload["detections"],
                    "quality_flags": payload["quality_flags"],
                })
            tracks = link_vehicle_detections(temporal_frames)
            report_path = OUTPUT_DIR / f"camera_{selected_camera}_temporal_review.json"
            report_path.write_text(json.dumps({
                "camera_id": selected_camera,
                "sequence": temporal_frames,
                "max_gap_seconds": 1200,
                "association": "greedy adjacent-frame bounding-box IoU",
                "tracks": tracks,
                "legal_violation_verdict": None,
                "note": "Same-location persistence is a human-review candidate only; IoU is not proof of vehicle identity or illegal parking.",
            }, ensure_ascii=False, indent=2))
            st.session_state["temporal_result"] = {
                "camera_id": selected_camera,
                "source": str(selected_frame),
                "frames": temporal_frames,
                "tracks": tracks,
                "json": str(report_path),
            }
        except Exception as exc:
            st.exception(exc)

last = st.session_state.get("last_result")
if last and last.get("source") == str(selected_frame) and last.get("camera_id") == selected_camera and last.get("preprocessing") == preprocessing:
    result = last["payload"]
    st.divider()
    st.subheader("Review result")
    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Vehicle boxes", len(result["detections"]))
    metric2.metric("Image quality flags", len(result["quality_flags"]))
    metric3.metric("Geometry", result["geometry_status"])
    annotated = cv2.imread(last["image"])
    if annotated is not None:
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption=f"Original-frame view · model inference: {preprocessing}", width="stretch")
    st.write("Quality flags:", ", ".join(result["quality_flags"]) if result["quality_flags"] else "none")
    if result["detections"]:
        st.dataframe(result["detections"], width="stretch", hide_index=True)
    else:
        st.info("No vehicle box returned. This is not evidence that the scene is empty.")
    st.info(result["note"])
    with open(last["json"], "rb") as f:
        st.download_button("Download frame result JSON", f.read(), file_name=Path(last["json"]).name, mime="application/json")

temporal = st.session_state.get("temporal_result")
if temporal and temporal.get("source") == str(selected_frame) and temporal.get("camera_id") == selected_camera:
    st.divider()
    st.subheader("Nearby-frame persistence review")
    st.caption("Greedy IoU association across adjacent frames; the usual source interval is about 10 minutes. This does not prove vehicle identity or parking violation.")
    candidates = [track for track in temporal["tracks"] if track["same_location_persistence_candidate"]]
    st.write(f"Frames reviewed: {len(temporal['frames'])} · repeated same-location candidates: {len(candidates)}")
    if candidates:
        st.dataframe([{k: track[k] for k in ("track_id", "class", "observation_count", "first_seen", "last_seen", "elapsed_seconds", "max_step_drift_fraction")}
                       for track in candidates], width="stretch", hide_index=True)
    else:
        st.info("No same-location persistence candidate met the conservative threshold. This is not proof that no vehicle remained there.")
    st.download_button("Download temporal review JSON", Path(temporal["json"]).read_text(encoding="utf-8"),
                       file_name=Path(temporal["json"]).name, mime="application/json")

with st.expander("Model and interpretation"):
    st.markdown(
        "- **Baseline:** local YOLO11n COCO pretrained checkpoint, vehicle classes only.\n"
        "- **Why no trained violation classifier:** the project has no labeled violations or human-verified road/curb geometry.\n"
        "- **Candidate vs confirmed:** zone overlap can be shown as a candidate for review; this PoC never emits a legal verdict.\n"
        "- **Next model step:** label a representative set by camera, lighting and occlusion; evaluate detection precision/recall by split-camera and only then fine-tune."
    )
