"""Camera-frame road/vehicle annotation prototype.

Usage: python src/vision/analyze.py --image IMAGE --config CONFIG.json [--out DIR]
A per-camera ROI/zone config is required to make geometric claims; otherwise only
vehicle detections and image-quality flags are emitted.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def quality_flags(image: np.ndarray) -> list[str]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flags = []
    # Conservative absolute darkness cue: the former <55 mean / <12 p10 limits
    # missed visibly dim CCTV night frames. This remains a review heuristic.
    if float(gray.mean()) < 115 and float(np.percentile(gray, 10)) < 50:
        flags.append("low_light_review")
    if float(cv2.Laplacian(gray, cv2.CV_64F).var()) < 25:
        flags.append("blur_or_obstruction_review")
    # Crude full-frame dark-area cue; local occlusion is only detectable with a calibrated scene/temporal tracking.
    if float(np.mean(gray < 20)) > .18:
        flags.append("possible_occlusion_or_shadow_review")
    if float(np.mean((gray < 20) | (gray > 245))) > .45:
        flags.append("low_contrast_or_glare_review")
    return flags


def point_in_poly(point, polygon):
    return cv2.pointPolygonTest(np.asarray(polygon, np.int32), tuple(map(float, point)), False) >= 0


def preprocess_image(image: np.ndarray, mode: str = "raw") -> np.ndarray:
    """Return an inference-only view; callers keep the source image unchanged."""
    if mode == "raw":
        return image
    if mode == "gamma":
        lut = np.array([min(255, round((i / 255.0) ** .5 * 255)) for i in range(256)], dtype=np.uint8)
        return cv2.LUT(image, lut)
    if mode == "clahe":
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    raise ValueError(f"Unknown preprocessing mode: {mode}")


def analyze(image_path: Path, model_path: Path, config_path: Path | None, out_dir: Path, conf: float = .2, model=None,
            *, preprocessing: str = "raw", config_override: dict | None = None):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")
    h, w = image.shape[:2]
    config = config_override if config_override is not None else (json.loads(config_path.read_text()) if config_path and config_path.exists() else {})
    # Optional polygons are in normalized image coordinates [0,1]; they must be verified per camera.
    def px(poly): return [[round(x*w), round(y*h)] for x,y in poly]
    road = px(config["road_polygon"]) if config.get("road_polygon") else None
    restricted = [(z["name"], px(z["polygon"])) for z in config.get("restricted_zones", [])]
    lane_lines = [(line["name"], px(line["points"])) for line in config.get("lane_lines", [])]
    curb_lines = [(line["name"], px(line["points"])) for line in config.get("curb_lines", [])]
    detector = model if model is not None else YOLO(str(model_path))
    inference_image = preprocess_image(image, preprocessing)
    results = detector.predict(inference_image, conf=conf, imgsz=960, verbose=False)[0]
    annotated = image.copy()
    flags = quality_flags(image)
    if road is not None:
        cv2.polylines(annotated, [np.asarray(road,np.int32)], True, (0,220,255), 2)
        cv2.putText(annotated, "ROAD ROI (manual)", tuple(np.asarray(road,np.int32)[0]), cv2.FONT_HERSHEY_SIMPLEX,.6,(0,220,255),2)
    for name, poly in restricted:
        overlay = annotated.copy(); cv2.fillPoly(overlay,[np.asarray(poly,np.int32)],(0,0,255)); annotated=cv2.addWeighted(overlay,.22,annotated,.78,0)
        cv2.polylines(annotated,[np.asarray(poly,np.int32)],True,(0,0,255),2)
        cv2.putText(annotated,name,tuple(np.asarray(poly,np.int32)[0]),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,255),2)
    for name, line in lane_lines:
        cv2.polylines(annotated,[np.asarray(line,np.int32)],False,(255,200,0),2)
        cv2.putText(annotated,name,tuple(np.asarray(line,np.int32)[0]),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,200,0),1)
    for name, line in curb_lines:
        cv2.polylines(annotated,[np.asarray(line,np.int32)],False,(255,0,255),2)
        cv2.putText(annotated,name,tuple(np.asarray(line,np.int32)[0]),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,0,255),1)
    detections=[]
    boxes=results.boxes
    if boxes is not None:
        for box in boxes:
            cls=int(box.cls.item())
            if cls not in VEHICLE_CLASSES: continue
            x1,y1,x2,y2=map(int,box.xyxy[0].tolist()); score=float(box.conf.item())
            # Bottom-center approximates tire/road contact, but is unreliable for occluded/overlapping vehicles.
            anchor=((x1+x2)//2,y2)
            labels=[]
            if road is not None and not point_in_poly(anchor,road): labels.append("outside_road_roi_check")
            for name,poly in restricted:
                if point_in_poly(anchor,poly): labels.append(f"restricted_zone_candidate:{name}")
            if score < .35: labels.append("low_detection_confidence_review")
            if flags: labels.extend(flags)
            color=(0,0,255) if any(x.startswith("restricted_zone_candidate") for x in labels) else (0,220,0)
            cv2.rectangle(annotated,(x1,y1),(x2,y2),color,2)
            cv2.circle(annotated,anchor,4,(255,0,255),-1)
            cv2.putText(annotated,f"{VEHICLE_CLASSES[cls]} {score:.2f}",(x1,max(18,y1-6)),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2)
            detections.append({"class":VEHICLE_CLASSES[cls],"bbox_xyxy":[x1,y1,x2,y2],"confidence":round(score,4),"road_contact_approx_xy":list(anchor),"review_flags":labels})
    out_dir.mkdir(parents=True,exist_ok=True)
    output_image=out_dir/(image_path.stem+"_annotated.jpg")
    output_json=out_dir/(image_path.stem+"_detections.json")
    cv2.imwrite(str(output_image),annotated)
    payload={"image":str(image_path),"width":w,"height":h,"camera_config":str(config_path) if config_path else None,"model":str(model_path),"preprocessing":preprocessing,"quality_flags":flags,"manual_calibration_present":bool(config),"geometry_status":config.get("status", "unverified") if config else "missing","geometry_verified":config.get("status") == "verified","detections":detections,"legal_violation_verdict":None,"note":"A single frame cannot establish parking/standing duration or prove violation. Restricted-zone overlap is a candidate for human review; zones and lane geometry require per-camera calibration and verified local rules."}
    output_json.write_text(json.dumps(payload,ensure_ascii=False,indent=2))
    return output_image,output_json,payload


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--image',required=True,type=Path)
    p.add_argument('--config',type=Path)
    p.add_argument('--model',type=Path,default=Path('models/yolo11n.pt'))
    p.add_argument('--out',type=Path,default=Path('output/violations'))
    p.add_argument('--confidence',type=float,default=.2)
    a=p.parse_args()
    image,json_path,result=analyze(a.image,a.model,a.config,a.out,a.confidence)
    print(json.dumps({"annotated":str(image),"detections":str(json_path),"vehicles":len(result['detections']),"quality_flags":result['quality_flags']},ensure_ascii=False))
if __name__=='__main__': main()
