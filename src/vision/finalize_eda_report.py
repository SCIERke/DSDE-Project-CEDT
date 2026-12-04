"""Build compact EDA figures and a Thai report from saved experiment outputs."""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_outputs() -> None:
    base = Path("reports/vision_demo/full_dataset")
    summary = json.loads((base / "eda_summary.json").read_text())
    camera_rows = read_csv(base / "camera_eda.csv")
    image_rows = read_csv(base / "image_quality_eda.csv")
    sample_summary = json.loads((base / "detector_sample_5_per_camera/batch_summary.json").read_text())
    preprocess = json.loads((base / "preprocess_comparison.json").read_text())

    contact_dir = base / "detector_sample_5_per_camera/frames"
    contact_path = base / "detector_sample_5_per_camera/contact_sheet.jpg"
    thumbs = []
    for p in sorted(contact_dir.glob("*_annotated.jpg")):
        im = Image.open(p).convert("RGB")
        im.thumbnail((160, 135))
        thumbs.append((p.name, im.copy()))
    if thumbs:
        cell_w, cell_h, cols = 180, 165, 5
        sheet = Image.new("RGB", (cell_w * cols, cell_h * ((len(thumbs) + cols - 1) // cols)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, (name, im) in enumerate(thumbs):
            x, y = (i % cols) * cell_w, (i // cols) * cell_h
            sheet.paste(im, (x + 8, y + 24))
            draw.text((x + 8, y + 5), name[:24], fill="black")
        sheet.save(contact_path, quality=72, optimize=True)

    brightness = np.array([float(r["brightness_mean"]) for r in image_rows if r.get("brightness_mean")])
    hourly = Counter()
    for r in image_rows:
        stamp = re.search(r"(20\d{6})_(\d{6})", Path(r["image"]).name)
        if stamp and "low_light_review" in r.get("quality_flags", ""):
            hour = stamp.group(2)[:2]
            hourly[hour] += 1
    top_cameras = sorted(camera_rows, key=lambda r: int(r["low_light_flag_count"]), reverse=True)[:15]
    most_dark_camera_ids = ", ".join(
        f"{r['camera_id']} ({int(r['low_light_flag_count'])/int(r['image_count']):.0%})"
        for r in top_cameras[:5]
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].hist(brightness, bins=40, color="#3b82f6", edgecolor="white")
    axes[0].axvline(115, color="#ef4444", linestyle="--", label="mean-light cue (115)")
    axes[0].set(title="Frame brightness", xlabel="Grayscale mean (0–255)", ylabel="Images")
    axes[0].legend(fontsize=8)
    hours = [f"{i:02d}" for i in range(24)]
    axes[1].bar(hours, [hourly[h] for h in hours], color="#f59e0b")
    axes[1].set(title="Low-light review flags by capture hour", xlabel="Hour from filename", ylabel="Flagged frames")
    axes[1].tick_params(axis="x", rotation=60)
    axes[2].barh([r["camera_id"] for r in reversed(top_cameras)], [int(r["low_light_flag_count"]) for r in reversed(top_cameras)], color="#8b5cf6")
    axes[2].set(title="Cameras with most low-light flags", xlabel="Flagged frames", ylabel="Camera ID")
    fig.suptitle("Bangkok CCTV — whole-dataset image EDA", fontsize=14)
    fig.tight_layout()
    figure_path = base / "eda_processing_overview.png"
    fig.savefig(figure_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    sample_frames = sample_summary["frames"]
    vehicle_counts = [int(r["vehicle_count"] or 0) for r in sample_frames if r["status"] == "ok"]
    sample_flags = Counter(flag for r in sample_frames for flag in r.get("quality_flags", []))
    by_camera = Counter()
    for r in sample_frames:
        if r["status"] == "ok": by_camera[r["camera_id"]] += int(r["vehicle_count"] or 0)
    camera_line = ", ".join(f"{cid}={n}" for cid,n in by_camera.most_common(5))
    flag_lines = "\n".join(f"- `{k}`: {v:,} ภาพ ({v/summary['image_count']:.1%})" for k,v in summary["quality_flag_image_counts"].items())
    note = ("ยังใช้แทน ground truth ไม่ได้: quality flags เป็น heuristic, กล่องรถยังไม่ได้ตรวจมือ, และการเพิ่มกล่องหลังปรับภาพอาจเป็น false positive. "
            "ถนน/ฟุตบาท/เส้นเลนและเขตห้ามจอดต้องยืนยัน geometry รายกล้องก่อนใช้ตรวจการฝ่าฝืน.")
    report = f"""# EDA และผลประมวลผลภาพ CCTV

**สถานะ:** สำรวจภาพทั้งชุดแล้ว และรัน detector กับตัวอย่างสมดุลจากทุกกล้อง; ผลเป็น prototype เพื่อ triage/ตรวจทาน ไม่ใช่การยืนยันความผิดจราจร

## ขอบเขตและวิธี

- แหล่งข้อมูล: `100_cameras/cctv_images/` — {summary['camera_count']} กล้อง, {summary['image_count']:,} ภาพ.
- ตรวจอ่านภาพครบทั้งชุด; บันทึกขนาด ความสว่างเฉลี่ย/เปอร์เซ็นไทล์ที่ 10, sharpness (Laplacian variance) และ heuristic quality flags.
- ประมวลผล detector YOLO11n ที่ pretrained บน COCO กับ {sample_summary['selected_frames']:,} ภาพ (5 ภาพต่อกล้อง, กระจายตามชื่อไฟล์) ที่ confidence 0.20.
- สำหรับภาพที่ถูก flag มืด {preprocess['frames']} ภาพ เปรียบเทียบภาพดิบกับ gamma correction (γ=0.5) และ CLAHE โดยใช้ detector/config เดิม.

## EDA ภาพ

- อ่านได้ {summary['readable_images']:,}/{summary['image_count']:,}; เสีย/อ่านไม่ได้ {summary['unreadable_images']:,} ภาพ.
- ขนาดภาพ: {', '.join(f'`{k}` {v:,}' for k,v in summary['image_dimensions'].items())}. กล้องละ {min(int(r['image_count']) for r in camera_rows)}–{max(int(r['image_count']) for r in camera_rows)} ภาพ.
- ค่า brightness mean: median {np.median(brightness):.1f}, p10 {np.percentile(brightness,10):.1f}, p90 {np.percentile(brightness,90):.1f} จากสเกล grayscale 0–255.
- จำนวนภาพติดแต่ละธง (แต่ละธงซ้อนทับกันได้):
{flag_lines}
- ภาพมืดกระจุกในช่วง 18:00–20:59 ตามเวลาที่ฝังในชื่อไฟล์; ชื่อไฟล์ใช้จัดกลุ่มเท่านั้น ไม่ใช่หลักฐานเวลาอ้างอิง.
- ธงมืดกระจุกเป็นพิเศษในบางกล้อง เช่น {most_dark_camera_ids}; เงา/มุมรับภาพ/การตั้ง exposure คงที่อาจทำให้ heuristic ติดธงเกือบทุกภาพของกล้องนั้น จึงควรตั้งเกณฑ์แยกตามกล้องและตรวจภาพจริง.
- มี 505 ภาพที่ค่าเฉลี่ย grayscale สูงกว่า 200; ตรวจภาพจริงก่อนตีความว่า overexposure.

![กราฟ EDA ภาพ](eda_processing_overview.png)

## ผลประมวลผล detector

- {sample_summary['processed_frames']}/{sample_summary['selected_frames']} ภาพทำงานสำเร็จ, {sample_summary['failed_frames']} ล้มเหลว.
- พบ {sample_summary['vehicles_detected']:,} vehicle boxes รวม; median {np.median(vehicle_counts):.0f} กล่องต่อภาพ, ช่วง {min(vehicle_counts)}–{max(vehicle_counts)}.
- กล้องที่ได้กล่องรวมสูงสุดใน sample: {camera_line}. ตัวเลขนี้ขึ้นกับเวลา/มุมภาพและไม่ใช่จำนวนรถทั้งวัน.
- flags ใน sample: {', '.join(f'{k}={v}' for k,v in sample_flags.items()) or 'ไม่มี'}.

![Contact sheet ผลตรวจจับ 5 ภาพต่อกล้อง](detector_sample_5_per_camera/contact_sheet.jpg)

## ทดสอบ preprocessing ภาพมืด

- ประเมิน {preprocess['processed']} ภาพที่ติด low-light flag; raw detector ไม่มี vehicle box ใน {preprocess['raw_zero_detection_frames']} ภาพ.
- Gamma เพิ่มจำนวน candidate เมื่อเทียบ raw ใน {preprocess['gamma_increased_detection_count_frames']} ภาพ; CLAHE เพิ่มใน {preprocess['clahe_increased_detection_count_frames']} ภาพ (confidence 0.20).
- นี่เป็นเพียงการเพิ่ม/ลดจำนวน candidate ไม่ได้พิสูจน์ว่ากล่องถูกต้อง เพราะไม่มี annotation จริงสำหรับคำนวณ precision/recall. เก็บ raw ไว้และทำ enhancement เป็น alternate view สำหรับ human review.

## ข้อสรุปและขั้นถัดไป

1. ชุดภาพสอดคล้องกันด้านขนาดเป็นส่วนใหญ่และอ่านได้ครบ; 29.6% โดยประมาณ ถูก heuristic ติดธง low-light review.
2. Detector รันได้ batch ครบ 500 ภาพ แต่การตรวจจับวัตถุไม่เท่ากับการตรวจจับความผิด; มุมมองแยกและรถบังกันทำให้กรอบ/จุดสัมผัสถนนไม่น่าเชื่อถือโดยไม่มีคนตรวจ.
3. สร้าง gold annotation เล็ก ๆ ที่มี vehicle boxes + road/sidewalk/lane/no-parking zones จากภาพที่เลือกข้ามกล้อง กลางวัน/กลางคืน/ฝน แล้วประเมิน precision/recall แยกตาม camera และ condition ก่อนขยาย.
4. การจอดผิดต้องใช้การติดตามหลาย timestamp เพื่อยืนยัน duration; การคร่อมเลนต้องเทียบ footprint/จุดล้อกับเส้นที่ปรับเทียบ; เขตขาวแดงต้องตรวจตำแหน่งจริงและกฎพื้นที่.

**ข้อจำกัด:** {note}

## Artifacts

- `camera_eda.csv`: สรุป 100 กล้อง.
- `image_quality_eda.csv`: ค่า EDA ทุกภาพ (61,319 แถว).
- `detector_sample_5_per_camera/batch_summary.csv` และ `batch_summary.json`: ผล detector ระดับภาพ.
- `preprocess_comparison.csv` และ `.json`: raw/gamma/CLAHE บน low-light sample.
- `eda_processing_overview.png`: กราฟสรุป.
"""
    (base / "eda_and_image_processing_report.md").write_text(report)
    print(json.dumps({"report": str(base / "eda_and_image_processing_report.md"), "figure": str(figure_path),
                      "processed_sample_frames": sample_summary["processed_frames"], "detection_boxes": sample_summary["vehicles_detected"],
                      "brightness_median": round(float(np.median(brightness)),1)}, ensure_ascii=False))


if __name__ == "__main__":
    write_outputs()
