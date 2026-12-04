# EDA และผลประมวลผลภาพ CCTV

**สถานะ:** สำรวจภาพทั้งชุดแล้ว และรัน detector กับตัวอย่างสมดุลจากทุกกล้อง; ผลเป็น prototype เพื่อ triage/ตรวจทาน ไม่ใช่การยืนยันความผิดจราจร

## ขอบเขตและวิธี

- แหล่งข้อมูล: `100_cameras/cctv_images/` — 100 กล้อง, 61,319 ภาพ.
- ตรวจอ่านภาพครบทั้งชุด; บันทึกขนาด ความสว่างเฉลี่ย/เปอร์เซ็นไทล์ที่ 10, sharpness (Laplacian variance) และ heuristic quality flags.
- ประมวลผล detector YOLO11n ที่ pretrained บน COCO กับ 500 ภาพ (5 ภาพต่อกล้อง, กระจายตามชื่อไฟล์) ที่ confidence 0.20.
- สำหรับภาพที่ถูก flag มืด 91 ภาพ เปรียบเทียบภาพดิบกับ gamma correction (γ=0.5) และ CLAHE โดยใช้ detector/config เดิม.

## EDA ภาพ

- อ่านได้ 61,319/61,319; เสีย/อ่านไม่ได้ 0 ภาพ.
- ขนาดภาพ: `352x288` 60,174, `400x266` 504, `246x205` 33, `348x261` 608. กล้องละ 604–631 ภาพ.
- ค่า brightness mean: median 111.8, p10 94.0, p90 142.6 จากสเกล grayscale 0–255.
- จำนวนภาพติดแต่ละธง (แต่ละธงซ้อนทับกันได้):
- `blur_or_obstruction_review`: 506 ภาพ (0.8%)
- `low_contrast_or_glare_review`: 516 ภาพ (0.8%)
- `low_light_review`: 18,150 ภาพ (29.6%)
- `possible_occlusion_or_shadow_review`: 430 ภาพ (0.7%)
- ภาพมืดกระจุกในช่วง 18:00–20:59 ตามเวลาที่ฝังในชื่อไฟล์; ชื่อไฟล์ใช้จัดกลุ่มเท่านั้น ไม่ใช่หลักฐานเวลาอ้างอิง.
- ธงมืดกระจุกเป็นพิเศษในบางกล้อง เช่น 150 (96%), 136 (98%), 194 (98%), 630 (98%), 277 (97%); เงา/มุมรับภาพ/การตั้ง exposure คงที่อาจทำให้ heuristic ติดธงเกือบทุกภาพของกล้องนั้น จึงควรตั้งเกณฑ์แยกตามกล้องและตรวจภาพจริง.
- มี 505 ภาพที่ค่าเฉลี่ย grayscale สูงกว่า 200; ตรวจภาพจริงก่อนตีความว่า overexposure.

![กราฟ EDA ภาพ](eda_processing_overview.png)

## ผลประมวลผล detector

- 500/500 ภาพทำงานสำเร็จ, 0 ล้มเหลว.
- พบ 2,919 vehicle boxes รวม; median 4 กล่องต่อภาพ, ช่วง 0–30.
- กล้องที่ได้กล่องรวมสูงสุดใน sample: 11=90, 277=90, 112=85, 124=63, 1103=60. ตัวเลขนี้ขึ้นกับเวลา/มุมภาพและไม่ใช่จำนวนรถทั้งวัน.
- flags ใน sample: low_light_review=161, possible_occlusion_or_shadow_review=6.

![Contact sheet ผลตรวจจับ 5 ภาพต่อกล้อง](detector_sample_5_per_camera/contact_sheet.jpg)

## ทดสอบ preprocessing ภาพมืด

- ประเมิน 91 ภาพที่ติด low-light flag; raw detector ไม่มี vehicle box ใน 50 ภาพ.
- Gamma เพิ่มจำนวน candidate เมื่อเทียบ raw ใน 8 ภาพ; CLAHE เพิ่มใน 3 ภาพ (confidence 0.20).
- นี่เป็นเพียงการเพิ่ม/ลดจำนวน candidate ไม่ได้พิสูจน์ว่ากล่องถูกต้อง เพราะไม่มี annotation จริงสำหรับคำนวณ precision/recall. เก็บ raw ไว้และทำ enhancement เป็น alternate view สำหรับ human review.

## ข้อสรุปและขั้นถัดไป

1. ชุดภาพสอดคล้องกันด้านขนาดเป็นส่วนใหญ่และอ่านได้ครบ; 29.6% โดยประมาณ ถูก heuristic ติดธง low-light review.
2. Detector รันได้ batch ครบ 500 ภาพ แต่การตรวจจับวัตถุไม่เท่ากับการตรวจจับความผิด; มุมมองแยกและรถบังกันทำให้กรอบ/จุดสัมผัสถนนไม่น่าเชื่อถือโดยไม่มีคนตรวจ.
3. สร้าง gold annotation เล็ก ๆ ที่มี vehicle boxes + road/sidewalk/lane/no-parking zones จากภาพที่เลือกข้ามกล้อง กลางวัน/กลางคืน/ฝน แล้วประเมิน precision/recall แยกตาม camera และ condition ก่อนขยาย.
4. การจอดผิดต้องใช้การติดตามหลาย timestamp เพื่อยืนยัน duration; การคร่อมเลนต้องเทียบ footprint/จุดล้อกับเส้นที่ปรับเทียบ; เขตขาวแดงต้องตรวจตำแหน่งจริงและกฎพื้นที่.

**ข้อจำกัด:** ยังใช้แทน ground truth ไม่ได้: quality flags เป็น heuristic, กล่องรถยังไม่ได้ตรวจมือ, และการเพิ่มกล่องหลังปรับภาพอาจเป็น false positive. ถนน/ฟุตบาท/เส้นเลนและเขตห้ามจอดต้องยืนยัน geometry รายกล้องก่อนใช้ตรวจการฝ่าฝืน.

## Artifacts

- `camera_eda.csv`: สรุป 100 กล้อง.
- `image_quality_eda.csv`: ค่า EDA ทุกภาพ (61,319 แถว).
- `detector_sample_5_per_camera/batch_summary.csv` และ `batch_summary.json`: ผล detector ระดับภาพ.
- `preprocess_comparison.csv` และ `.json`: raw/gamma/CLAHE บน low-light sample.
- `eda_processing_overview.png`: กราฟสรุป.
