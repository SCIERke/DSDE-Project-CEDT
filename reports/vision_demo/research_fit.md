# Research fit: CCTV curb and traffic violations

**Finding:** prior work exists for low-resolution, low-rate traffic cameras. The closest fit is curb-lane occupancy and event-duration estimation. It is not a generic image classifier: it combines a camera-specific detection zone, vehicle localization, temporal aggregation, and human-checked ground truth.

## What the current dataset permits

- 61,319 still images from 100 fixed cameras; most are 352×288.
- Across all 100 cameras, the median interval between consecutive available images is **600 seconds (10 minutes)**; p10 is 597 seconds and p90 is 604 seconds.
- This is much sparser than video tracking. Repeated boxes at a similar location cannot reliably prove the same vehicle stayed there; intermediate movement and brief stops are invisible.
- In the current camera-1028 output, two vehicle detections were marked `outside_road_roi_check`, while that camera’s geometry file is `draft_unverified`. This points to the hand-seeded ROI boundary as a source of mismatch, in addition to generic detector errors.

## Relevant studies

### Curb-lane occupancy and illegal parking with low-rate cameras

Gao et al. (2022) used public NYC traffic cameras and built a pipeline around camera-specific detection regions, vehicle-box corner checks, overlap/size filters, and temporal event aggregation. The paper reports NYC source feeds around one frame every 2–7 seconds and evaluates curb occupancy in 1- or 5-minute intervals. Across three sites, occupancy accuracy ranged 86.3–96.3%; illegal-parking precision ranged 70.6–85.8% and recall 55.8–82.9%. Results differed by site and camera angle, so they are evidence for the pipeline shape, not expected performance for Bangkok. Our 10-minute snapshot interval is sparser than their evaluation intervals. [Article DOI](https://doi.org/10.1016/j.tra.2022.05.024) · [full-text copy with method and tables](https://www.researchgate.net/publication/361073109_A_New_Curb_Lane_Monitoring_and_Illegal_Parking_Impact_Estimation_Approach_Based_on_Queueing_Theory_and_Computer_Vision_for_Cameras_with_Low_Resolution_and_Low_Frame_Rate)

### Fixed-camera parking occupancy

Gálvez del Postigo et al. (2015) combined background subtraction, a transience map, and tracking to detect parking/leaving events; it required preselected parking regions and four-point perspective calibration. The study reports trouble in dark scenes because headlights create false motion blobs. This supports camera calibration and temporal state, but its successive video frames are not equivalent to this dataset’s 10-minute snapshots. [IET paper](https://doi.org/10.1049/iet-its.2014.0090)

### Fixed-camera anomaly detection

Peri et al. (CVPR Workshops 2020) used a road mask and SORT tracking with detections sampled from fixed-camera video. They report that their pretrained detector produced false positives at night and in poor weather. Their finding matches the need to review this dataset’s low-light frames; it does not validate our detector. [CVPRW paper](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w35/Peri_Towards_Real-Time_Systems_for_Vehicle_Re-Identification_Multi-Camera_Tracking_and_Anomaly_CVPRW_2020_paper.pdf)

## What this means for our PoC

1. **Fix geometry before swapping the detector.** For each camera, mark the visible carriageway, curb/sidewalk edge, and no-parking zones on several representative frames. Compare bottom-center, lower-corner, and box-overlap rules against human labels; the best contact point depends on camera angle. Leave geometry `draft_unverified` until checked across day/night/rain views.
2. **Report snapshot occupancy, not vehicle identity.** At the 10-minute cadence, the useful output is “vehicle candidate inside the no-parking zone at timestamp X.” Summarize repeated zone occupancy over time with the observation gaps shown. Do not call it continuous dwell time or track one physical car.
3. **Treat lane crossing as out of scope for these stills.** Crossing a lane line is a motion event. It needs a continuous or much denser sequence plus a calibrated road-plane trajectory; a single still cannot show the crossing.
4. **Keep YOLO11n as a baseline, then label before fine-tuning.** Annotate vehicles and relevant zones in a small, camera-diverse set with day/night/occlusion examples. Split evaluation by camera and report event-level precision/recall. Overall accuracy alone can hide missed rare violations.
5. **Do not copy a legal dwell threshold from another city.** The NYC study’s thresholds and rules are tied to its local parking regulation and data interval; Bangkok’s applicable rule and evidence standard must be specified separately.

## Research screening note

A 2026 article titled “Traffic object detection for fixed-camera expressway surveillance under degraded imaging conditions” appeared relevant, but its journal page displays a retraction notice. I excluded its performance claims. [Journal status page](https://journal.hep.com.cn/jmsi/EN/10.62756/jmsi.1674-8042.2026044)
