# RoadScan report - Dashcam-Front.mp4

- Status: **completed**
- Model: `/content/drive/MyDrive/RoadScan/weights/roadscan_yolo11s_uk.pt`
- Unique confirmed defects: **11**
- Unconfirmed tracks (not counted): 7
- Severity not measured: 11
- GPS coverage: 0/11
- Processing time: 114.47 s, average 8.92 FPS

| Class | Name | Count |
|---|---|---:|
| D00 | Longitudinal crack | 8 |
| D10 | Transverse crack | 0 |
| D20 | Alligator crack | 1 |
| D40 | Pothole | 2 |

| Severity | Count |
|---|---:|
| LOW | 0 |
| MEDIUM | 0 |
| HIGH | 0 |
| NOT MEASURED | 11 |

Severity grades use experimental heuristic thresholds (config/severity.yaml), not a certified pavement condition assessment.

## Warnings

- No usable camera calibration - all severities are NOT MEASURED.
- No GPS log supplied - defects have no coordinates (gps_status = no_gps_log).
