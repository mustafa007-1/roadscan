# RoadScan report - video.mp4

- Status: **completed**
- Model: `/content/drive/MyDrive/RoadScan/weights/roadscan_yolo11s.pt`
- Unique confirmed defects: **8**
- Unconfirmed tracks (not counted): 21
- Severity not measured: 0
- GPS coverage: 8/8
- Processing time: 39.21 s, average 25.51 FPS

| Class | Name | Count |
|---|---|---:|
| D00 | Longitudinal crack | 7 |
| D10 | Transverse crack | 0 |
| D20 | Alligator crack | 1 |
| D40 | Pothole | 0 |

| Severity | Count |
|---|---:|
| LOW | 0 |
| MEDIUM | 1 |
| HIGH | 7 |
| NOT MEASURED | 0 |

Severity grades use experimental heuristic thresholds (config/severity.yaml), not a certified pavement condition assessment.

## Warnings

- Detector returned no track IDs for some detections; IoU fallback association was used.
