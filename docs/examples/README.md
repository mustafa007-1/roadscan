# Example outputs

Real RoadScan outputs from the team's Colab runs (model `weights/roadscan_yolo11s.pt`). They are copied unchanged from the run's `outputs/` folder, except for the annotated frames and `map_preview.png`, which were made from the run's `defects.csv` and the Mapillary GPS log.

| Folder | Run | What it shows |
|---|---|---|
| `islamabad_7Awv/` | `video_20261212_093718`: Mapillary sequence 7AwvynbMijKP0SetJzxGFs (Islamabad), conf 0.25, calibration `config/calibration_mly7Awv.yaml`, sparse tracker, `--no-enhance` | 3 confirmed defects with GPS, severity, map, crops, CSVs and summary |
| `islamabad_7Awv/conf015/` | `video_20261212_093904`: the same drive at conf 0.15 | 8 defects, map and CSV. Made before the tracking fix of 17 December: defects 1, 2, 3, 7 and 8 join weak detections that are up to 160 s apart and are not reliable (RESULTS_LOG §17). The re-run is in `docs/results/eval/rerun_tracking_fix/` (§18) |
| `uk_dashcam/` | `Dashcam-Front_20261211_070140`: UK dashcam clip, UK fine-tuned model, no GPS, no calibration | 11 defects, all severities NOT MEASURED |

The annotated videos are about 105 MB each, so they are not in Git. They stay in the team Drive folder `RoadScan/outputs/videos/`. `islamabad_7Awv/preview.gif` is a short excerpt (frames 470–624) of the conf 0.25 run's annotated video.

Mapillary imagery is licensed CC BY-SA 4.0 (contributors listed in the sequence's `ATTRIBUTION.csv`). The UK dashcam clip comes from the UK potholes dataset (Mendeley, CC BY 4.0).
