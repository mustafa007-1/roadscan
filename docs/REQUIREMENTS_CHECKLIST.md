# RoadScan requirements checklist

Final status v1.0 (12 December 2026). Status legend: ❌ not achieved in the project time · ✅ implemented and tested · 🔧 implemented, needs the team's data/GPU to run for real · ⏳ team action

*Last updated 12 December 2026. Measured results: [RESULTS_LOG.md](RESULTS_LOG.md).*

Verification environment: Python 3.11.18 and 3.13 (CPU), Ultralytics 8.4, PyTorch 2.15, Streamlit 1.68 — `pytest`: 108 passed. Training and evaluation: Google Colab, Tesla T4.

## Dataset (spec §5)
| Requirement | Status | Where |
|---|---|---|
| Download instructions; verified, resumable FigShare download with selective extraction (the S3 links are offline) | ✅ | `training/download_rdd2022.py`, README, Colab notebook §2 |
| Inspect real structure before processing | ✅ | `prepare_dataset.py inspect` |
| Pascal VOC → YOLO, four classes kept, others counted and skipped | ✅ | `roadscan/datasets/voc.py`, `rdd2022.py` |
| Validate boxes; report missing / invalid / corrupted annotations and images | ✅ | `dataset_report.md/.json` |
| Statistics report + charts + labelled sample grid | ✅ | `dataset_report.*`, `class_distribution.png`, `samples_train.jpg` |
| ~15% validation hold-out (official test has no labels) | ✅ | stratified per country, seeded |
| Local workflow: frame extraction, CVAT/Roboflow YOLO export, validation, route-wise 70/30 split, no leakage | ✅ | `roadscan/datasets/local.py`, `prepare_local.py` |
| UK potholes dataset (Mendeley, CC BY 4.0): download, convert to D40, exclude/report invalid labels, clip overhanging boxes, mix with RDD2022 replay | ✅ used | `training/prepare_uk_potholes.py`, `roadscan/datasets/uk_potholes.py` |
| Islamabad street-level sequences (Mapillary, CC BY-SA 4.0): find, download, real GPS, attribution, stitched video | ✅ used (4 drives) | `training/download_mapillary.py`, `roadscan/datasets/mapillary.py` |
| Brazilian highway photos (MIT License): pothole masks converted to a D40 test set | ✅ used (735 photos, RESULTS_LOG §17) | `training/prepare_br_highways.py`, `roadscan/datasets/br_highways.py` |
| Pakistan road-anomaly dataset (Zenodo, CC BY 4.0): pothole class extracted as a D40 test set; refuses to guess class ids | ✅ run: pothole mAP50 0.105 → 0.178 with UK fine-tuning | `training/prepare_pk_potholes.py`, `roadscan/datasets/yolo_subset.py` |
| Record and annotate the Islamabad set | ❌ not done (future work) | Mapillary frames on Drive can be annotated |

## Models (§6, §7)
| Requirement | Status | Where |
|---|---|---|
| YOLO11n and YOLO11s training from COCO weights (downloaded once), imgsz 640, configurable batch/epochs, optimizer and warm-up, augmentation, early stopping, checkpoints, resume, OOM advice, CPU guard | ✅ trained on RDD2022 (100 epochs each) | `training/train_yolo.py` |
| Saved: best/last, args, metrics CSV, confusion matrix, PR curves, plots, summary JSON | ✅ | Ultralytics run folder + `training_summary.json` |
| Compare n vs s: P, R, F1, mAP50, mAP50-95, speed, size | ✅ measured: YOLO11s chosen | `evaluate.py`, `compare_models.py` |
| Domain gap: RDD2022 model vs fine-tuned model on the same held-out data | ✅ measured on UK photos (0.285 → 0.510 mAP50); Islamabad 🔧 | `domain_gap.py` (refuses mismatched data) |
| Faster R-CNN baseline (pretrained backbone, new 4+1 head, subset, same evaluation) | ✅ trained (3,000 images, 12 epochs) and evaluated | `roadscan/models/faster_rcnn.py`, `train_faster_rcnn.py` |
| Weights kept out of Git | ✅ | `.gitignore`, `weights/README.md` |
| Train on RDD2022 with a GPU | ✅ done | Colab notebook |

## Inference (§8–§10)
| Requirement | Status |
|---|---|
| Video metadata (fps, resolution, duration, codec, creation time), frame sampling, resizing, timestamps, corrupted-frame skipping, unsupported-format errors | ✅ `pipeline/video_reader.py` |
| Configurable CLAHE + bilateral (small kernel), road ROI below horizon, original-vs-processed comparison; off by default since 17 Dec (`--enhance` turns it on) | ✅ `pipeline/preprocessing.py`, app preview |
| Detection objects with frame, timestamp, class id/name, confidence, box; conf/IoU thresholds; ROI filtering; GPU/CPU | ✅ `models/detector.py`, `pipeline/detection_pipeline.py` |
| Clear "model not trained/not found"; never substitutes COCO/random detections | ✅ tested |
| ByteTrack via Ultralytics; persistent IDs; class consistency; history; first/last seen; largest box; occlusion | ✅ `models/tracker.py` |
| Five-frame confirmation; grey dashed unconfirmed; each confirmed track counted exactly once | ✅ tested |
| Stats: total detections, active tracks, confirmed, unconfirmed, unique by class | ✅ |

## Severity (§11)
| Requirement | Status |
|---|---|
| Homography BEV from 4 points, saved/reused calibration, visualised | ✅ `pipeline/calibration.py`, `training/calibrate.py` |
| Lane-width reference; no pixel-to-cm assumption | ✅ all measures in lane widths; metres only if lane width given |
| Adaptive threshold, morphology, skeletonisation, length and mean width | ✅ `models/severity.py` |
| Pothole size in BEV, minimum MEDIUM | ✅ |
| Configurable, documented experimental thresholds | ✅ `config/severity.yaml` |
| NOT MEASURED with reason; never an invented grade | ✅ tested |
| Colour scheme green / orange / red / grey dashed | ✅ |
| Approximate calibration of one Islamabad Mapillary drive (assumptions recorded in the file) | 🔧 `config/calibration_mly7Awv.yaml`, Cell 12 |
| Calibrate the team's dashcam | ❌ not done; approximate Mapillary calibration used instead |

## GPS (§12)
| Requirement | Status |
|---|---|
| CSV/GPX parsing, video timestamps, configurable offset, interpolation, missing data, drift + accuracy filtering, sync method and status recorded, representative (closest) observation, never invented | ✅ `models/gps.py`, `pipeline/geotagging.py` |

## Outputs, map, app (§13–§15)
| Requirement | Status |
|---|---|
| Annotated video (class, confidence, track ID, severity, unconfirmed, running stats) + HUD | ✅ |
| CSV one row per defect with the suggested columns | ✅ |
| Summary (totals, classes, severity, GPS coverage, unmeasured, time, FPS) | ✅ |
| Folium map: severity markers, popups, legend, layers, filters, missing GPS handled | ✅ (needs internet for Leaflet/OSM tiles) |
| Seven Streamlit pages, session state, caching, uploads/downloads, progress, error display, no dead buttons | ✅ tested headless + in Chromium |

## Evaluation (§17)
| Requirement | Status |
|---|---|
| Detection P/R/F1/mAP50/mAP50-95/per class | ✅ `evaluation/detection_metrics.py` |
| Counting: manual reference, count accuracy, duplicates, missed | ✅ `evaluation/video_evaluation.py` |
| Severity: agreement, confusion matrix, per class, kappa | ✅ |
| Performance: FPS, time, model size, GPU memory | ✅ |
| Detection metrics on RDD2022 val (3 models) | ✅ YOLO11s F1 0.604, mAP50 0.596 |
| Pipeline speed | ✅ detector 80.7 FPS; full pipeline 24–26 FPS (T4, `--no-enhance`) |
| Counting accuracy | ❌ not met: human check on 43 frames (2/3 matched, §13); AI-generated full-drive reference: 2 of 11 damaged sections found (§14) |
| Severity agreement | ❌ target not demonstrated; 1 of 2 matched pairs agree (RESULTS_LOG §13) |

## Stretch goals
| SAM masks | not started |
| ONNX export | ✅ `training/export_onnx.py` (untested here: needs trained weights) |
