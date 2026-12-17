# RoadScan — Road Damage Detection and Severity Assessment from Dashcam Video

RoadScan is a Computer Vision project (BS Artificial Intelligence, Bahria University Islamabad). It reads forward-facing dashcam video and:

1. detects four kinds of road damage with a fine-tuned **YOLO11** model,
2. follows each defect across frames with **ByteTrack** and **counts it once** (five-frame confirmation rule),
3. grades its **severity** (LOW / MEDIUM / HIGH) from its size relative to the calibrated **lane width**, measured in a bird's-eye view,
4. attaches a **GPS position** from the phone's GPS log,
5. writes an **annotated video with a HUD**, a **CSV report** (one row per defect), a **summary** and a **severity-coloured map**,
6. offers all of this in a seven-page **Streamlit** app, which also checks single photos.

![RoadScan annotated video on an Islamabad drive](docs/examples/islamabad_7Awv/preview.gif)
*Annotated output on an Islamabad drive (frames 470–624 of the run, 1 photo per frame, sped up). Tracks, severity colours and the HUD are drawn by RoadScan; more in [Example outputs](#example-outputs).*

> RoadScan is a screening aid for road maintenance teams. It does **not** replace certified pavement surveys or engineering judgement. Severity thresholds are experimental heuristics, not validated engineering values.

**Team:** Qasim Mustafa (01-136232-079) · Mustafa Waheed (01-136232-101) · Abdullah Khan (01-136232-085)
**Course:** Computer Vision, BS(AI)-7A · **Proposal:** [`docs/RoadScan_CV_Project_Proposal.docx`](docs/RoadScan_CV_Project_Proposal.docx)

---

## Contents

1. [Project status](#project-status) · 2. [Objectives](#objectives) · 3. [System architecture](#system-architecture) · 4. [Technologies](#technologies) · 5. [Repository structure](#repository-structure) · 6. [Setup](#setup) · 7. [Dataset acquisition](#dataset-acquisition) · 8. [Dataset preparation](#dataset-preparation) · 9. [Annotation instructions](#annotation-instructions-local-islamabad-set) · 10. [Model training](#model-training) · 11. [Domain adaptation](#domain-adaptation) · 12. [Faster R-CNN baseline](#faster-r-cnn-baseline) · 13. [Video inference](#video-inference) · 14. [Example outputs](#example-outputs) · 15. [GPS preparation](#gps-preparation) · 16. [Camera calibration](#camera-calibration) · 17. [Severity assessment](#severity-assessment) · 18. [Streamlit app](#streamlit-app) · 19. [Evaluation methodology](#evaluation-methodology) · 20. [Configuration](#configuration) · 21. [Testing](#testing) · 22. [Limitations](#limitations) · 23. [Future improvements](#future-improvements) · 24. [References](#references)

---

## Project status

**Update (17 December 2026), after v1.0.** A bug in how RoadScan used ByteTrack was found and fixed, and CLAHE + bilateral preprocessing is now off by default. On simulated drives made from 197 real labelled photos, the same model at the same threshold now counts 85 of 327 potholes instead of 33, at the same precision ([RESULTS_LOG §17](docs/RESULTS_LOG.md)). The Islamabad and Bengaluru drives were re-run with the fix ([§18](docs/RESULTS_LOG.md)): on Islamabad RoadScan now finds 3 of 11 damaged sections at conf 0.25 (2 before) and 5 of 11 at conf 0.15, with every detection on a damaged section. Bengaluru stays at 0 of 12.

**Final status (v1.0, 12 December 2026).** The project is complete as submitted; the items marked ❌ below were not achieved within the project time and are listed honestly with the evidence we have.

*Full numbers: [docs/RESULTS_LOG.md](docs/RESULTS_LOG.md). Raw evaluation files and figures: [docs/results/](docs/results/).*

| Part | State |
|---|---|
| Code for every stage (data → training → inference → severity → GPS → reports → map → app) | ✅ implemented |
| Automated tests (108 unit + integration tests, incl. all 7 app pages and the real Ultralytics/ByteTrack path) | ✅ passing (`pytest`) |
| End-to-end pipeline through YOLO11 + ByteTrack | ✅ verified on a synthetic test video (3 of 3 potholes counted once each) |
| RDD2022 training: YOLO11n, YOLO11s, Faster R-CNN baseline | ✅ done (Colab T4) |
| Model evaluation and comparison | ✅ done: **YOLO11s chosen** |
| UK potholes fine-tuning (CC BY 4.0) | ✅ done: UK pothole mAP50 0.285 → 0.510; RDD2022 mAP50 0.596 → 0.566 |
| Mapillary Islamabad sequences (CC BY-SA 4.0, real GPS) | ✅ 4 drives analysed end to end with GPS and map, at 24–26 FPS |
| Islamabad annotations | ❌ not done: no locally labelled training set, so no Islamabad fine-tuning (future work) |
| Independent video check (Islamabad drive 7Awv) | ✅ human review of 43 frames (§13) + AI-generated reference for all 1,000 frames (§14, supporting evidence only) |
| Settings test + defect merging | ✅ 5 fixed settings on Islamabad, re-run after the tracking fix: 2–3 of 11 damaged sections; 640 input at conf 0.15 finds 5 of 11 (§18) |
| In-domain check (Bengaluru, India) | ✅ 1,000 photos, AI-generated reference: 0 of 12 damaged sections found, so the gap is mainly the camera footage (§16, §18) |
| Camera calibration | ✅ approximate calibration for one Islamabad drive (`config/calibration_mly7Awv.yaml`, about ±30% length error); ❌ no measured calibration of a team dashcam |
| Brazilian highway pothole test set (MIT License) | ✅ 735 vehicle-camera photos: pothole AP50 0.250 at 640 px, 0.313 at 1024 px (§17) |
| Pakistan pothole test set (Zenodo, CC BY 4.0) | ✅ run: pothole mAP50 0.105 (YOLO11s), 0.178 (UK run 2); large domain gap |

### Detection results (RDD2022 validation, 3,877 images; `training/evaluate.py`, F1 at conf 0.25)

| Model | Precision | Recall | F1 | mAP50 | mAP50-95 | FPS (T4) | Size |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n | 0.663 | 0.508 | 0.575 | 0.561 | 0.266 | 78.9 | 5.5 MB |
| **YOLO11s** | 0.652 | 0.563 | **0.604** | **0.596** | **0.288** | **80.7** | 19.2 MB |
| Faster R-CNN MobileNetV3-FPN* | 0.308 | 0.456 | 0.368 | 0.301 | 0.116 | 42.2 | 76.1 MB |

\*Trained on a 3,000-image subset for 12 epochs, so it is a weak baseline.

YOLO11s AP50 by class: D00 0.613 · D10 0.583 · D20 0.666 · D40 0.524.

### Proposal targets

| Target | Status |
|---|---|
| mAP50 ≥ 0.50 | ✅ met: 0.596 |
| F1 ≥ 0.60 | ✅ met: 0.604 |
| ≥ 20 FPS | ✅ met: detector 80.7 FPS; full pipeline 24–26 FPS on 720p/960p video (T4, no enhancement) |
| Counting accuracy within ±15% | ❌ not met. Human partial check (43 frames): 2 of 3 matched, 1 double count, 1 miss. AI-generated full-drive reference (Claude Fable 5.2): RoadScan finds 3 of 11 damaged sections at conf 0.25 and 5 of 11 at conf 0.15 after the tracking fix (all its detections are on damaged sections). See RESULTS_LOG §13–14 and §18. |
| Severity agreement ≥ 70% | ❌ not demonstrated: 1 of 2 matched pairs agree (50%), all within one grade; far too few pairs to judge |

### Known gaps

- **Low recall on Islamabad roads:** against a full-drive AI-generated reference (Claude Fable 5.2), RoadScan finds 3 of 11 confidently damaged sections at conf 0.25 and 5 of 11 at conf 0.15 (640 input); every detection is on a damaged section (RESULTS_LOG §18). No setting meets the target. The 4–5 of 11 reported earlier for 1280 input with the dashboard cut off came from the tracking bug; that setting really finds 2. Defect merging (`--merge-gap-s 3`) removes the double counts. An in-domain drive from Bengaluru, India (a training country) shows even lower recall (0 of 12 damaged sections, §18), so the gap comes mainly from the **footage** (wide-angle windscreen cameras, photos 1–2 s apart) and not only from the country.
- **Video counting at 1 photo per second:** on the Mapillary drive one long damaged section was split into two defects, and a crack visible in only about 3 photos was missed. Real 30 fps dashcam video should track better, but this was not tested.

- **Domain gap:** YOLO11s scores pothole AP50 0.285 on UK phone photos, against 0.524 on RDD2022. UK fine-tuning raises it to 0.510 but costs some RDD2022 accuracy, so YOLO11s stays the main model (details in the results log).
- **Preprocessing:** CLAHE + bilateral filtering is off by default. The model was trained on raw images, and on 735 labelled Brazilian photos the filtering lowers pothole AP50 from 0.250 to 0.164 (§17). It is also slow on Colab's CPU (8.9 FPS on 1080p video). Turn it on with `analyze --enhance`.
- **Pakistani roads:** on 1,136 pothole images from Pakistan, YOLO11s reaches only 0.105 pothole mAP50 (recall 0.08). Locally labelled data is needed.
- **Potholes (D40)** are the weakest class: fewest training examples, widest variety.
- **Trained weights are included** in `weights/`: `roadscan_yolo11s.pt` (main model) and `roadscan_yolo11s_uk2.pt` (UK fine-tuned). A clone can run the app straight away. Without it, the app shows "Model not trained / not found" and processes nothing. RoadScan never substitutes COCO detections or invented boxes.

---

## Objectives

- Detect and classify road damage: **D00** longitudinal crack, **D10** transverse crack, **D20** alligator crack, **D40** pothole.
- Count each physical defect **once** although it appears in many frames.
- Grade severity of every confirmed defect from **measurements normalised by lane width**.
- Geotag every confirmed defect from a separate GPS log.
- Measure the **domain gap** between RDD2022 and Islamabad roads, and close it by local fine-tuning.
- Compare YOLO11n, YOLO11s and a Faster R-CNN baseline on the same held-out data.

Class IDs are fixed everywhere (dataset conversion, training, inference, tracking, severity, video, CSV, app):

| ID | Code | Name | Severity measure |
|---:|---|---|---|
| 0 | D00 | Longitudinal crack | crack length / lane width (+ crack width) |
| 1 | D10 | Transverse crack | crack length / lane width (+ crack width) |
| 2 | D20 | Alligator crack | damaged area / lane width² |
| 3 | D40 | Pothole | pothole width / lane width — never below MEDIUM |

---

## System architecture

![RoadScan architecture](docs/figures/fig1_architecture.png)

```
dashcam video ─► VideoReader (metadata, frame sampling, resize, timestamps, corrupted-frame skip)
             ─► Preprocessor (road ROI below the horizon; optional CLAHE + small bilateral filter)
             ─► YoloDetector (YOLO11 + ByteTrack via Ultralytics; refuses non-road-damage weights)
             ─► DefectTracker (history, majority class, five-frame confirmation, once-only defect IDs,
                               largest box + crop kept for measurement)
             ─► SeverityEstimator (homography → bird's-eye view, lane-width units, crack skeletonisation)
             ─► geotagging (video clock ↔ GPS log, interpolation, drift filter, representative frame)
             ─► outputs: annotated video + HUD · defects.csv · tracks.csv · summary.json/.md · map.html
```

Training is fully separate from inference (`training/` vs `roadscan/pipeline/`).

![Decision workflow](docs/figures/fig2_flowchart.png)

---

## Technologies

| Technology | Where it is used | Why |
|---|---|---|
| Python 3.11 | everywhere | CV / DL ecosystem |
| Ultralytics **YOLO11** (n, s) on PyTorch | `roadscan/models/detector.py`, `training/train_yolo.py` | primary one-stage detector, fast enough for video |
| **ByteTrack** (inside Ultralytics) | `YoloDetector.detect(track=True)` | persistent track IDs, keeps low-confidence boxes to survive occlusion |
| Torchvision **Faster R-CNN** | `roadscan/models/faster_rcnn.py`, `training/train_faster_rcnn.py` | two-stage comparison baseline |
| OpenCV | video I/O, CLAHE, bilateral filter, homography, drawing | core image processing |
| scikit-image | `skeletonize` in `roadscan/models/severity.py` | crack length / width |
| Albumentations | `training/augment_local.py` | rain, shadow, blur, brightness for the small local set |
| Pandas / Matplotlib | reports, charts | |
| Folium + streamlit-folium | `roadscan/visualization/map_visualization.py`, map page | severity map |
| Streamlit | `app.py`, `app_pages/` | user interface |
| ffmpeg (system or `imageio-ffmpeg`) | `runner.to_browser_mp4` | H.264 video that browsers can play |

No database, cloud service, authentication or mobile app is involved.

---

## Repository structure

```
roadscan/                         (repository root)
├── app.py                        Streamlit entry point (7 pages)
├── app_pages/                    dashboard, video_analysis, image_detection, detection_results, severity_analysis, interactive_map, reports
├── config/
│   ├── settings.yaml             preprocessing, detector, tracking, GPS, output
│   ├── bytetrack_roadscan.yaml   default tracker settings (bytetrack_sparse.yaml: ~1 photo per second)
│   ├── severity.yaml             experimental severity thresholds (lane-width normalised)
│   └── calibration.yaml          camera calibration (uncalibrated template until you calibrate)
├── roadscan/                     the Python package
│   ├── models/                   detector.py, tracker.py, severity.py, gps.py, faster_rcnn.py
│   ├── pipeline/                 video_reader.py, preprocessing.py, calibration.py, detection_pipeline.py,
│   │                             tracking_pipeline.py, geotagging.py, report_generator.py, runner.py,
│   │                             image_analysis.py (single photos)
│   ├── visualization/            annotations.py (boxes + HUD), map_visualization.py, charts.py
│   ├── datasets/                 voc.py, yolo.py, rdd2022.py, local.py
│   ├── evaluation/               detection_metrics.py, video_evaluation.py
│   ├── utils/                    logging.py, validation.py, file_manager.py, helpers.py
│   ├── classes.py · config.py · errors.py · app_support.py · __main__.py (CLI)
├── training/                     download_rdd2022.py, prepare_dataset.py, convert_annotations.py, prepare_local.py, augment_local.py,
│                                 train_yolo.py, train_faster_rcnn.py, evaluate.py, compare_models.py,
│                                 domain_gap.py, evaluate_video.py, calibrate.py, export_onnx.py,
│                                 notebooks/RoadScan_Colab_Training.ipynb
├── data/                         raw/ processed/ annotations/ local_islamabad/ (see data/README.md)
├── weights/                      trained models roadscan_yolo11s.pt (+ UK fine-tuned), see weights/README.md
├── outputs/                      videos/ reports/ maps/ (written per processed video)
├── tests/                        pytest suite + synthetic test-data generators
└── docs/                         proposal and figures
```

**Design note.** The proposal sketched top-level folders named `models/`, `pipeline/`, `visualization/` and `utils/`. They live inside the `roadscan/` package instead (`roadscan/models/...`), because top-level packages with such generic names clash with other installed Python packages (`utils`, `models`) and break imports. The structure is otherwise the same.

---

## Setup

### Python environment

```bash
git clone https://github.com/mustafa007-1/roadscan.git
cd roadscan
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
pytest                               # all tests should pass
```

### GPU configuration

- Training needs an NVIDIA GPU. Use **Google Colab** (T4) or **Kaggle** (P100/T4); see [`training/notebooks/RoadScan_Colab_Training.ipynb`](training/notebooks/RoadScan_Colab_Training.ipynb). Training scripts refuse to start on a CPU unless you pass `--allow-cpu` (smoke tests only).
- On a local NVIDIA GPU, install the CUDA build of PyTorch first, e.g. `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124` (pick your CUDA version on pytorch.org), then `pip install -r requirements.txt`.
- Check: `python -c "import torch; print(torch.cuda.is_available())"`.
- Inference runs on GPU automatically if available (`detector.device: null`), otherwise on CPU. If the GPU runs out of memory during video processing, RoadScan switches to CPU for the rest of the run and records a warning (`detector.cpu_fallback_on_oom`).

### Model weights

The trained weights are in `weights/` — default `weights/roadscan_yolo11s.pt` (`config/settings.yaml → detector.weights`). See [`weights/README.md`](weights/README.md). Check any file with:

```bash
python -m roadscan check-model weights/roadscan_yolo11s.pt
```

---

## Dataset acquisition

**RDD2022** (Arya et al., 2024; CC BY-SA 4.0): 47,420 road images from Japan, India, the Czech Republic, Norway, the United States and China with over 55,000 labelled damage instances; Pascal VOC boxes. The official test split has **no public labels**, so RoadScan never uses it for training or evaluation.

**Use FigShare.** The per-country Amazon S3 links listed in the [sekilab README](https://github.com/sekilab/RoadDamageDetector) no longer serve files (checked December 2026): `wget` saves an error page, and `unzip` then fails with *"End-of-central-directory signature not found"*. The dataset authors also publish RDD2022 on [FigShare (article 21431547)](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547) as a single archive, `RDD2022_released_through_CRDDC2022.zip` (13.3 GB, MD5 `b62bd51d2ffcfaa76c60f234f0cc2bb3`).

Nothing is downloaded automatically. When you are ready (needs ~16 GB free disk during download):

```bash
# downloads (resumable), verifies size + MD5, extracts only these countries, then deletes the 13 GB archive
python training/download_rdd2022.py --countries Japan India Czech United_States --delete-archive
# all seven subsets: --countries all   (Japan, India, Czech, Norway, United_States, China_MotorBike, China_Drone)
```

If a download is interrupted, run the same command again: it resumes where it stopped. On Colab, keep the archive on the local disk (`/content/...`), not on Google Drive.

---

## External datasets (openly licensed)

**UK potholes** - 713 labelled pothole photos from Kent, UK, plus a front dashcam clip
(*An annotated water-filled, and dry potholes dataset for deep learning applications*,
Mendeley Data, doi:10.17632/tp95cdvgm8.1, **CC BY 4.0**). Labels are mapped to D40 and
mixed with 4,000 RDD2022 training images so the crack classes are not forgotten. The
dashcam clip is kept out of training and used to test the full pipeline.

```bash
python training/prepare_uk_potholes.py download --out data/raw/uk_potholes
python training/prepare_uk_potholes.py convert --src data/raw/uk_potholes/extracted --out data/processed/uk_potholes
python training/prepare_uk_potholes.py mix --rdd-yaml data/processed/rdd2022_yolo/rdd2022.yaml \
    --uk data/processed/uk_potholes --out data/processed/uk_mix/uk_mix.yaml --replay 4000
```

**Mapillary, Islamabad** - street-level photo sequences with real GPS (images **CC BY-SA 4.0**,
photographer per frame in `ATTRIBUTION.csv`). Needs a free Mapillary client token.

```bash
python training/download_mapillary.py find --token "MLY|..." --min-images 80
python training/download_mapillary.py fetch --token "MLY|..." --sequences SEQ_ID --out data/mapillary_islamabad
python -m roadscan analyze data/mapillary_islamabad/<route>/video.mp4 \
    --gps data/mapillary_islamabad/<route>/gps_video.csv --min-track-frames 2 --max-missed-frames 2 --tracker config/bytetrack_sparse.yaml
```

The stitched video plays one frame per median capture interval, so video time roughly
matches real time. Photos are metres apart, so tracks are confirmed after 2 frames
instead of 5, and tracks end after 2 unseen frames (`--max-missed-frames 2`,
`config/bytetrack_sparse.yaml`) so separate defects are not merged. Frames are named `<route>__NNNNN.jpg`, so after annotation they go through
`prepare_local.py` with each sequence treated as one route.

**Live view.** Add `--show` to `python -m roadscan analyze` to watch the annotated frames in a
window while they are processed (press Q to stop; `--show-delay-ms 300` slows down photo
sequences). In the app, tick **Show live detections while processing** on the Video Analysis page.

Because the view jumps between photos, the tracker can still split one long damaged stretch
into two defects. `--merge-gap-s 3` joins defects that follow each other within 3 s (crack
classes together, potholes only with potholes; see `roadscan/pipeline/defect_merge.py`), and
`training/merge_defects.py` applies the same rule to an existing defects CSV. Two more
options help with phone footage: `--imgsz 1280` (thin, distant cracks get more pixels) and
`--roi-bottom 0.66` (cuts off a visible dashboard). `training/evaluate_sections.py` scores a
run against damaged road sections, e.g. `docs/results/eval/mly7Awv_ai_reference_sections.json`.

**Pakistan road anomalies** - pothole images collected in Pakistan with mobile and
surveillance cameras (*Comprehensive Dataset for Detecting Road Anomalies in Diverse
Real-World Situations*, Quaid-e-Awam University of Engineering, Science and Technology,
Zenodo 13832363, **CC BY 4.0**). Only the pothole class is used, mapped to D40, as a
**test set** for transfer to Pakistani roads (notebook Cell 11).

```bash
python training/prepare_pk_potholes.py download --out data/raw/pk_anomaly
python training/prepare_pk_potholes.py convert --src data/raw/pk_anomaly/extracted --out data/processed/pk_potholes
```

**Brazilian highways** - 2,235 photos from a survey vehicle, with pothole and crack masks
(*Cracks and Potholes in Road Images Dataset*, Passos et al., **MIT License**). Pothole masks
become D40 boxes, used only as a **test set** (RESULTS_LOG §17).

```bash
git clone --depth 1 https://github.com/biankatpas/Cracks-and-Potholes-in-Road-Images-Dataset data/raw/br_highways
python training/prepare_br_highways.py --src data/raw/br_highways --out data/processed/br_highways
python training/evaluate.py --weights weights/roadscan_yolo11s.pt --data data/processed/br_highways/br_highways.yaml --split val --name y11s_on_br
python training/evaluate_simulated_drive.py --data data/processed/br_highways/br_highways.yaml
```

**Approximate calibration for an Islamabad drive** - `config/calibration_mly7Awv.yaml`
was made from frame 400 of Mapillary sequence 7Awv by marking the dashed lane lines.
The stretch length (5.7 lane widths) relies on an assumed phone focal length, and the
3.65 m lane width is assumed, so lengths may be off by about ±30%. It lets the
pipeline produce severity grades on real Islamabad footage (Cell 12). It is **not** a
substitute for calibrating your own dashcam.

## Dataset preparation

```bash
# 1. Look at the real structure first (counts per country, zips not yet extracted, test split, mismatches)
python training/prepare_dataset.py inspect --rdd-root data/raw/RDD2022

# 2. Convert Pascal VOC -> YOLO, keep D00/D10/D20/D40, validate, split 85/15 per country, statistics
python training/prepare_dataset.py convert --rdd-root data/raw/RDD2022 --out data/processed/rdd2022_yolo

# optional: quick experiment on 20% of Japan + India
python training/prepare_dataset.py convert --rdd-root data/raw/RDD2022 --out data/processed/rdd_ji_20 \
    --countries Japan India --subset 0.2
```

Outputs in `data/processed/rdd2022_yolo/`: `images/` and `labels/` (`train`, `val`), `rdd2022.yaml`, `dataset_report.md/.json` (instances per class and split, images per country, labels that were skipped such as D43/D44/D50/Repair, clipped boxes, and every problem found: missing images, corrupted images, broken XML, zero-area boxes, XML size mismatches), `class_distribution.png`, and `samples_train.jpg` (labelled samples to check by eye).

---

## Annotation instructions (local Islamabad set)

1. **Record** 20–30 minutes of forward-facing dashcam video (phone on the windscreen, landscape, ≥ 1080p, 30 fps) on several distinct routes. Record a GPS log at the same time (e.g. a "GPS Logger" app exporting GPX/CSV). Name each drive by route: `f7.mp4`, `blue_area.mp4`, …
2. **Extract frames** (about 300–500 in total), skipping blurred ones:
   ```bash
   python training/prepare_local.py extract --video data/local_islamabad/videos/f7.mp4 --route f7 --every 3
   ```
   Frames are named `<route>__<milliseconds>.jpg`; this name carries the route through annotation.
3. **Annotate** in CVAT or Roboflow with exactly these labels: `D00`, `D10`, `D20`, `D40`. Draw a tight box around each visible defect. Leave frames without damage unannotated (they become negatives). Export **YOLO** format to `data/local_islamabad/export/images` and `.../labels`.
4. **Validate** the export: `python training/prepare_local.py validate --images data/local_islamabad/export/images --labels data/local_islamabad/export/labels`
5. **Split by route** (no leakage of near-identical neighbouring frames):
   ```bash
   python training/prepare_local.py split --images data/local_islamabad/export/images \
       --labels data/local_islamabad/export/labels --out data/local_islamabad/yolo --test-routes g9 blue_area
   ```
   About 30% of frames (whole routes) go to `test`. One training route becomes `val` for checkpoint selection, so the test routes are never used for training or model selection.
6. **Augment** the training split only: `python training/augment_local.py --data-dir data/local_islamabad/yolo --copies 2`

---

## Model training

COCO pretraining provides general visual features but **no** road-damage classes. Training replaces the detection head with D00/D10/D20/D40 and learns it on RDD2022 (transfer learning). COCO weights are downloaded once to `weights/pretrained/`.

```bash
python training/train_yolo.py --model yolo11n.pt --data data/processed/rdd2022_yolo/rdd2022.yaml \
    --epochs 100 --batch -1 --patience 20 --name rdd_y11n --copy-to weights/roadscan_yolo11n.pt
python training/train_yolo.py --model yolo11s.pt --data data/processed/rdd2022_yolo/rdd2022.yaml \
    --epochs 100 --batch -1 --patience 20 --name rdd_y11s --copy-to weights/roadscan_yolo11s.pt

# resume after a Colab disconnect
python training/train_yolo.py --resume runs/train/rdd_y11s/weights/last.pt
```

- Image size 640, transfer learning, Ultralytics augmentation (mosaic, HSV, flips), early stopping (`--patience`), checkpoints (`best.pt`, `last.pt`, `--save-period N`).
- `--batch -1` chooses the largest batch that fits GPU memory. On an out-of-memory error the script tells you to lower `--batch` or `--imgsz`.
- Each run folder `runs/train/<name>/` contains `args.yaml` (training configuration), `results.csv` + `results.png` (metrics per epoch), `confusion_matrix*.png`, `BoxPR_curve.png`, `BoxF1_curve.png`, … and `training_summary.json` (best-epoch validation metrics, paths).

---

## Domain adaptation

```bash
# (a) RDD2022-only model on unseen Islamabad test routes  -> the domain gap
python training/evaluate.py --weights weights/roadscan_yolo11s.pt \
    --data data/local_islamabad/yolo/local_test.yaml --split test --name y11s_rdd_on_local
# (b) fine-tune on the local training routes
python training/train_yolo.py --model weights/roadscan_yolo11s.pt --data data/local_islamabad/yolo/local_finetune.yaml \
    --epochs 60 --lr0 0.002 --freeze 10 --name local_ft_y11s --copy-to weights/roadscan_yolo11s_local.pt
# (c) same test routes after fine-tuning
python training/evaluate.py --weights weights/roadscan_yolo11s_local.pt \
    --data data/local_islamabad/yolo/local_test.yaml --split test --name y11s_local_ft
# (d) report
python training/domain_gap.py --before runs/eval/y11s_rdd_on_local_test.json \
    --after runs/eval/y11s_local_ft_test.json --out runs/eval/domain_gap
```

`domain_gap.py` refuses to compare evaluations made on different data.

---

## Faster R-CNN baseline

COCO-pretrained Faster R-CNN (MobileNetV3-FPN by default, or `--backbone resnet50`) with a new 5-output head (4 classes + background), trained on a subset of RDD2022 and evaluated with **the same metric code and the same split** as YOLO11:

```bash
python training/train_faster_rcnn.py --data data/processed/rdd2022_yolo/rdd2022.yaml --subset 3000 --epochs 12 --name frcnn_mbv3
python training/evaluate.py --type frcnn --weights runs/frcnn/frcnn_mbv3/best.pt \
    --data data/processed/rdd2022_yolo/rdd2022.yaml --split val --name frcnn_mbv3
python training/evaluate.py --weights runs/train/rdd_y11n/weights/best.pt --data data/processed/rdd2022_yolo/rdd2022.yaml --split val --name rdd_y11n
python training/evaluate.py --weights runs/train/rdd_y11s/weights/best.pt --data data/processed/rdd2022_yolo/rdd2022.yaml --split val --name rdd_y11s
python training/compare_models.py runs/eval/rdd_y11n_val.json runs/eval/rdd_y11s_val.json runs/eval/frcnn_mbv3_val.json \
    --out runs/eval/model_comparison
```

The comparison table lists precision, recall, F1, mAP@0.5, mAP@0.5:0.95, per-class AP, FPS (with the device), model size and parameter count, plus a chart.

---

## Video inference

```bash
python -m roadscan analyze path/to/drive.mp4 --gps path/to/drive_gps.csv
# options: --weights --conf --device cpu|0 --stride N --video-start 2026-12-03T10:15:00+05:00 --time-offset 2.5
```

Outputs, named `<video>_<timestamp>` (the *run ID*):

| File | Content |
|---|---|
| `outputs/videos/<run>_annotated.mp4` | boxes with track ID, class, confidence, severity; grey dashed unconfirmed tracks; HUD; legend; ROI line |
| `outputs/reports/<run>_defects.csv` | **one row per confirmed defect** (columns below) |
| `outputs/reports/<run>_tracks.csv` | every track incl. unconfirmed ones (audit trail of the counting rule) |
| `outputs/reports/<run>_summary.json` / `.md` | totals, class and severity distributions, GPS coverage, unmeasured count, processing time, FPS, model, calibration, GPS sync, warnings, config snapshot |
| `outputs/reports/<run>_crops/` | the image region each defect's severity was measured on |
| `outputs/maps/<run>_map.html` | Folium map (only when defects have GPS positions) |

**CSV columns:** `defect_id, track_id, damage_class, damage_class_name, confidence (mean), max_confidence, class_consistency, severity, severity_measurement_status, severity_reason, normalized_size, normalized_size_metric, estimated_length, estimated_width, estimated_area, crack_width` (all in lane widths) `, estimated_length_m, estimated_width_m, crack_width_m` (only if the real lane width was calibrated) `, distance_ahead_lw, first_seen_timestamp, last_seen_timestamp, representative_timestamp, representative_frame, representative_latitude, representative_longitude, gps_status, gps_sync_method, gps_time_gap_s, total_track_frames, first_frame, last_frame, confirmed_at_frame, box_x1..box_y2, relative_size_pct, size_in_image`. Unavailable values are empty.

**Size in the image.** `relative_size_pct` is the share of the frame covered by the defect's largest box, and `size_in_image` labels it SMALL (< 2%), MEDIUM-SIZED or LARGE (≥ 8%). It needs no calibration, so it still helps to rank defects when severity is NOT MEASURED. It is **not** a severity: the same pothole covers more of the image when the camera is closer.

**Confidence and tracking.** `detector.conf` decides which boxes can start a track. Weaker boxes, down to `detector.track_low_conf` (0.1), may only continue an existing one, for example while a shadow passes over a pothole.

**Counting rule.** A ByteTrack track becomes a defect (and gets its `defect_id`) the moment it has been seen in `tracking.min_track_frames` (= 5) processed frames. That is the only place a defect is counted, so it is counted exactly once. Tracks that never reach five frames (shadows, lane paint, tar seams, flicker) are drawn grey and dashed, listed in `tracks.csv`, and never counted. The class of a defect is the confidence-weighted majority over its history, and its consistency is reported.

**Robustness.** Unsupported formats, corrupted videos and missing files give clear errors. Unreadable frames are skipped and counted. If processing is interrupted (Ctrl+C, or the app stopping), the frames processed so far are still written out with `status: interrupted`.

### Single photos

```bash
python -m roadscan detect-images path/to/photos/      # a folder, or one image
# options: --weights --conf --imgsz 960 --device cpu|0 --calibration my_camera.yaml
```

Writes `outputs/images/<run>/` with the annotated photos, `detections.csv` and `summary.json`. Photos are not tracked, so the same pothole in two photos is two detections. The whole photo is searched, with no horizon crop. Severity is NOT MEASURED unless you pass a calibration made for that camera.

---

## Example outputs

Real outputs from the trained YOLO11s model, copied from the team's Colab runs into [`docs/examples/`](docs/examples/). The Islamabad drive is Mapillary sequence `7AwvynbMijKP0SetJzxGFs` (1,000 photos stitched into a 1 fps video, 1280×960), analysed with the approximate calibration `config/calibration_mly7Awv.yaml`, the sparse tracker settings and `--no-enhance` at 25.7 FPS on a T4.

**Annotated frames** (boxes from the run's `defects.csv`, drawn in the same style as the annotated video: orange = MEDIUM, red = HIGH):

<table>
<tr>
<td><img src="docs/examples/islamabad_7Awv/frame_defect1.jpg" width="300"><br>#1 longitudinal crack (D00), MEDIUM</td>
<td><img src="docs/examples/islamabad_7Awv/frame_defect2.jpg" width="300"><br>#2 longitudinal crack (D00), HIGH</td>
<td><img src="docs/examples/islamabad_7Awv/frame_defect3.jpg" width="300"><br>#3 alligator crack (D20), HIGH</td>
</tr>
<tr>
<td><img src="docs/examples/islamabad_7Awv/crops/defect_0001.jpg" width="200"></td>
<td><img src="docs/examples/islamabad_7Awv/crops/defect_0002.jpg" width="200"></td>
<td><img src="docs/examples/islamabad_7Awv/crops/defect_0003.jpg" width="300"></td>
</tr>
</table>

The second row shows the crops the severity was measured on (`<run>_crops/`).

**Defect map.** Every defect has a GPS position, so the run writes a Folium map. The preview below compares the default threshold (conf 0.25, 3 defects) with a lower one (conf 0.15, 8 defects):

![Defects on the Islamabad route](docs/examples/islamabad_7Awv/map_preview.png)

Interactive maps: [conf 0.25](https://htmlpreview.github.io/?https://github.com/mustafa007-1/roadscan/blob/main/docs/examples/islamabad_7Awv/map.html) · [conf 0.15](https://htmlpreview.github.io/?https://github.com/mustafa007-1/roadscan/blob/main/docs/examples/islamabad_7Awv/conf015/map.html) (or download the `.html` and open it in a browser).

**Defects CSV** ([full file](docs/examples/islamabad_7Awv/defects.csv), selected columns):

| defect_id | track_id | class | confidence | severity | severity_reason (short) | frame | latitude | longitude |
|---:|---:|---|---:|---|---|---:|---:|---:|
| 1 | 36 | D00 Longitudinal crack | 0.581 | MEDIUM | crack width below resolution; length used | 481 | 33.61442 | 73.12477 |
| 2 | 74 | D00 Longitudinal crack | 0.584 | HIGH | box clipped at 8 lane widths; box extent used | 609 | 33.59781 | 73.13732 |
| 3 | 80 | D20 Alligator crack | 0.589 | HIGH | box clipped at 8 lane widths; box extent used | 616 | 33.59675 | 73.13795 |

The other files of this run: [`tracks.csv`](docs/examples/islamabad_7Awv/tracks.csv) (4 tracks, 1 unconfirmed and not counted), [`summary.md`](docs/examples/islamabad_7Awv/summary.md) and [`summary.json`](docs/examples/islamabad_7Awv/summary.json). A second example with no GPS and no calibration (UK dashcam, all severities NOT MEASURED) is in [`docs/examples/uk_dashcam/`](docs/examples/uk_dashcam/).

**Annotated video.** The preview at the top of this README ([`preview.gif`](docs/examples/islamabad_7Awv/preview.gif)) is an excerpt of the run's annotated video: frames 470–624, where all three defects appear, played at 8 frames per second. The full annotated video (1,000 frames, about 105 MB) is too large for Git. It is in the team Drive folder (`RoadScan/outputs/videos/video_20261212_093718_annotated.mp4`; [open on Drive](https://drive.google.com/file/d/18n0jDkN_VT0xTdkYvKznWAPGu5xAWokj/view), team access only). Running `python -m roadscan analyze` recreates it.

> The two HIGH grades come from the box-extent fallback (crack pixels not isolated), so they overestimate size; see [Limitations](#limitations). Mapillary imagery: CC BY-SA 4.0, see `ATTRIBUTION.csv` in the sequence folder.

---

## GPS preparation

Record a GPS log alongside the video (GPX or CSV; formats in [`data/README.md`](data/README.md)). RoadScan aligns times in this order:

1. **Relative log**: the CSV has `elapsed_s` measured from the video start.
2. **Manual start time**: `--video-start` (or the app's field) gives the wall-clock time of the first frame.
3. **Video creation time** from the file's metadata (via ffprobe).

`geotag.time_offset_s` corrects clock differences (some phones stamp the file with the time recording *stopped*: use a negative offset equal to the video length).

Each defect is located at its **representative frame** — where its box was largest, i.e. where the car was closest to it — by linear interpolation between the two surrounding fixes. Fixes implying impossible speeds (`max_speed_kmh`) are dropped as drift, as are fixes with poor reported accuracy. If no position can be determined, the defect stays in the report with `gps_status` = `no_gps_log`, `outside_log_range`, `gap_too_large` or `no_time_reference`. Coordinates are never invented.

---

## Camera calibration

Severity is measured relative to the lane width in a bird's-eye view (BEV), so each dashcam mounting needs a one-time calibration:

```bash
# interactive: click 4 points on your lane edges (bottom-left, bottom-right, top-right, top-left), Enter
python training/calibrate.py --video drive.mp4 --time 12 --quad-length-m 12 --lane-width-m 3.5

# without a display (e.g. Colab): give the points
python training/calibrate.py --image frame.jpg --points 410,700 870,700 690,455 590,455 --quad-length-lw 3.4
```

Pick a straight, flat stretch. The quad length can be given in **lane widths** (no metric assumption), or in metres together with the measured lane width. The calibration is saved to `config/calibration.yaml` and reused for every video from the same mounting, together with `config/calibration_preview.jpg` (the marked lane and its bird's-eye view; lane edges should look straight and parallel). Videos at a different resolution with the same aspect ratio are rescaled automatically. A different aspect ratio needs a new calibration.

Without calibration, defects are still detected, counted and geotagged, but **severity is NOT MEASURED** with the reason recorded.

---

## Severity assessment

![Severity measurement](docs/figures/fig4_severity.png)

1. The defect's **largest box** (closest observation) is mapped through the homography onto the road plane, in lane-width units.
2. **Cracks** (D00/D10/D20): inside the box, adaptive thresholding isolates dark pixels; morphological opening and closing clean them; only components that span a large part of the box are kept (texture and specks are rejected); `skeletonize` gives the crack's centre line. Crack **length** = extent of the skeleton on the road plane. **Mean width** = crack area / skeleton length, converted across the crack direction. Width is only used where one image pixel is small enough, at that distance, to resolve it.
3. **Alligator cracks** use the damaged area (lane width²). **Potholes** use their width (lane widths) and are **never below MEDIUM**.
4. Thresholds from `config/severity.yaml` map each measure to LOW / MEDIUM / HIGH:

| Class | Measure | LOW → MEDIUM | MEDIUM → HIGH |
|---|---|---:|---:|
| D00, D10 | crack length / lane width | 0.5 | 1.0 |
| D00, D10, D20 | mean crack width / lane width | 0.005 | 0.012 |
| D20 | area / lane width² | 0.15 | 0.40 |
| D40 | width / lane width (min. MEDIUM) | 0.10 | 0.25 |

These values are **experimental starting points**, not validated engineering thresholds and not a pavement condition index. Tune them by comparing RoadScan's grades with human grades (`training/evaluate_video.py`). **NOT MEASURED** is reported, with the reason, when: there is no calibration, the box is too small, it reaches above the horizon, it is too far beyond the calibrated area, or severity is disabled. A grade is never invented.

---

## Streamlit app

```bash
streamlit run app.py
```

| Page | What it does |
|---|---|
| **Dashboard** | project introduction, system status (GPU, libraries, ffmpeg), every model found and whether it is usable, calibration status, dataset statistics, evaluation results, latest run |
| **Video Analysis** | upload video + GPS log (+ optional calibration file), pick a trained model, set confidence / frame sampling / confirmation frames / device / preprocessing / GPS sync; live progress; clear errors; original-vs-preprocessed preview |
| **Image Detection** | upload one or more photos, pick a model, input size and confidence; annotated photos, detection table, ZIP download |
| **Detection Results** | annotated video, unique-defect count, unconfirmed tracks, FPS, processing time, class and severity charts, defect table, track audit |
| **Severity Analysis** | calibration used, thresholds, per-defect measurements, reasons for NOT MEASURED, the crop each defect was measured on |
| **Interactive Map** | Folium map with severity layers and legend, filters by severity and class, popups (ID, class, severity, GPS, confidence, measurements) |
| **Reports** | download CSVs, summary, annotated video, map and log; model evaluation results and comparison/domain-gap reports from `runs/eval/` |

Without trained weights, Video Analysis shows **"Model not trained / not found"** and does not process anything. Previous runs stay selectable in the sidebar. The map loads Leaflet and OpenStreetMap tiles from the internet, so it needs a connection.

---

## Evaluation methodology

**Detection** (`training/evaluate.py`, shared by all models): predictions at confidence ≥ 0.001 are matched greedily (by score) to unmatched ground-truth boxes of the same class with IoU ≥ threshold.
- **AP** per class = area under the all-point-interpolated precision-recall curve. **mAP@0.5** and **mAP@0.5:0.95** (mean over IoU 0.50 … 0.95). Classes absent from the evaluation set are reported as `null` and excluded from the mean.
- **Precision / Recall / F1** at a fixed confidence (default 0.25) and IoU 0.5, pooled over classes (the F1 used by the CRDDC benchmark); also per class. The F1-maximising threshold is reported separately, never silently substituted.
- **Speed**: mean end-to-end predict time per image after 5 warm-up images (FPS, with the device name); model size; parameters; peak GPU memory.
- Evaluate on `val` (RDD2022 hold-out) or `test` (local routes). Evaluating on `train` prints a warning — it is not test performance.

**Tracking and counting** (`training/evaluate_video.py`): while watching a video, write a reference CSV with one row per real defect (`ref_id, damage_class, timestamp_s, severity`). Pipeline defects are matched to reference defects of the same class within their seen-interval ± tolerance. Reported: pipeline vs manual count, **count accuracy** = 1 − |N_pipeline − N_ref| / N_ref (and whether within ±15%), **duplicates** (extra pipeline defects for an already matched real one), **missed** defects, false positives, per class.

**Severity**: on matched pairs with a human grade — **agreement %** (target ≥ 70%), within-one-grade %, quadratic-weighted Cohen's kappa, 3×3 confusion matrix, per-class agreement. Pairs where RoadScan said NOT MEASURED are counted separately and never as agreement.

**Performance**: the summary of every run records processing time, average pipeline FPS, detector-only FPS and peak GPU memory.

---

## Configuration

All parameters live in `config/` (defaults in `roadscan/config.py`; unknown keys are errors):

| File / key | Meaning |
|---|---|
| `settings.yaml → preprocess` | `max_width`, CLAHE (`clahe`, `clahe_clip_limit`, `clahe_tile_grid`), bilateral (`bilateral`, `bilateral_diameter`, sigmas), `enhance_for_detection`, `horizon_frac`, `crop_to_roi` |
| `→ detector` | `weights`, `conf`, `track_low_conf`, `iou`, `imgsz`, `device`, `half`, `tracker` (ByteTrack; its confidence thresholds follow `conf`), `class_map` (explicit only), `cpu_fallback_on_oom` |
| `→ tracking` | `min_track_frames` (5), `frame_stride`, `max_missed_frames`, `iou_match_threshold`, `class_consistency_warn` |
| `→ geotag` | `time_offset_s`, `max_gap_s`, `max_speed_kmh`, `max_accuracy_m` |
| `→ output` | `outputs_dir`, `write_video`, `browser_friendly_video`, `draw_hud`, `draw_unconfirmed`, `save_tracks_csv` |
| `severity.yaml` | thresholds above, `min_box_*_px`, `max_measure_distance_lw`, crack extraction parameters |
| `calibration.yaml` | `image_size`, `src_points`, `quad_length_lw`, `lane_width_m`, `horizon_y` |

The environment variable `ROADSCAN_OUTPUTS_DIR` overrides `output.outputs_dir`.

---

## Testing

```bash
pytest            # 108 tests, about 25 s on a laptop CPU
```

Covered: VOC→YOLO conversion and annotation validation (clipping, zero-area boxes, unknown classes, broken XML, corrupted/missing images); route-wise splitting without leakage; model loading, refusal of COCO-class weights and missing weights; the real Ultralytics + ByteTrack path; video reading (metadata, sampling, corrupted and unsupported files); preprocessing; track IDs, five-frame confirmation and once-only counting; severity grading and every NOT MEASURED reason; calibration math, save/load and rescaling; GPS parsing (CSV/GPX), drift and accuracy filters, interpolation and gaps; CSV and summary generation; map generation; interrupted runs; detection metrics; counting/severity evaluation; and Streamlit start-up plus every page.

The tests use small **synthetic** inputs (generated road images and videos, a synthetic GPS track) and a test-only blob detector, so they are fast and deterministic. These generators live in `tests/synthetic.py` and are never used by the application.

---

## Limitations

- Detection quality on Pakistani roads is limited (see Known gaps); the included weights were trained on RDD2022 (Japan, India, Czech Republic, United States).
- Thin, low-contrast cracks are easily confused with shadows, lane paint and tar seams. Potholes look different when wet, shaded or distant.
- RDD2022 has **no Pakistani roads**: a domain gap is expected, and the local set is small.
- Class imbalance: far fewer potholes than cracks in RDD2022.
- Severity relies on a **flat-road** calibration per mounting and on box size / crack pixels; it is a heuristic, not an engineering measurement. Bumpy roads, slopes and camera movement distort the bird's-eye view.
- Phone GPS can drift by several metres; positions are interpolated at 1 Hz-ish fix rates.
- ByteTrack can split one defect into two tracks after a long occlusion (counted twice) or merge neighbouring defects; the counting evaluation measures this.
- The app processes one video at a time on the local machine.

## Future improvements

- Record and label video **from the camera RoadScan will be used with** (the team's own dashcam on Islamabad roads; Roboflow export → Cell 7) and fine-tune on it; this is the single most important next step. The Bengaluru check (§16) shows that footage type matters as much as country.
- A full independent count and severity grading of a complete drive, to test the ±15% counting and ≥ 70% severity targets properly.
- Measured calibration (lane width and camera height) of the team's own dashcam.
- Segment Anything (SAM) masks prompted by YOLO boxes for pixel-accurate damage area (stretch goal).
- ONNX export (`training/export_onnx.py`) for faster CPU inference (stretch goal).
- Automatic horizon / lane detection to replace manual calibration.
- Multi-drive map merging (de-duplicate the same pothole seen on different days).

---

## References

1. J. Redmon, S. Divvala, R. Girshick, A. Farhadi, "You Only Look Once: Unified, Real-Time Object Detection," CVPR 2016.
2. D. Arya, H. Maeda, S. K. Ghosh, D. Toshniwal, Y. Sekimoto, "RDD2022: A multi-national image dataset for automatic road damage detection," *Geoscience Data Journal*, 11(4), 846–862, 2024. doi:10.1002/gdj3.260
3. Y. Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box," ECCV 2022.
4. H. Maeda et al., "Road Damage Detection and Classification Using Deep Neural Networks with Smartphone Images," *Computer-Aided Civil and Infrastructure Engineering*, 33(12), 2018.
5. S. Ren, K. He, R. Girshick, J. Sun, "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks," NeurIPS 2015.
6. T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context," ECCV 2014.
7. Ultralytics, YOLO11 documentation, https://docs.ultralytics.com/models/yolo11
8. A. Buslaev et al., "Albumentations: Fast and Flexible Image Augmentations," *Information*, 11(2), 2020.
9. G. Bradski, "The OpenCV Library," *Dr. Dobb's Journal*, 2000.

## License

[AGPL-3.0](LICENSE), as required by Ultralytics YOLO, which this project builds on. RDD2022 is licensed CC BY-SA 4.0 by its authors.
