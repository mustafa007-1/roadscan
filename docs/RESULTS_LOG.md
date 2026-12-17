# RoadScan – Training and Evaluation Log

Running record of every training run and evaluation, kept for the final report.
All numbers are copied from the actual Colab output; nothing is estimated.

## Final summary (v1.0, 12 December 2026)

| Proposal target | Result | Met? |
|---|---|---|
| mAP50 ≥ 0.50 | 0.596 (YOLO11s, RDD2022 val) | ✅ |
| F1 ≥ 0.60 | 0.604 at conf 0.25 | ✅ |
| ≥ 20 FPS | detector 80.7 FPS; full pipeline 24–26 FPS (T4, `--no-enhance`) | ✅ |
| Counting within ±15% | human check on 43 frames: 2 of 3 matched (§13); AI-generated full-drive reference: 2 of 11 damaged sections found (§14). After the tracking fix: 3 of 11 (§18) | ❌ not met |
| Severity agreement ≥ 70% | 1 of 2 matched pairs (§13) | ❌ not demonstrated |

Other findings: UK fine-tuning raises UK pothole mAP50 from 0.285 to 0.510 (§8); on Pakistani
pothole photos the model reaches only 0.105–0.178 mAP50 (§12). On full drives RoadScan is precise
but misses most damage, both in Islamabad (2–5 of 11 sections, §14–15) and on an in-domain drive
in Bengaluru (0–2 of 12, §16), so the main missing piece is labelled data from the same kind of
camera footage RoadScan is run on, not only local Pakistani images. Section 7 lists the targets as they stood before the video check.

> **Correction, 17 December 2026.** Sections 10–16 were measured with a tracking bug that was fixed
> afterwards (section 17). The conf 0.25 runs show no sign of wrongly joined defects, but the old code
> also failed to count weak defects. The conf 0.15 runs (§11, §14, §15 run E, §16 run F) contain
> defects joined from unrelated detections and should not be relied on. **Section 18 has the re-run
> results and replaces them.**

## 1. Dataset (RDD2022 subset)

| Item | Value |
|---|---|
| Source | RDD2022 (CRDDC 2022 release), FigShare, MD5-verified |
| Countries | Japan, India, Czech, United States |
| Classes kept | D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole |
| Split | 85 / 15, stratified by country |
| Train images | 21,969 (14,472 labelled, 7,497 background) |
| Val images | 3,877 (2,528 labelled, 1,349 background) |
| Train instances | D00 11,271 · D10 6,604 · D20 7,829 · D40 4,927 |
| Val instances | D00 2,071 · D10 1,137 · D20 1,385 · D40 835 (total 5,428) |
| Labels dropped (not in scope) | D44 5,057 · D50 3,581 · D43 793 · D01 179 · D11 45 · D0w0 1 |
| Clipped boxes / file errors | 0 / 1 (see `dataset_report.md`) |
| Image size | resized to 640 |

Val images per country: Czech 424, India 1,156, Japan 1,576, United States 721.

## 2. Training setup (common)

- Hardware: Google Colab, NVIDIA Tesla T4 (15 GB), AMP on
- Framework: Ultralytics 8.4.x, PyTorch 2.14, Python 3.13
- Transfer learning from COCO-pretrained weights
- 100 epochs, imgsz 640, lr0 0.01, lrf 0.01, MuSGD optimizer, patience 20
- Augmentation: mosaic 1.0 (switched off for the last 10 epochs), HSV, flip-LR 0.5, translate 0.1, scale 0.5, random erasing 0.4
- Runs saved to Google Drive and resumed from `last.pt` after each Colab disconnect

## 3. YOLO11n (2.59 M parameters)

Final validation (Ultralytics, epoch 100):

| P | R | F1 | mAP50 | mAP50-95 |
|---:|---:|---:|---:|---:|
| 0.620 | 0.539 | 0.577 | 0.569 | 0.285 |

Official evaluation (`training/evaluate.py`, conf 0.25): see section 6.

## 4. YOLO11s (9.43 M parameters, 21.7 GFLOPs)

- Batch 34 (auto-batch), trained 5–10 Dec 2026 across several Colab sessions
  (resumed at epochs 16, 47, 61 and 81; no epochs lost)
- Best epoch: **83** (`best.pt`), copied to `weights/roadscan_yolo11s.pt` (19.2 MB)

Validation of `best.pt` (Ultralytics):

| Class | Images | Instances | P | R | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| all | 3,877 | 5,428 | 0.631 | 0.570 | 0.603 | 0.307 |
| D00 | 1,305 | 2,071 | 0.612 | 0.611 | 0.633 | 0.358 |
| D10 | 751 | 1,137 | 0.608 | 0.557 | 0.584 | 0.270 |
| D20 | 1,106 | 1,385 | 0.678 | 0.642 | 0.680 | 0.373 |
| D40 | 459 | 835 | 0.627 | 0.471 | 0.514 | 0.227 |

- F1 at the best epoch (from `training_summary.json`): 0.5996
- Speed on T4: 0.2 ms preprocess + 5.3 ms inference + 0.9 ms postprocess per image (model only, not the full pipeline)

Validation progress (selected epochs):

| Epoch | P | R | mAP50 | mAP50-95 |
|---:|---:|---:|---:|---:|
| 46 | 0.618 | 0.560 | 0.588 | 0.300 |
| 58 | 0.633 | 0.560 | 0.592 | 0.303 |
| 67 | 0.626 | 0.568 | 0.596 | 0.305 |
| 76 | 0.639 | 0.562 | 0.601 | 0.307 |
| 83 (best) | 0.633 | 0.569 | 0.603 | 0.307 |
| 90 | 0.641 | 0.564 | 0.603 | 0.306 |
| 100 | 0.649 | 0.562 | 0.600 | 0.303 |

Observations:
- YOLO11s beats YOLO11n on every metric; the gain is mostly recall (+0.03).
- mAP peaked at epoch 83. After mosaic was switched off (epoch 91) precision rose
  but recall fell slightly, so the last 10 epochs did not improve mAP.
- Potholes (D40) are the weakest class (recall 0.47): fewest training instances
  and the widest variation in size and lighting.
- Note: the `args` block of `training_summary.json` for resumed runs shows the
  resume command's defaults (e.g. `yolo11n.pt`, batch 16). The true settings are
  in the run's `args.yaml`.

Official evaluation (`training/evaluate.py`, 11 Dec 2026, `eval/rdd_y11s_val.json`):

| P | R | F1 | mAP50 | mAP50-95 | AP50 D00 | AP50 D10 | AP50 D20 | AP50 D40 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.652 | 0.563 | **0.604** | 0.596 | 0.288 | 0.613 | 0.583 | 0.666 | 0.524 |

The project's own metric code gives slightly lower mAP than Ultralytics' validator
(0.596 vs 0.603) because the two compute AP differently. All three models in
section 6 use the same code, so the comparison between them is fair.

Speed: 80.7 FPS on a Tesla T4 (batch 1, end-to-end per image as measured by
`evaluate.py`). A first run had no GPU (1.86 FPS on CPU); the GPU re-run gave
identical accuracy numbers, confirming they do not depend on the device.

## 5. Faster R-CNN baseline (MobileNetV3-FPN)

- Trained on a 3,000-image subset for 12 epochs (compute limit), so the comparison
  favours YOLO and this must be stated in the report.
- Earlier comparison against YOLO11n: YOLO11n was better on every metric, about
  1.9× faster and about 14× smaller.

Official evaluation (`eval/frcnn_mbv3_val.json`): see section 6.

## 6. Three-model comparison

Generated by `training/compare_models.py` (`eval/model_comparison.md/.json/.png`).
Same validation split (3,877 images), same metric code, F1 at conf 0.25.

| Model | Precision | Recall | F1 | mAP50 | mAP50-95 | FPS (device) | Size MB | Params M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n | 0.663 | 0.508 | 0.575 | 0.561 | 0.266 | 78.9 (T4) | 5.5 | 2.61 |
| **YOLO11s** | 0.652 | 0.563 | **0.604** | **0.596** | **0.288** | 80.7 (T4) | 19.2 | 9.43 |
| Faster R-CNN MBv3-FPN | 0.308 | 0.456 | 0.368 | 0.301 | 0.116 | 42.2 (T4) | 76.1 | 18.97 |

AP50 per class:

| Model | D00 | D10 | D20 | D40 |
|---|---:|---:|---:|---:|
| YOLO11n | 0.586 | 0.551 | 0.651 | 0.457 |
| YOLO11s | 0.613 | 0.583 | 0.666 | 0.524 |
| Faster R-CNN | 0.363 | 0.226 | 0.457 | 0.157 |

Observations:
- YOLO11s is the most accurate model: +0.035 mAP50 and +0.029 F1 over YOLO11n.
  The biggest gain is on potholes (D40 AP50 0.457 → 0.524).
- YOLO11n has the highest precision, but YOLO11s finds many more defects (recall
  0.508 → 0.563), which matters more for an inspection tool.
- Faster R-CNN is far behind on every metric and is the largest model on disk.
  Its training was limited (3,000-image subset, 12 epochs), so it is a weak
  baseline rather than a fair estimate of what Faster R-CNN can do.
- YOLO11s runs as fast as YOLO11n on a T4 (80.7 vs 78.9 FPS). At batch size 1
  the time per image is dominated by fixed overhead (pre-processing, NMS, Python),
  not by the network, so the larger model's extra accuracy costs almost no speed
  on a GPU. On a CPU or edge device the gap would be larger.
- Model chosen for the RoadScan pipeline: **YOLO11s** (`weights/roadscan_yolo11s.pt`).

## 7. Targets

| Target | Status |
|---|---|
| mAP50 ≥ 0.50 | Met: YOLO11s 0.596 (`evaluate.py`), 0.603 (Ultralytics); YOLO11n 0.561; Faster R-CNN 0.301 does not |
| F1 ≥ 0.60 | Met: YOLO11s 0.604 (`evaluate.py`, conf 0.25); YOLO11n 0.575 and Faster R-CNN 0.368 do not |
| ≥ 20 FPS | Detector met: YOLO11s 80.7 FPS on T4 (`evaluate.py`); full video pipeline (tracking, severity, GPS) still to be measured |
| Count accuracy within ±15% | Needs annotated Islamabad route video |
| Severity agreement ≥ 70% | Needs human reference labels |

## 8. UK potholes fine-tuning

Data: *An annotated water-filled, and dry potholes dataset for deep learning
applications*, Mendeley Data, doi:10.17632/tp95cdvgm8.1, CC BY 4.0. Phone photos
from Kent, UK; one class, mapped to D40.

Conversion (`prepare_uk_potholes.py convert`, seed 42, 80/20 random split):

| Item | Value |
|---|---|
| Images used | 709 of 713 (train 567 / val 142) |
| Potholes | train 944 / val 204 |
| Label files excluded | 4 (Pothole-261, -262, -268, -271: values far outside 0–1, not valid normalised YOLO; left out, not repaired) |
| Boxes clipped to the image edge | 17 |
| Boxes dropped | 0 |

Before fine-tuning, RDD2022-only YOLO11s on the 142 UK validation photos
(`eval/y11s_on_uk_val.json`):

| P | R | F1 | mAP50 (= AP50 D40) | mAP50-95 | FPS (T4) |
|---:|---:|---:|---:|---:|---:|
| 0.373 | 0.294 | 0.329 | 0.285 | 0.142 | 76.7 |

This is a large domain gap: D40 AP50 is 0.524 on RDD2022 val but 0.285 on these UK photos.

Fine-tuning setup: from `roadscan_yolo11s.pt`; train = 567 UK + 4,000 replayed
RDD2022 images (4,567 total); validation during training = RDD2022 val + UK val
(4,019 images); 30 epochs, first 10 layers frozen, batch 16, patience 10.
Ultralytics' `optimizer=auto` overrode `lr0=0.002` and chose AdamW, lr 0.00125.

Run `uk_ft` (11 Dec 2026, weights `weights/roadscan_yolo11s_uk.pt`): early stopping
after 11 epochs; the best checkpoint was **epoch 1**. The validation set used during
training is 96% RDD2022, and RDD2022 accuracy fell as soon as AdamW warmed up to
lr ≈ 0.0012, so the first epoch was the best compromise.

UK held-out photos (142 images, 204 potholes):

| Metric | YOLO11s (RDD2022 only) | Fine-tuned | Change |
|---|---:|---:|---:|
| Precision | 0.373 | 0.536 | +0.163 |
| Recall | 0.294 | 0.475 | +0.181 |
| F1 | 0.329 | 0.504 | +0.175 |
| mAP50 (D40) | 0.285 | 0.470 | **+0.185** |
| mAP50-95 | 0.142 | 0.257 | +0.115 |

D40-only precision is 0.591. The micro precision above also counts 17 crack
detections on the UK photos; those photos have no crack labels, so some of these
may be real cracks rather than errors.

RDD2022 validation (did it forget?):

| Model | P | R | F1 | mAP50 | mAP50-95 | D00 | D10 | D20 | D40 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s | 0.652 | 0.563 | **0.604** | **0.596** | **0.288** | 0.613 | 0.583 | 0.666 | 0.524 |
| YOLO11s + UK (`uk_ft`) | 0.610 | 0.570 | 0.589 | 0.574 | 0.265 | 0.607 | 0.563 | 0.630 | 0.494 |

Conclusion: a large gain on UK photos (+0.185 mAP50) at a small cost on RDD2022
(−0.022 mAP50; F1 drops below the 0.60 target). YOLO11s stays the main model.
Run 2 (`uk_ft2`, weights `weights/roadscan_yolo11s_uk2.pt`): SGD at lr 0.002,
no warm-up, UK training images repeated 3× (1,701 UK + 4,000 RDD2022 = 5,701
training images). Early stopping after 13 epochs; best checkpoint **epoch 3**.
Validation during training stayed flat (mAP50 0.565–0.577) instead of collapsing
after epoch 1 as in run 1.

All three models on both test sets (`evaluate.py`, F1 at conf 0.25):

| Model | UK F1 | UK mAP50 | UK mAP50-95 | RDD F1 | RDD mAP50 | RDD mAP50-95 | RDD D40 AP50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s (RDD2022 only) | 0.329 | 0.285 | 0.142 | **0.604** | **0.596** | **0.288** | **0.524** |
| + UK run 1 (`uk_ft`, AdamW auto) | 0.504 | 0.470 | 0.257 | 0.589 | 0.574 | 0.265 | 0.494 |
| + UK run 2 (`uk_ft2`, SGD, UK ×3) | **0.564** | **0.510** | **0.313** | 0.585 | 0.566 | 0.265 | 0.467 |

Conclusions:
- Fine-tuning closes much of the domain gap: UK pothole mAP50 goes from 0.285 to
  0.510 (+0.225), and UK recall from 0.294 to 0.569.
- It costs some RDD2022 accuracy (mAP50 −0.03, F1 −0.02), even with 4,000 replayed
  images and a frozen backbone. Pothole AP50 on RDD2022 drops most (0.524 → 0.467),
  which suggests UK potholes, photographed by phone from many angles, look different
  from dashcam potholes.
- **YOLO11s (RDD2022 only) stays the main RoadScan model**: it is the only one that
  meets both proposal targets on the benchmark. The UK models are a
  domain-adaptation result. For a new region, a small labelled local set gives a
  large local gain at a small cost elsewhere. The model for Islamabad should be
  chosen on a labelled Islamabad test set (Cell 7).

## 9. Full pipeline on the UK front dashcam clip

`Dashcam-Front.mp4` (UK potholes dataset, CC BY 4.0; never used for training):
1920×1080, 30 fps, 1,021 frames (34 s), processed at 1280×720, stride 1, with
`roadscan_yolo11s_uk.pt` on a T4. No calibration and no GPS log.

| Item | Value |
|---|---|
| Unique defects (confirmed after 5 frames) | 11: D00 8, D10 0, D20 1, D40 2 |
| Unconfirmed short tracks (not counted) | 7 |
| Severity | 11 NOT MEASURED (no calibration) |
| GPS coverage | 0% (position only burned into the picture) |
| Processing time | 114.5 s, i.e. 8.9 FPS end to end; 14.9 FPS for preprocessing + detection + tracking |

The counts cannot be scored without a hand-counted reference for this clip.

End-to-end speed is below the 20 FPS target. The timed detector step includes
CLAHE and bilateral filtering on every 1280×720 frame on Colab's 2 CPU cores, and
the total also includes reading the video from and writing the annotated video to
Google Drive. Section 10 shows the pipeline at 24–26 FPS with `--no-enhance` on
the Islamabad videos. A like-for-like 1080p benchmark of this clip (Cell 10) is
optional and has not been run.

## 10. Full pipeline on Islamabad Mapillary sequences

Images: Mapillary contributors, CC BY-SA 4.0 (photographer per frame in each
sequence's `ATTRIBUTION.csv`). Four forward-facing car sequences, chosen by eye
from a preview grid. Each sequence was stitched into a video at one frame per
median capture interval, with real GPS keyed to video time. Analysed with
`roadscan_yolo11s.pt`, `--min-track-frames 2` (photos are metres apart) and
`--no-enhance`, on a T4.

| Sequence (route) | Captured | Frames | Video fps | Unique defects | GPS coverage | End-to-end FPS | Detector FPS |
|---|---|---:|---:|---|---|---:|---:|
| Vm4mt2yn… (mlyVm4mt2ynRk) | Apr 2018 | 616 | 0.99 | 0 | – | 24.4 | 50.0 |
| 7AwvynbM… (mly7AwvynbMij) | Jul 2025 | 1,000 | 1.00 | 2: D00 1, D20 1 (+1 unconfirmed) | 2 of 2 (100%) | 25.5 | 56.1 |
| 33H7RexN… (mly33H7RexNTE) | Jul 2017 | 493 | 2.11 | 0 | – | 26.0 | 46.2 |
| H-trTmVJ… (mlyHtrTmVJNgX) | Jul 2017 | 491 | 2.11 | 0 | – | 26.1 | 48.5 |

Spot checks (by eye, not a measured accuracy):
- Both 7Awv detections look like real damage in their saved crops: a clear patch of
  alligator cracking (D20) and a faint longitudinal crack beside the yellow edge
  line (D00). They were geotagged by interpolation at about 33.5967, 73.1380 and
  33.5978, 73.1373, and a map was produced.
- Sampled frames from 33H7 (Faisal Avenue) show freshly surfaced, undamaged
  asphalt, so zero detections is consistent with what is visible. A sampled Vm4m
  frame shows mostly sound asphalt, with a broken, ravelled shoulder at the road
  edge that was not flagged; edge break-up is not one of the four trained classes.
- These sequences are mostly Islamabad's main avenues, which are largely well
  maintained. They demonstrate the full pipeline with real GPS but contain few
  defects, so they cannot measure counting accuracy. That needs video of damaged
  roads with a hand-counted reference.

Speed: with no enhancement, the full pipeline (decoding, detection, tracking,
reports, and writing the annotated video to Google Drive) ran at 24–26 FPS on
720p/960p frames, above the 20 FPS target. The detector step alone ran at 46–56 FPS.

## 11. Islamabad severity with the approximate calibration (Cell 12, first run)

Sequence 7Awv, YOLO11s, `--no-enhance`, `--min-track-frames 2`, approximate
calibration `config/calibration_mly7Awv.yaml` (T4, 22.7–25.6 FPS end to end).

| conf | Confirmed defects | Unconfirmed | Classes | Severity |
|---:|---:|---:|---|---|
| 0.25 | 3 | 1 | D00 2, D20 1 | MEDIUM 1, NOT MEASURED 2 |
| 0.15 | 11 | 13 | D00 9, D20 1, D40 1 | HIGH 6, MEDIUM 1, NOT MEASURED 4 |

What this run showed, and the fixes made afterwards:
- The two clear defects (the D20 alligator patch and a D00 crack) were NOT MEASURED
  because their boxes reach the horizon. Long cracks often run that far.
  **Fix:** severity is now measured on the part of the box within 8 lane widths,
  with a note that the far part is not measured.
- At conf 0.15 most extra detections have confidence ≈ 0.2. Some tracks span hundreds
  of frames (e.g. frames 29–772 with 4 detections): at about 1 frame per second, the
  default 30-frame track buffers joined separate cracks. **Fix:** `--max-missed-frames 2`
  and `config/bytetrack_sparse.yaml` (track_buffer 3) for photo sequences.
- Several HIGH grades at conf 0.15 come from boxes where crack pixels could not be
  isolated ("box extent used"), so they overstate length. Treat them as unreliable.
- Re-run with the fixes (same video, sparse-tracking options):

| conf | Confirmed | Unconfirmed | Classes | Severity | FPS |
|---:|---:|---:|---|---|---:|
| 0.25 | 3 | 1 | D00 2, D20 1 | MEDIUM 1, HIGH 2 | 25.7 |
| 0.15 | 8 | 21 | D00 7, D20 1 | MEDIUM 1, HIGH 7 | 25.5 |

  Every confirmed defect now has a grade and GPS coordinates. The one grade based on
  an isolated crack (D00, about 2.6 m, MEDIUM) is plausible. The HIGH grades fall back
  to the box size after clipping at 8 lane widths (for example, the D20 patch box
  spans several lanes, about 30 lane widths² in area). These overstate the damage and
  should not be trusted. Severity agreement still needs human labels and a proper
  calibration.

## 12. Pakistani potholes (Cell 11)

Data: *Comprehensive Dataset for Detecting Road Anomalies in Diverse Real-World
Situations*, Zenodo 13832363, CC BY 4.0. It is a Roboflow export with no class-names
file. Class ids were identified by viewing sample images (0 accident, 1 fighting,
2 potholes, 3 snatching, 4 car fire); class 2 was used, mapped to D40. That gives
1,136 images and 1,675 pothole boxes, used as a test set only. Many images carry
Roboflow augmentations (greyscale, noise, washed-out colour), and some are likely
augmented copies of the same photo, so this is a harder and less independent test
than real dashcam footage.

| Model | Precision | Recall | F1 | mAP50 (D40) | mAP50-95 | FPS (T4) |
|---|---:|---:|---:|---:|---:|---:|
| YOLO11s (RDD2022 only) | 0.476 | 0.082 | 0.140 | 0.105 | 0.033 | 83.0 |
| + UK run 1 | 0.520 | 0.130 | 0.207 | 0.140 | 0.041 | 83.2 |
| + UK run 2 | 0.562 | 0.151 | 0.238 | **0.178** | 0.054 | 79.7 |

Conclusions:
- Large domain gap on Pakistani potholes: the RDD2022 model finds only about 8% of
  them (pothole AP50 0.105, against 0.524 on RDD2022 and 0.285 on UK photos).
- Fine-tuning on another country's potholes (UK) still helps here (+0.07 mAP50,
  recall 0.08 → 0.15), so extra pothole variety transfers. But all models stay far
  below the targets on this set.
- This is the strongest evidence in the project that **locally labelled Pakistani
  road images are needed** (Cell 7) before RoadScan can be relied on locally.

## 13. Video counting and severity check (Islamabad 7Awv, partial reference)

**Reference.** Abdullah Khan reviewed 43 plain Mapillary photos (no RoadScan boxes,
annotated video and predictions not used) in three windows: frames 475–490, 605–620
and 748–758 (1 frame = 1 s). Frames 0–474, 491–604, 621–747 and 759–999 were **not
reviewed**. File: `docs/results/eval/mly7Awv_reference_partial.csv`.

| Ref | Class | Time (s) | Severity | Note |
|---:|---|---:|---|---|
| 1 | D00 | 481 | HIGH | longitudinal crack, left lane seam, frames 476–487 |
| 2 | D20 | 613 | HIGH | one continuous alligator-cracked section, frames 609–620 |
| 3 | D00 | 756 | HIGH | separate longitudinal crack, frames 754–756 |

The reviewer judged the suspected cracking at 753 s to be tyre marks. This is Abdullah's final answer (12 December 2026); his severity reasoning: both D00 cracks are longer than one lane width (3.6 m) and the D20 area spans more than half a lane width, so all three are HIGH.

**Result** (`training/evaluate_video.py`, conf 0.25 run `video_20261212_093718`,
class-aware matching, 1.5 s tolerance; the same with 4 s):

| Measure | Result |
|---|---|
| Count in reviewed windows | RoadScan 3, reference 3 (0% error, but only because errors cancel) |
| Matched | 2 of 3 (481 s D00; 616 s D20 ↔ 613 s) |
| Extra detection | 1: #2 at 609 s (D00) is part of the same D20 section as #3, so the section was split into two defects with different classes |
| Missed | 1: the D00 crack at 756 s (also missed by the conf 0.15 run) |
| Precision / recall on these windows | 2/3 = 0.67 / 2/3 = 0.67 |
| Severity agreement on matched pairs | 1 of 2 = 50% (481 s: RoadScan MEDIUM, reference HIGH); within one grade 2/2 |

Conclusions:
- Not a full-video evaluation. The windows were chosen around RoadScan's detections
  and one suspected location, so precision is favoured and missed defects elsewhere
  in the 1,000 frames are not counted. The ±15% counting and ≥70% severity targets
  are **not demonstrated** (n = 3 defects, 2 severity pairs).
- The failure modes are real: at 1 photo per second the view changes a lot between
  frames, so one long damaged section is tracked as two defects; and a crack seen in
  only about 3 frames was missed.
- A full independent count of all 1,000 frames is still needed for the targets.

## 14. Full-drive check against an AI-generated reference (Islamabad 7Awv, all 1,000 frames)

**This reference was made by an AI model (Claude Fable 5.2, Anthropic, high effort setting), not by a person.** It is reported
as model-vs-model agreement and is **not** used as ground truth for the proposal targets.

**How it was made.** The 1,000 plain frames were renumbered with a hidden random offset
(photo = frame + 5146, key kept separately) and packed in four zips of 250. A separate
Claude Fable 5.2 chat (no access to RoadScan output) reviewed them in driving order with a fixed prompt (one row per physical defect,
classes D00/D10/D20/D40, LOW/MEDIUM/HIGH by visible size, "unsure" flag). The key was then
used to convert photo numbers to frames. Frames 552–589 show no road (camera pointed at the
sky/cabin). Files: `docs/results/eval/mly7Awv_ai_reference_*` and `mly7Awv_ai_eval_*`.

**Reference contents.** 80 rows (51 without "unsure"): D10 39, D00 22, D20 10, D40 9. The AI
logged every transverse branch of a cracked section as a separate defect, so most rows
belong to a few long damaged stretches. Merging rows whose frame ranges overlap gives
**18 damaged sections (11 using confident rows only)**, the biggest being frames 362–507,
543–595, 193–235 and 605–621.

**Agreement with Abdullah's human review (§13).** All three of his defects appear in the AI
list at the same place and class: 481 s inside the long D00 lane-line crack (frames 364–489),
613 s as D20 alligator cracking (frames 610–619), 756 s as D00 (frames 754–756). Severity
agrees on 2 of 3 (AI MEDIUM vs human HIGH at 756 s). Both reviewers called the 753 s marks
tyre marks.

**RoadScan against the AI reference** (`training/evaluate_video.py`, class-aware, 1.5 s):

| Run | Reference | RoadScan | Reference | Matched | False pos. | Missed | Severity agreement |
|---|---|---:|---:|---:|---:|---:|---|
| conf 0.25 | all rows | 3 | 80 | 2 | 1 | 78 | 1/2 |
| conf 0.25 | confident rows | 3 | 51 | 2 | 1 | 49 | 1/2 |
| conf 0.15 | all rows | 8 | 80 | 5 | 3 | 75 | 2/5 |
| conf 0.15 | confident rows | 8 | 51 | 4 | 4 | 47 | 2/4 |

Defect-level counting is dominated by the different granularity (the AI splits a cracked
stretch into many branches), so the section-level view is the fairer one:

| Run | Damaged sections (confident) | Sections RoadScan found | RoadScan defects inside a section | Extra defects in an already-found section |
|---|---:|---:|---:|---:|
| conf 0.25 | 11 | 2 (18%) | 3 of 3 | 1 |
| conf 0.15 | 11 | 3 (27%) | 5 of 8 | 2 |

Conclusions:
- On this Islamabad drive RoadScan is **precise but misses most damage**: every conf 0.25
  detection lies on a damaged section, but it finds only 2 of 11 confidently damaged
  sections. This matches the low recall on Pakistani pothole photos (§12) and points to the
  same cause: no Pakistani training data.
- The counting (±15%) and severity (≥70%) targets are not met on this drive under any
  version of the AI reference; and because the reference is AI-made, the result is
  supporting evidence only, not a human-verified measurement.
- Where the AI and the human reviewer overlap (3 defects), they agree on location and class
  every time and on severity 2 of 3 times, which gives some confidence in the AI list.

## 15. Settings test and defect merging (Islamabad 7Awv, all 1,000 frames)

**Defect merging** (`--merge-gap-s 3`, `roadscan/pipeline/defect_merge.py`): defects that follow
each other within 3 s are joined (crack classes together, potholes only with potholes). Applied
to the earlier runs, it removes every double count without losing a found section:
conf 0.25 3 → 2 defects, conf 0.15 8 → 6; damaged sections found unchanged (2/11 and 3/11);
extra defects in an already-found section 1 → 0 and 2 → 0.

**Settings grid.** Five settings were fixed before running and all are reported. All use
merging, the sparse tracker, `--no-enhance`, the approximate calibration, a T4 GPU. Scored
against the 11 confidently damaged sections of the AI-generated reference (§14) and
Abdullah's three human-checked defects (§13). Files: `docs/results/eval/settings_test/`.

| Run | Model | Input | Dashboard cut | Conf | Defects | On damage | Sections found | Human check matched | FPS |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| A baseline | YOLO11s | 640 | no | 0.25 | 2 | 2 | 2/11 | 2/3 | 55.4 |
| B | YOLO11s | 1280 | no | 0.25 | 2 | 2 | 2/11 | 1/3 | 46.2 |
| C | YOLO11s | 1280 | 0.66 | 0.25 | 1 | 1 | 1/11 | 1/3 | 63.2 |
| D | UK run 2 | 1280 | 0.66 | 0.25 | 1 | 1 | 1/11 | 1/3 | 61.0 |
| E | YOLO11s | 1280 | 0.66 | 0.15 | 5 | 4 | 5/11 (4/11 by representative frame) | 1/3 | 62.5 |

"Sections found" counts a section when any defect's seen interval overlaps it; in run E one
defect spans frames 224–289 and touches two sections, so counting only the section holding
each defect's representative frame gives 4/11. Run E also has one detection away from any
damaged section (frames 37–106) and two NOT MEASURED severities.

Conclusions:
- **No setting meets the counting target.** The best (E) finds 4–5 of 11 damaged sections,
  about twice the baseline, at the cost of one false detection.
- **Lowering the threshold is what helps** (E vs C: 1 → 5 sections). A larger input alone (B)
  finds a different section but loses another; same total.
- **Cutting off the dashboard at 0.66 hurts**: it removes the near part of the road where cracks
  are clearest (the 481 s crack, box bottom at 0.71 of frame height, is lost in C, D and E).
- The UK fine-tuned model is no better here than YOLO11s (D vs C).
- Merging leaves no double counts in any run; speed stays at 46–63 FPS.
- A follow-up chosen *after* seeing these results (1280 input, conf 0.15, no dashboard cut)
  would be reasonable to try, but it must be reported as such.

## 16. In-domain check: Bengaluru, India (Mapillary, all 1,000 photos)

**Why.** India is one of the four RDD2022 training countries, so this drive tests whether
RoadScan works when the country matches its training data, as a contrast to Islamabad.

**Drive.** Mapillary sequence `Ch4b3Rspd8Pgl6B3ehPQKA` (24 January 2018, SONY HDR-AS200V
action camera behind the windscreen, about 2 s between photos), 1,000 photos stitched at
1 photo per video second, 1280×720, CC BY-SA 4.0. Main roads in central Bengaluru. No
camera calibration, so severity is NOT MEASURED; this check covers detection and counting.

**Settings** (fixed before any Bengaluru result was seen): A = default (YOLO11s, 640, conf 0.25);
F = 1280 input, conf 0.15, no dashboard cut. Both with merging (`--merge-gap-s 3`) and the
sparse tracker. Speed on a T4: 31.3 and 29.8 FPS.

**Reference.** Claude Fable 5.2 (high effort) in a new chat, same prompt as §14 adapted to
Bengaluru and the 2 s spacing, on blind-renumbered photos (offset 5443). 38 rows, 17 without
"unsure" (D40 13, D20 11, D00 13, D10 1); 24 damaged sections (12 confident).
Files: `docs/results/eval/bengaluru/`.

| Run | RoadScan defects | Matched (class-aware) | Damaged sections found (confident / all) | Detections on damage |
|---|---:|---:|---|---:|
| A default | 1 (D40, frames 971–972) | 0 | 0/12 / 0/24 | 0 of 1 |
| F 1280, conf 0.15 | 1 (D20, frames 532–569) | 1 | 2/12 / 3/24 (one long defect touching neighbouring sections) | 1 of 1 |

Conclusions:
- **RoadScan also misses most damage on this in-domain drive** (0–2 of 12 damaged sections),
  so the low recall on Islamabad (§14–15) is **not only a country gap**.
- The common factor is the **footage**: wide-angle cameras behind a windscreen (bonnet and glass
  in view), photos 1–2 s apart, cracks small and far ahead in the frame. RDD2022 images are
  closer, road-focused smartphone shots. A camera/footage domain gap is therefore at least as
  important as the country gap.
- Consequence for future work: label frames **from the same kind of camera footage** the system
  will be used on (ideally the team's own dashcam), not only more Pakistani images.
- The reference is AI-generated (21 of 38 rows "unsure"); treat this as supporting evidence.

## 17. Tracking fix, preprocessing default and Brazilian highway test (17 December 2026)

### What was wrong

1. **Two sets of track IDs.** When ByteTrack has no active track in a frame, Ultralytics returns
   the raw boxes without IDs. RoadScan passed these to its own fallback tracker, which also counts
   1, 2, 3 ..., so they were added to ByteTrack's track 1, 2, 3 ... The fallback tracker also did
   not age on frames without detections, so boxes minutes apart could be joined.
2. **ByteTrack's own confidence limit.** `new_track_thresh` stayed at 0.25 whatever `--conf` was.
   With `--conf 0.15`, boxes between 0.15 and 0.25 never became ByteTrack tracks; they only
   appeared through problem 1.
3. **`fuse_score: true`.** ByteTrack then matches on IoU × confidence and needs 0.3 to accept the
   second sighting of a new track. A defect at confidence 0.29 cannot reach that even when the boxes
   overlap perfectly, so a pothole seen steadily for 30 frames was never counted.

The fix: one set of IDs, tracker thresholds that follow `detector.conf`, matching on IoU alone
(`config/bytetrack_roadscan.yaml`), and weak boxes (down to 0.1) that may continue a track but never
start one. `tests/test_bytetrack_integration.py` covers each case with the real ByteTrack.

### Which earlier results are affected

A defect whose highest confidence is at or below 0.25 but which spans many frames with few detections is
the sign of problem 1. It appears in 10 of the 14 defects in the three conf 0.15 result files: 5 of 8 in the
Islamabad run (for example #1: frames 29–189, 3 detections), 4 of 5 in run E of §15, and the only
one in run F of §16. The statement in §15 that a lower threshold finds more damaged sections
(1 → 5) therefore rests mostly on unreliable defects. The conf 0.25 files show no such defects.
The re-run is in section 18.

### Test data

*Cracks and Potholes in Road Images Dataset* (Passos et al., MIT License): photos from a survey
vehicle on Brazilian highways, with hand-made pothole masks. Never used for training. The first 735 of
2,235 photos (by name) were used, with 484 potholes of at least 100 px. `prepare_br_highways.py --limit 735`.

### Pothole detection on single photos (`training/evaluate.py`, D40, conf 0.25)

| Model | Input | CLAHE + bilateral | Precision | Recall | F1 | AP50 |
|---|---:|---|---:|---:|---:|---:|
| YOLO11s | 640 | off | 0.603 | 0.188 | 0.287 | 0.250 |
| YOLO11s | 640 | **on** (old default) | 0.470 | 0.147 | 0.224 | 0.164 |
| YOLO11s | 1024 | off | 0.569 | 0.273 | 0.369 | **0.313** |
| UK run 2 | 640 | off | 0.538 | 0.202 | 0.294 | 0.227 |

- Preprocessing lowers every figure, so it is now **off by default** (`--enhance` turns it on).
- A 1024 px input finds more potholes (recall 0.19 → 0.27) at about 2.3 times the time per image on a
  CPU. The default stays 640, because §15 found no gain from 1280 on Islamabad and cracks were not scored here.
- AP50 0.250 against 0.524 on RDD2022 is another domain gap, close to the UK photos (0.285).

### Counting on simulated drives (`training/evaluate_simulated_drive.py`)

Every photo with a large enough pothole (197 photos, 327 potholes) is turned into a 14-frame clip by
zooming forward. Same weights, 640 px input, five-frame rule.

| Code | CLAHE + bilateral | Conf | Counted | On a labelled pothole | Counted twice | Potholes found | Precision |
|---|---|---:|---:|---:|---:|---:|---:|
| v1.0 | on (old default) | 0.25 | 39 | 33 | 0 | 33 (10%) | 0.85 |
| v1.0 | off | 0.25 | 35 | 30 | 0 | 30 (9%) | 0.86 |
| fixed | on | 0.25 | 90 | 71 | 3 | 68 (21%) | 0.79 |
| **fixed** | **off (new default)** | 0.25 | 99 | 85 | 0 | **85 (26%)** | 0.86 |
| v1.0 | off | 0.15 | 39 | 32 | 1 | 31 (9%) | 0.82 |
| fixed | off | 0.15 | 131 | 103 | 6 | 97 (30%) | 0.79 |

- The tracking fix gives nearly all of the gain (30 → 85 potholes). Lowering the threshold now
  has an effect; before, it had almost none (30 → 31).
- **Limits.** The clips have no motion blur, no change of viewpoint and no occlusion, so this compares
  settings and is not an accuracy figure for real video. 74% of the potholes are still missed: that is the
  detector's recall, which only better training data can raise.
- Matching on IoU alone also makes it easier to join two large damaged patches that overlap in
  consecutive frames. This is most likely on sparse photo sequences; no such case was seen in the re-run (§18).

## 18. Islamabad and Bengaluru re-run with the fixed tracking (17 December 2026, Colab T4)

Same videos, weights and options as Cells 12, 14 and 15b; only the code changed (commit `d3f73af`).
Scored with `training/evaluate_sections.py` against the same AI-generated references (§14, §16).
Files: `docs/results/eval/rerun_tracking_fix/`.

**Islamabad 7Awv, 11 confidently damaged sections**

| Run | Sections found, before | Sections found, **now** | Defects on damage, now |
|---|---:|---:|---:|
| 640, conf 0.25 (Cell 12) | 2 | **3** | 5 of 5 |
| 640, conf 0.15 (Cell 12) | 3 * | **5** | 8 of 8 |
| A: 640, merged | 2 | **3** | 3 of 3 |
| B: 1280, merged | 2 | **3** | 4 of 4 |
| C: 1280, dashboard cut, merged | 1 | **2** | 2 of 2 |
| D: UK run 2, 1280, dashboard cut, merged | 1 | **2** | 2 of 2 |
| E: as C, conf 0.15 | 5 * | **2** | 2 of 2 |

\* contained falsely joined defects (§17).

**Bengaluru Ch4b3, 12 confidently damaged sections:** A 0 → 0, F 2 * → **0**. Both runs now report
one defect, a pothole at frames 971–972, which is not in the reference.

**Against Abdullah's three checked defects (§13, 4 s tolerance):** conf 0.25 still matches 2 of 3. Conf 0.15
now matches **3 of 3**, including the crack at 756 s that the earlier Cell 12 runs missed, with one
duplicate (the 613 s patch is counted twice without merging).

Conclusions:
- Every conf 0.25 setting on Islamabad finds one more section than before.
- No defect is joined across distant frames any more: the longest one spans 18 s (frames 602–620).
- **§15's main conclusion is withdrawn.** Its best setting (E, 4–5 of 11) owed that to falsely joined
  defects. A lower threshold does help at 640 px without the dashboard cut (3 → 5), but not in E.
- Cutting off the dashboard still hurts, as §15 found.
- Bengaluru is worse than reported (0 of 12), which strengthens the conclusion of §16 that the
  camera footage is the main gap.
- **Limits.** The references are AI-generated, and the damaged sections cover more than a quarter of the
  drive, so "on damage" is a lenient test. The human check has only three defects. The counting target
  (±15%) is still not met.
