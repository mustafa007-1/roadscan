# Results files

Copies of the evaluation outputs produced in Google Colab (Tesla T4), so the numbers and
figures behind [../RESULTS_LOG.md](../RESULTS_LOG.md) are available without the team Drive.
Absolute paths inside the files (`/content/...`) are the Colab paths at the time of the run.

## eval/ — `training/evaluate.py` and comparison outputs

| File | What |
|---|---|
| `rdd_y11n_val.json`, `rdd_y11s_val.json`, `frcnn_mbv3_val.json` | the three models on RDD2022 validation (3,877 images) |
| `model_comparison.{json,md}` | three-model comparison on RDD2022 |
| `y11s_on_uk_val.json`, `uk_ft_on_uk_val.json`, `uk_ft2_on_uk_val.json` | YOLO11s and both UK fine-tuned models on 142 held-out UK photos |
| `uk_ft_on_rdd_val.json`, `uk_ft2_on_rdd_val.json` | the UK fine-tuned models back on RDD2022 (forgetting check) |
| `uk_runs_on_rdd.{json,md}`, `uk_runs_on_uk.{json,md}` | comparisons of the three models on each test set |
| `uk_domain_gap.{json,md}` | YOLO11s vs UK run 2 on the UK photos (regenerated from the JSONs above) |
| `y11s_on_pk_val.json`, `uk_ft_on_pk_val.json`, `uk_ft2_on_pk_val.json`, `pk_potholes_comparison.{json,md}` | the three models on 1,136 Pakistani pothole images (Zenodo 13832363) |
| `br_highways/y11s_*.json`, `br_highways/uk_ft2_640.json` | YOLO11s and UK run 2 on 735 Brazilian highway photos. Only potholes are labelled, so use the D40 figures |
| `br_highways/simulated_drive.json` | counting before and after the tracking fix (`training/evaluate_simulated_drive.py`) |
| `rerun_tracking_fix/` | Islamabad and Bengaluru drives re-run after the tracking fix (RESULTS_LOG §18). It replaces `settings_test/` and the `bengaluru/` run files, which are kept for comparison |

## figures/

`model_comparison.png`, `uk_runs_on_rdd.png`, `uk_runs_on_uk.png`, `uk_domain_gap.png`,
`pk_potholes_comparison.png` — bar charts of the comparisons above.

## training/rdd_y11s/ — the main model's training run (Ultralytics)

`results.csv` (all 100 epochs), `results.png` (loss and metric curves), `BoxPR_curve.png`
(precision–recall per class, best epoch 83), `confusion_matrix_normalized.png`, and
`args.yaml` (the settings actually used: YOLO11s, batch 34, 100 epochs, close_mosaic 10).
