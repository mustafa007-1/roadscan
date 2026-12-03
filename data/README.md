# Data directory conventions

Nothing in here except this file, the templates and the `.gitkeep` placeholders is committed. Datasets are large and are downloaded or recorded locally.

```
data/
├── raw/RDD2022/                 # official RDD2022, unzipped (one folder per country)
│   ├── Japan/train/images/*.jpg
│   ├── Japan/train/annotations/xmls/*.xml
│   ├── Japan/test/images/*.jpg  # no public labels - never used for training/evaluation
│   └── India/ Czech/ Norway/ United_States/ China_MotorBike/ China_Drone/
├── processed/rdd2022_yolo/      # written by training/prepare_dataset.py
│   ├── images/{train,val}/  labels/{train,val}/
│   ├── rdd2022.yaml             # Ultralytics data file (classes D00, D10, D20, D40)
│   └── dataset_report.{md,json}, class_distribution.png, samples_train.jpg
├── local_islamabad/
│   ├── videos/<route>.mp4 + <route>_gps.csv   # your recordings (one drive = one route)
│   ├── frames/                  # training/prepare_local.py extract
│   ├── export/{images,labels}/  # CVAT / Roboflow YOLO export
│   └── yolo/                    # training/prepare_local.py split -> local_finetune.yaml, local_test.yaml
├── annotations/                 # human reference CSVs for counting/severity evaluation
│   └── reference_template.csv
└── uploads/                     # files uploaded in the Streamlit app (git-ignored)
```

## GPS log format

CSV with a header (column names are case-insensitive):

| column | accepted names | notes |
|---|---|---|
| time | `timestamp`, `time`, `datetime`, `utc` | ISO-8601 (`2026-12-03T10:15:00+05:00`) or Unix seconds |
| *or* relative time | `elapsed_s`, `seconds`, `time_s` | seconds since the **video** started |
| latitude | `latitude`, `lat` | decimal degrees |
| longitude | `longitude`, `lon`, `lng` | decimal degrees |
| accuracy (optional) | `accuracy`, `accuracy_m`, `hdop` | fixes worse than `geotag.max_accuracy_m` are dropped |

GPX files from GPS-logger apps (`<trkpt lat lon><time>`) are also accepted. See `gps_log_template.csv`.

## Human reference format (evaluation)

`annotations/<video>_reference.csv`, one row per physical defect - see `reference_template.csv`:
`ref_id, damage_class (D00/D10/D20/D40), timestamp_s (when it passes the bottom of the frame), severity (LOW/MEDIUM/HIGH, optional)`.
