| Metric | RDD2022 only | Fine-tuned | Change |
|---|---:|---:|---:|
| precision | 0.373 | 0.560 | +0.188 |
| recall | 0.294 | 0.569 | +0.275 |
| f1 | 0.329 | 0.564 | +0.236 |
| map50 | 0.285 | 0.510 | +0.225 |
| map50_95 | 0.142 | 0.313 | +0.171 |

| AP@0.5 per class | RDD2022 only | Fine-tuned | Change |
|---|---:|---:|---:|
| D00 | None | None | n/a |
| D10 | None | None | n/a |
| D20 | None | None | n/a |
| D40 | 0.285 | 0.510 | +0.225 |

Test images: 142 held out from fine-tuning (/content/roadscan/data/processed/uk_potholes/uk_potholes.yaml, split 'val').
