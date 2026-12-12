| Model | Precision | Recall | F1 | mAP50 | mAP50-95 | FPS (device) | Size MB | Params M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| y11s_on_uk | 0.373 | 0.294 | 0.329 | 0.285 | 0.142 | 76.7 (Tesla T4) | 19.2 | 9.43 |
| uk_ft_on_uk | 0.536 | 0.475 | 0.504 | 0.470 | 0.257 | 70.5 (Tesla T4) | 19.1 | 9.43 |
| uk_ft2_on_uk | 0.560 | 0.569 | 0.564 | 0.510 | 0.313 | 57.9 (Tesla T4) | 19.1 | 9.43 |

| Model | AP50 D00 | AP50 D10 | AP50 D20 | AP50 D40 |
|---|---:|---:|---:|---:|
| y11s_on_uk | n/a | n/a | n/a | 0.285 |
| uk_ft_on_uk | n/a | n/a | n/a | 0.470 |
| uk_ft2_on_uk | n/a | n/a | n/a | 0.510 |

Proposal targets (not guaranteed): mAP50 >= 0.5, F1 >= 0.6.
- y11s_on_uk: mAP50 does NOT meet target; F1 does NOT meet target.
- uk_ft_on_uk: mAP50 does NOT meet target; F1 does NOT meet target.
- uk_ft2_on_uk: mAP50 meets target; F1 does NOT meet target.
