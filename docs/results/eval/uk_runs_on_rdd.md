| Model | Precision | Recall | F1 | mAP50 | mAP50-95 | FPS (device) | Size MB | Params M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rdd_y11s | 0.652 | 0.563 | 0.604 | 0.596 | 0.288 | 80.7 (Tesla T4) | 19.2 | 9.43 |
| uk_ft_on_rdd | 0.610 | 0.570 | 0.589 | 0.574 | 0.265 | 79.4 (Tesla T4) | 19.1 | 9.43 |
| uk_ft2_on_rdd | 0.612 | 0.560 | 0.585 | 0.566 | 0.265 | 78.5 (Tesla T4) | 19.1 | 9.43 |

| Model | AP50 D00 | AP50 D10 | AP50 D20 | AP50 D40 |
|---|---:|---:|---:|---:|
| rdd_y11s | 0.613 | 0.583 | 0.666 | 0.524 |
| uk_ft_on_rdd | 0.607 | 0.563 | 0.630 | 0.494 |
| uk_ft2_on_rdd | 0.593 | 0.567 | 0.635 | 0.467 |

Proposal targets (not guaranteed): mAP50 >= 0.5, F1 >= 0.6.
- rdd_y11s: mAP50 meets target; F1 meets target.
- uk_ft_on_rdd: mAP50 meets target; F1 does NOT meet target.
- uk_ft2_on_rdd: mAP50 meets target; F1 does NOT meet target.
