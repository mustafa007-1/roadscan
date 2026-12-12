| Model | Precision | Recall | F1 | mAP50 | mAP50-95 | FPS (device) | Size MB | Params M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| y11s_on_pk | 0.476 | 0.082 | 0.140 | 0.105 | 0.033 | 83.0 (Tesla T4) | 19.2 | 9.43 |
| uk_ft_on_pk | 0.520 | 0.130 | 0.207 | 0.140 | 0.041 | 83.2 (Tesla T4) | 19.1 | 9.43 |
| uk_ft2_on_pk | 0.562 | 0.151 | 0.238 | 0.178 | 0.054 | 79.7 (Tesla T4) | 19.1 | 9.43 |

| Model | AP50 D00 | AP50 D10 | AP50 D20 | AP50 D40 |
|---|---:|---:|---:|---:|
| y11s_on_pk | n/a | n/a | n/a | 0.105 |
| uk_ft_on_pk | n/a | n/a | n/a | 0.140 |
| uk_ft2_on_pk | n/a | n/a | n/a | 0.178 |

Proposal targets (not guaranteed): mAP50 >= 0.5, F1 >= 0.6.
- y11s_on_pk: mAP50 does NOT meet target; F1 does NOT meet target.
- uk_ft_on_pk: mAP50 does NOT meet target; F1 does NOT meet target.
- uk_ft2_on_pk: mAP50 does NOT meet target; F1 does NOT meet target.
