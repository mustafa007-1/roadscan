| Model | Precision | Recall | F1 | mAP50 | mAP50-95 | FPS (device) | Size MB | Params M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rdd_y11n | 0.663 | 0.508 | 0.575 | 0.561 | 0.266 | 78.9 (Tesla T4) | 5.5 | 2.61 |
| rdd_y11s | 0.652 | 0.563 | 0.604 | 0.596 | 0.288 | 80.7 (Tesla T4) | 19.2 | 9.43 |
| frcnn_mbv3 | 0.308 | 0.456 | 0.368 | 0.301 | 0.116 | 42.2 (Tesla T4) | 76.1 | 18.97 |

| Model | AP50 D00 | AP50 D10 | AP50 D20 | AP50 D40 |
|---|---:|---:|---:|---:|
| rdd_y11n | 0.586 | 0.551 | 0.651 | 0.457 |
| rdd_y11s | 0.613 | 0.583 | 0.666 | 0.524 |
| frcnn_mbv3 | 0.363 | 0.226 | 0.457 | 0.157 |

Proposal targets (not guaranteed): mAP50 >= 0.5, F1 >= 0.6.
- rdd_y11n: mAP50 meets target; F1 does NOT meet target.
- rdd_y11s: mAP50 meets target; F1 meets target.
- frcnn_mbv3: mAP50 does NOT meet target; F1 does NOT meet target.
