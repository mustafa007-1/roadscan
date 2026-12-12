# Model weights

Weights are **not** stored in Git (too large); `*.pt` files are git-ignored.

| File | What it is | How to get it |
|---|---|---|
| `weights/pretrained/yolo11n.pt`, `yolo11s.pt` | COCO-pretrained YOLO11 starting points. They do **not** know any road-damage class. | Downloaded once, automatically, by `training/train_yolo.py` |
| `weights/roadscan_yolo11n.pt`, `weights/roadscan_yolo11s.pt` | RoadScan models fine-tuned on RDD2022 (D00, D10, D20, D40) | `training/train_yolo.py ... --copy-to weights/roadscan_yolo11s.pt`, or copy `runs/train/<run>/weights/best.pt` here |
| `weights/roadscan_yolo11s_local.pt` | the same model after fine-tuning on the Islamabad routes | `training/train_yolo.py --model weights/roadscan_yolo11s.pt --data data/local_islamabad/yolo/local_finetune.yaml ...` |

The app and `python -m roadscan analyze` use `detector.weights` from `config/settings.yaml`
(default `weights/roadscan_yolo11s.pt`). Check a file with:

```bash
python -m roadscan check-model weights/roadscan_yolo11s.pt
```

A COCO-pretrained file is reported as `wrong classes` and is refused: RoadScan never
substitutes generic detections for road damage.

## Trained models (included)

The two trained models are committed in this folder, so a clone is ready to run:

| File | Model | SHA-256 |
|---|---|---|
| `roadscan_yolo11s.pt` | YOLO11s trained on RDD2022 (main model; F1 0.604, mAP50 0.596). Default for the app and `analyze` | `ceac220c89e8ef56c3c30065e2cab41ec60eb6000a94d8f01f0f61167b84e859` |
| `roadscan_yolo11s_uk2.pt` | the same model fine-tuned on UK potholes (run 2); domain-adaptation experiment | `783ad7da5e78a82ba64cc1bb67a51e0341ce21beb09d803eb684c0595c09bc76` |

```bash
python -m roadscan check-model weights/roadscan_yolo11s.pt
```

Single-file download without cloning: `https://github.com/mustafa007-1/roadscan/raw/main/weights/roadscan_yolo11s.pt`

Licences: the models were trained with Ultralytics YOLO11 (AGPL-3.0) on RDD2022 (CC BY-SA 4.0);
the UK model also on the UK potholes dataset (CC BY 4.0).
