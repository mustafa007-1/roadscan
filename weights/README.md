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

To share trained weights within the team, use Google Drive or a GitHub *Release*
attachment instead of committing them.
