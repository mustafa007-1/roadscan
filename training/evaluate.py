"""Evaluate a detector on a held-out split with one shared metric implementation.

YOLO11 and the Faster R-CNN baseline are scored by the same code on the same images:
precision, recall, F1 (at --conf, IoU 0.5), mAP@0.5, mAP@0.5:0.95, per-class AP,
inference speed (images/s, after warm-up), model size, parameters and peak GPU memory.

    # RDD2022 validation split (held out from training)
    python training/evaluate.py --weights runs/train/rdd_y11s/weights/best.pt \
        --data data/processed/rdd2022_yolo/rdd2022.yaml --split val --name rdd_y11s

    # Faster R-CNN baseline on the same split
    python training/evaluate.py --type frcnn --weights runs/frcnn/frcnn_mbv3/best.pt \
        --data data/processed/rdd2022_yolo/rdd2022.yaml --split val --name frcnn_mbv3

    # domain gap: the same RDD2022 model on unseen Islamabad test routes
    python training/evaluate.py --weights runs/train/rdd_y11s/weights/best.pt \
        --data data/local_islamabad/yolo/local_test.yaml --split test --name y11s_rdd_on_local

Never evaluate on the data a model was trained on and report it as test performance.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from roadscan.config import PROJECT_ROOT
from roadscan.datasets.yolo import label_path_for, load_data_yaml, read_yolo_labels, split_images, yolo_to_xyxy
from roadscan.evaluation.detection_metrics import ImageGT, ImagePred, evaluate_detections

WARMUP = 5


def _count_params(model) -> int | None:
    try:
        return int(sum(p.numel() for p in model.parameters()))
    except Exception:  # noqa: BLE001
        return None


def yolo_predictor(weights: str, imgsz: int, device: str | None):
    from ultralytics import YOLO

    from roadscan.models.detector import resolve_class_mapping

    model = YOLO(weights)
    mapping, unmapped = resolve_class_mapping({int(k): v for k, v in model.names.items()})
    if len(mapping) != 4:
        shown = list(model.names.values())[:6]
        raise SystemExit(f"{weights} does not predict D00/D10/D20/D40 (its classes start {shown}). "
                         "Refusing to evaluate a model that was not trained for road damage.")
    lookup = {mid: ["D00", "D10", "D20", "D40"].index(code) for mid, code in mapping.items()}

    def predict(img):
        r = model.predict(img, conf=0.001, iou=0.6, imgsz=imgsz, device=device, verbose=False, max_det=300)[0]
        b = r.boxes
        cls = np.array([lookup.get(int(c), -1) for c in b.cls.cpu().numpy()])
        keep = cls >= 0
        return b.xyxy.cpu().numpy()[keep], b.conf.cpu().numpy()[keep], cls[keep]

    return predict, _count_params(model.model), model


def frcnn_predictor(weights: str, device: str | None):
    from roadscan.models.faster_rcnn import FasterRCNNDetector

    det = FasterRCNNDetector(weights, conf=0.001, device=device)

    def predict(img):
        return det.predict_raw(img, conf=0.001)

    return predict, _count_params(det.model), det


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--type", choices=["yolo", "frcnn"], default="yolo")
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold for precision/recall/F1")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default=None)
    p.add_argument("--enhance", action="store_true",
                   help="apply the CLAHE + bilateral preprocessing first, to measure its effect (speed then includes it)")
    p.add_argument("--max-images", type=int, default=0)
    p.add_argument("--name", default=None)
    p.add_argument("--out-dir", default=str(PROJECT_ROOT / "runs" / "eval"))
    args = p.parse_args()

    if args.split == "train":
        print("WARNING: evaluating on the TRAINING split - these numbers are not test performance.")
    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"Weights not found: {weights}. Nothing to evaluate (no results will be fabricated).")
    data = load_data_yaml(args.data)
    images = split_images(data, args.split)
    if args.max_images:
        images = images[: args.max_images]
    if not images:
        raise SystemExit(f"No images in split '{args.split}' of {args.data}")

    if args.type == "yolo":
        predict, n_params, _ = yolo_predictor(str(weights), args.imgsz, args.device)
    else:
        predict, n_params, _ = frcnn_predictor(str(weights), args.device)

    if args.enhance:
        from roadscan.config import load_config
        from roadscan.pipeline.preprocessing import Preprocessor

        raw_predict, preprocessor = predict, Preprocessor(load_config().preprocess)

        def predict(img):
            return raw_predict(preprocessor.enhance(img))

    try:
        import torch

        cuda = torch.cuda.is_available() and args.device != "cpu"
        if cuda:
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        cuda = False

    gts, preds, times, unreadable = {}, {}, [], []
    for i, path in enumerate(images):
        img = cv2.imread(str(path))
        if img is None:
            unreadable.append(str(path))
            continue
        h, w = img.shape[:2]
        labels = read_yolo_labels(label_path_for(path))
        gts[str(path)] = ImageGT(yolo_to_xyxy(labels, w, h), labels[:, 0].astype(int) if len(labels) else np.zeros(0, int))
        t0 = time.perf_counter()
        boxes, scores, classes = predict(img)
        if cuda:
            torch.cuda.synchronize()
        if i >= WARMUP:
            times.append(time.perf_counter() - t0)
        preds[str(path)] = ImagePred(np.asarray(boxes).reshape(-1, 4), np.asarray(scores), np.asarray(classes).astype(int))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(images)} images")

    metrics = evaluate_detections(gts, preds, conf=args.conf)
    device_name = "cpu"
    if cuda:
        device_name = torch.cuda.get_device_name(0)
    result = {
        "name": args.name or weights.parent.parent.name,
        "model_type": args.type,
        "weights": str(weights),
        "data": str(Path(args.data).resolve()),
        "split": args.split,
        "imgsz": args.imgsz,
        "enhanced": args.enhance,
        "evaluated": datetime.now().isoformat(timespec="seconds"),
        "images_evaluated": len(gts),
        "unreadable_images": unreadable,
        "metrics": metrics,
        "speed": {
            "device": device_name,
            "mean_ms_per_image": round(1000 * float(np.mean(times)), 2) if times else None,
            "fps": round(1.0 / float(np.mean(times)), 2) if times else None,
            "note": f"end-to-end predict() time per image incl. pre/post-processing, first {WARMUP} images excluded",
        },
        "model_size_mb": round(weights.stat().st_size / 1e6, 2),
        "parameters": n_params,
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1) if cuda else None,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{result['name']}_{args.split}.json"
    out.write_text(json.dumps(result, indent=2))
    m = metrics
    print(json.dumps({"precision": m["at_conf"]["precision"], "recall": m["at_conf"]["recall"], "f1": m["at_conf"]["f1"],
                      "map50": m["map50"], "map50_95": m["map50_95"], "ap50_per_class": m["ap50_per_class"],
                      "fps": result["speed"]["fps"], "model_size_mb": result["model_size_mb"]}, indent=2))
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
