"""Train the Torchvision Faster R-CNN comparison baseline on a subset of RDD2022.

COCO-pretrained backbone + detector, with the box head replaced for 4 classes +
background. Kept deliberately simple: it is a baseline, not the primary model.

    python training/train_faster_rcnn.py --data data/processed/rdd2022_yolo/rdd2022.yaml \
        --subset 3000 --epochs 12 --backbone mobilenet_v3 --name frcnn_mbv3

    # resume
    python training/train_faster_rcnn.py --data ... --resume runs/frcnn/frcnn_mbv3/last.pt

Evaluate it on the same held-out split as YOLO11 with training/evaluate.py --type frcnn.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from roadscan.classes import CLASS_CODES
from roadscan.config import PROJECT_ROOT
from roadscan.datasets.yolo import label_path_for, load_data_yaml, read_yolo_labels, split_images, yolo_to_xyxy
from roadscan.evaluation.detection_metrics import ImageGT, ImagePred, evaluate_detections
from roadscan.models.faster_rcnn import BACKBONES, build_model


class YoloDataset:
    def __init__(self, images: list[Path], train: bool):
        self.images = images
        self.train = train

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        import torch

        path = self.images[i]
        img = cv2.imread(str(path))
        if img is None:
            raise RuntimeError(f"Unreadable image {path}")
        h, w = img.shape[:2]
        labels = read_yolo_labels(label_path_for(path))
        boxes = yolo_to_xyxy(labels, w, h)
        cls = labels[:, 0].astype(int) + 1 if len(labels) else np.zeros((0,), int)
        if self.train and random.random() < 0.5:  # horizontal flip
            img = img[:, ::-1]
            if len(boxes):
                boxes = boxes.copy()
                boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
        tensor = torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1])).permute(2, 0, 1).float() / 255.0
        target = {"boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                  "labels": torch.as_tensor(cls, dtype=torch.int64)}
        return tensor, target, str(path)


def collate(batch):
    return tuple(zip(*batch))


def evaluate(model, loader, device) -> dict:
    import torch

    model.eval()
    gts, preds = {}, {}
    with torch.inference_mode():
        for images, targets, paths in loader:
            outputs = model([im.to(device) for im in images])
            for out, tgt, key in zip(outputs, targets, paths):
                gts[key] = ImageGT(tgt["boxes"].numpy(), tgt["labels"].numpy() - 1)
                preds[key] = ImagePred(out["boxes"].cpu().numpy(), out["scores"].cpu().numpy(), out["labels"].cpu().numpy() - 1)
    return evaluate_detections(gts, preds, conf=0.25)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--subset", type=int, default=3000, help="number of training images (0 = all)")
    p.add_argument("--val-subset", type=int, default=800, help="validation images evaluated each epoch (0 = all)")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--backbone", choices=BACKBONES, default="mobilenet_v3")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default=None)
    p.add_argument("--name", default="frcnn")
    p.add_argument("--project", default=str(PROJECT_ROOT / "runs" / "frcnn"))
    p.add_argument("--resume")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--no-pretrained", action="store_true",
                   help="random initialisation (only for offline smoke tests; real baselines use COCO weights)")
    args = p.parse_args()

    import torch
    from torch.utils.data import DataLoader

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu" and not args.allow_cpu:
        print("No GPU: Faster R-CNN training on CPU is impractically slow. Use Colab/Kaggle or --allow-cpu for a smoke test.",
              file=sys.stderr)
        return 2
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    data = load_data_yaml(args.data)
    train_imgs, val_imgs = split_images(data, "train"), split_images(data, "val")
    random.Random(args.seed).shuffle(train_imgs)
    random.Random(args.seed + 1).shuffle(val_imgs)
    if args.subset:
        train_imgs = train_imgs[: args.subset]
    if args.val_subset:
        val_imgs = val_imgs[: args.val_subset]
    if not train_imgs or not val_imgs:
        raise SystemExit("No training/validation images found from the data YAML")
    train_loader = DataLoader(YoloDataset(train_imgs, True), batch_size=args.batch, shuffle=True,
                              num_workers=args.workers, collate_fn=collate)
    val_loader = DataLoader(YoloDataset(val_imgs, False), batch_size=args.batch, num_workers=args.workers, collate_fn=collate)

    out_dir = Path(args.project) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    pretrained = not args.resume and not args.no_pretrained
    model = build_model(args.backbone, pretrained=pretrained, min_size=args.imgsz, max_size=args.imgsz).to(device)
    meta_pretrained = "COCO" if pretrained else ("resumed" if args.resume else "none (smoke test)")
    params = [q for q in model.parameters() if q.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    total_steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * s / max(1, total_steps))))
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))
    meta = {"backbone": args.backbone, "imgsz": args.imgsz, "classes": list(CLASS_CODES), "train_images": len(train_imgs),
            "val_images": len(val_imgs), "data": str(Path(args.data).resolve()), "pretrained": meta_pretrained}
    start_epoch, best_map, history = 0, -1.0, []
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch, best_map, history = ckpt["epoch"] + 1, ckpt.get("best_map50", -1.0), ckpt.get("history", [])
        print(f"Resumed at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0, losses = time.time(), []
        for step, (images, targets, _) in enumerate(train_loader):
            images = [im.to(device) for im in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.autocast(device_type="cuda", enabled=device.startswith("cuda")):
                loss = sum(model(images, targets).values())
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.detach().item())
            if step % 50 == 0:
                print(f"epoch {epoch + 1}/{args.epochs} step {step}/{len(train_loader)} loss {np.mean(losses[-50:]):.4f}")
        metrics = evaluate(model, val_loader, device)
        row = {"epoch": epoch + 1, "loss": float(np.mean(losses)), "map50": metrics["map50"], "map50_95": metrics["map50_95"],
               "f1": metrics["at_conf"]["f1"], "minutes": round((time.time() - t0) / 60, 2)}
        history.append(row)
        print(json.dumps(row))
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "epoch": epoch, "best_map50": best_map, "history": history, "meta": meta}
        torch.save(state, out_dir / "last.pt")
        if (metrics["map50"] or 0) > best_map:
            best_map = metrics["map50"] or 0
            state["best_map50"] = best_map
            torch.save({"model": model.state_dict(), "meta": meta, "epoch": epoch, "val_metrics": metrics}, out_dir / "best.pt")
    (out_dir / "training_summary.json").write_text(json.dumps({"meta": meta, "history": history, "best_val_map50": best_map,
                                                               "best": str(out_dir / "best.pt")}, indent=2))
    print(f"Done. Best validation mAP@0.5 = {best_map:.4f}. Checkpoint: {out_dir / 'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
