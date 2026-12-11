"""Train or fine-tune YOLO11 (n / s) for the four RoadScan damage classes.

COCO pretraining gives general visual features, NOT road damage classes: COCO has
no cracks or potholes. The COCO-pretrained YOLO11 weights are only the starting
point (transfer learning); the detection head is trained on RDD2022.

    # RDD2022 training on a Colab/Kaggle GPU (weights download once to weights/pretrained/)
    python training/train_yolo.py --model yolo11n.pt --data data/processed/rdd2022_yolo/rdd2022.yaml --name rdd_y11n
    python training/train_yolo.py --model yolo11s.pt --data data/processed/rdd2022_yolo/rdd2022.yaml --name rdd_y11s

    # resume an interrupted run (Colab disconnects)
    python training/train_yolo.py --resume runs/train/rdd_y11s/weights/last.pt

    # local fine-tuning (domain adaptation) from the RDD2022 model
    python training/train_yolo.py --model runs/train/rdd_y11s/weights/best.pt \
        --data data/local_islamabad/yolo/local_finetune.yaml --name local_ft_y11s --epochs 60 --lr0 0.002 --freeze 10

Each run saves best.pt / last.pt, args.yaml, results.csv, results.png, the confusion
matrix and PR curves (Ultralytics), plus training_summary.json written by this script.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401

from roadscan.config import PROJECT_ROOT
from roadscan.datasets.yolo import load_data_yaml

PRETRAINED_DIR = PROJECT_ROOT / "weights" / "pretrained"
KNOWN_PRETRAINED = {"yolo11n.pt", "yolo11s.pt", "yolo11m.pt"}


def resolve_model(name: str) -> str:
    """COCO checkpoints are downloaded once into weights/pretrained/ and reused afterwards."""
    if Path(name).exists():
        return name
    if name in KNOWN_PRETRAINED:
        target = PRETRAINED_DIR / name
        if not target.exists():
            from ultralytics.utils.downloads import attempt_download_asset

            PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)
            print(f"Downloading COCO-pretrained {name} once to {target} ...")
            attempt_download_asset(str(target))
        return str(target)
    raise SystemExit(f"Model '{name}' not found (expected a .pt path or one of {sorted(KNOWN_PRETRAINED)})")


def has_cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def best_epoch_metrics(results_csv: Path) -> dict:
    if not results_csv.exists():
        return {}
    with open(results_csv) as fh:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(fh)]
    if not rows:
        return {}
    key = "metrics/mAP50-95(B)"
    best = max(rows, key=lambda r: float(r.get(key, 0) or 0))
    pick = {"epoch": "epoch", "precision": "metrics/precision(B)", "recall": "metrics/recall(B)",
            "mAP50": "metrics/mAP50(B)", "mAP50_95": "metrics/mAP50-95(B)"}
    out = {k: float(best[v]) for k, v in pick.items() if v in best and best[v] != ""}
    if out.get("precision") is not None and out.get("recall") is not None:
        p, r = out["precision"], out["recall"]
        out["f1"] = 2 * p * r / (p + r) if p + r else 0.0
    out["epochs_completed"] = len(rows)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="yolo11n.pt", help="yolo11n.pt | yolo11s.pt | path/to/checkpoint.pt")
    p.add_argument("--data", help="dataset YAML (classes must be D00, D10, D20, D40)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=16, help="-1 = auto batch size for the available GPU memory")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--patience", type=int, default=20, help="early stopping: epochs without improvement")
    p.add_argument("--device", default=None, help="0, 0,1, cpu ... (default: auto)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--project", default=str(PROJECT_ROOT / "runs" / "train"))
    p.add_argument("--name", default=None)
    p.add_argument("--resume", help="path to last.pt of an interrupted run")
    p.add_argument("--lr0", type=float, default=0.01)
    p.add_argument("--optimizer", default="auto",
                   help="auto | SGD | AdamW ... ('auto' lets Ultralytics choose and IGNORES --lr0; use SGD for fine-tuning)")
    p.add_argument("--warmup-epochs", type=float, default=3.0, help="LR warm-up epochs (0 for fine-tuning a trained model)")
    p.add_argument("--freeze", type=int, default=0, help="freeze the first N layers (useful for small local fine-tuning)")
    p.add_argument("--fraction", type=float, default=1.0, help="train on a fraction of the images (quick experiments)")
    p.add_argument("--cache", choices=["ram", "disk", "none"], default="none")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-period", type=int, default=-1, help="also save a checkpoint every N epochs")
    p.add_argument("--copy-to", help="copy best.pt here when done (e.g. weights/roadscan_yolo11s.pt)")
    p.add_argument("--allow-cpu", action="store_true", help="permit CPU training (very slow; for smoke tests only)")
    args = p.parse_args()

    from ultralytics import YOLO

    if not has_cuda() and not args.allow_cpu and (args.device in (None, "cpu")):
        print("No CUDA GPU found. Training YOLO11 on RDD2022 on a CPU would take days.\n"
              "Use Google Colab or Kaggle (GPU runtime) - see notebooks/RoadScan_Colab_Training.ipynb - "
              "or pass --allow-cpu for a tiny smoke test.", file=sys.stderr)
        return 2

    if args.resume:
        last = Path(args.resume)
        if not last.exists():
            raise SystemExit(f"Checkpoint to resume not found: {last}")
        print(f"Resuming from {last}")
        model = YOLO(str(last))
        model.train(resume=True)
        run_dir = last.parent.parent
    else:
        if not args.data:
            raise SystemExit("--data is required (unless --resume)")
        data = load_data_yaml(args.data)  # refuses YAMLs whose classes are not D00/D10/D20/D40
        model_path = resolve_model(args.model)
        model = YOLO(model_path)
        start_names = list(model.names.values())
        if start_names[:4] != list(data["names"].values()):
            print(f"Starting weights predict {len(start_names)} classes ({start_names[:5]}...). The detection head "
                  "will be re-initialised for D00, D10, D20, D40 and trained on this data (transfer learning).")
        name = args.name or f"{Path(args.model).stem}_{datetime.now():%Y%m%d_%H%M}"
        try:
            model.train(
                data=str(Path(args.data).resolve()), epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
                patience=args.patience, device=args.device, workers=args.workers, project=args.project, name=name,
                lr0=args.lr0, freeze=args.freeze or None, fraction=args.fraction, seed=args.seed,
                cache=False if args.cache == "none" else args.cache, save_period=args.save_period,
                pretrained=True, plots=True, exist_ok=False,
                optimizer=args.optimizer, warmup_epochs=args.warmup_epochs,
            )
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                raise SystemExit("GPU out of memory: retry with a smaller --batch (e.g. 8) or --batch -1 (auto), "
                                 "or --imgsz 512.") from exc
            raise
        run_dir = Path(model.trainer.save_dir)

    best = run_dir / "weights" / "best.pt"
    summary = {
        "run_dir": str(run_dir),
        "best_weights": str(best) if best.exists() else None,
        "last_weights": str(run_dir / "weights" / "last.pt"),
        "args": vars(args),
        "best_epoch_val_metrics": best_epoch_metrics(run_dir / "results.csv"),
        "note": "Validation metrics on the held-out split during training. Report test metrics with training/evaluate.py.",
        "plots": sorted(str(p.name) for p in run_dir.glob("*.png")),
        "finished": datetime.now().isoformat(timespec="seconds"),
    }
    (run_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
    if args.copy_to and best.exists():
        Path(args.copy_to).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, args.copy_to)
        summary["copied_to"] = args.copy_to
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
