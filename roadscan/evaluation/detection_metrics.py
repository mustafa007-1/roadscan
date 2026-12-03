"""Model-independent detection metrics, so YOLO11 and Faster R-CNN are scored identically.

* **AP** per class: area under the all-point interpolated precision-recall curve
  (Pascal VOC 2010+ / COCO-style), at a given IoU threshold.
* **mAP@0.5** and **mAP@0.5:0.95** (mean over IoU 0.50, 0.55, ..., 0.95).
* **Precision / Recall / F1** at a fixed confidence threshold and IoU 0.5, pooled over
  all classes (micro-average) - the F1 used by the CRDDC road damage benchmark -
  plus the confidence threshold that maximises F1 on this data (reported separately,
  never silently used to inflate the fixed-threshold result).

A prediction matches a ground-truth box of the same class with IoU >= threshold;
each ground-truth box can be matched once (greedy by descending confidence).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from roadscan.classes import CLASS_CODES
from roadscan.utils.helpers import iou_matrix

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)


@dataclass
class ImageGT:
    boxes: np.ndarray    # (N,4) xyxy pixels
    classes: np.ndarray  # (N,)


@dataclass
class ImagePred:
    boxes: np.ndarray    # (M,4)
    scores: np.ndarray   # (M,)
    classes: np.ndarray  # (M,)


def _match_class(gts: dict[str, ImageGT], preds: dict[str, ImagePred], cls: int, iou_thr: float):
    """Return (scores, tp flags, number of GT) for one class over all images."""
    scores, tps, n_gt = [], [], 0
    for key in set(gts) | set(preds):
        g = gts.get(key)
        p = preds.get(key)
        gboxes = g.boxes[g.classes == cls] if g is not None and len(g.boxes) else np.zeros((0, 4))
        n_gt += len(gboxes)
        if p is None or len(p.boxes) == 0:
            continue
        mask = p.classes == cls
        pboxes, pscores = p.boxes[mask], p.scores[mask]
        if len(pboxes) == 0:
            continue
        order = np.argsort(-pscores)
        pboxes, pscores = pboxes[order], pscores[order]
        ious = iou_matrix(pboxes, gboxes)
        taken = np.zeros(len(gboxes), dtype=bool)
        for i in range(len(pboxes)):
            hit = False
            if len(gboxes):
                cand = np.where(~taken, ious[i], -1.0)
                j = int(np.argmax(cand))
                if cand[j] >= iou_thr:
                    taken[j], hit = True, True
            scores.append(float(pscores[i]))
            tps.append(hit)
    return np.array(scores), np.array(tps, dtype=bool), n_gt


def average_precision(scores: np.ndarray, tps: np.ndarray, n_gt: int) -> float | None:
    if n_gt == 0:
        return None  # class absent from the evaluation set: excluded from the mean
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")
    tp = np.cumsum(tps[order])
    fp = np.cumsum(~tps[order])
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1e-12)
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[1.0], precision, [0.0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def precision_recall_f1(gts, preds, num_classes: int, conf: float, iou_thr: float = 0.5) -> dict:
    tp = fp = n_gt = 0
    per_class = {}
    for c in range(num_classes):
        s, t, g = _match_class(gts, preds, c, iou_thr)
        keep = s >= conf
        ctp, cfp = int(t[keep].sum()), int((~t[keep]).sum())
        tp, fp, n_gt = tp + ctp, fp + cfp, n_gt + g
        p = ctp / (ctp + cfp) if ctp + cfp else 0.0
        r = ctp / g if g else 0.0
        per_class[CLASS_CODES[c]] = {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
                                     "tp": ctp, "fp": cfp, "fn": g - ctp, "gt": g}
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / n_gt if n_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": n_gt - tp,
            "gt": n_gt, "conf": conf, "iou": iou_thr, "per_class": per_class}


def evaluate_detections(gts: dict[str, ImageGT], preds: dict[str, ImagePred], conf: float = 0.25,
                        num_classes: int = len(CLASS_CODES)) -> dict:
    ap = {}
    for thr in IOU_THRESHOLDS:
        ap[float(thr)] = {}
        for c in range(num_classes):
            s, t, g = _match_class(gts, preds, c, float(thr))
            ap[float(thr)][CLASS_CODES[c]] = average_precision(s, t, g)
    ap50 = ap[0.5]
    present = [c for c in CLASS_CODES[:num_classes] if ap50[c] is not None]
    map50 = float(np.mean([ap50[c] for c in present])) if present else None
    map5095 = float(np.mean([np.mean([ap[t][c] for t in ap]) for c in present])) if present else None
    fixed = precision_recall_f1(gts, preds, num_classes, conf)
    best = max((precision_recall_f1(gts, preds, num_classes, float(th)) for th in np.arange(0.05, 0.96, 0.05)),
               key=lambda d: d["f1"])
    return {
        "images": len(set(gts) | set(preds)),
        "map50": map50,
        "map50_95": map5095,
        "ap50_per_class": ap50,
        "ap50_95_per_class": {c: (float(np.mean([ap[t][c] for t in ap])) if ap50[c] is not None else None) for c in CLASS_CODES[:num_classes]},
        "at_conf": fixed,
        "best_f1": {"f1": best["f1"], "conf": round(best["conf"], 2), "precision": best["precision"], "recall": best["recall"]},
        "classes_without_ground_truth": [c for c in CLASS_CODES[:num_classes] if ap50[c] is None],
    }
