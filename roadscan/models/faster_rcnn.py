"""Torchvision Faster R-CNN comparison baseline (not the primary model).

COCO-pretrained Faster R-CNN with its box predictor replaced by a new head for
the four RoadScan classes plus background (5 outputs). Label ``0`` is background,
so RoadScan class ``k`` is label ``k + 1``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from roadscan.classes import CLASS_CODES
from roadscan.models.detector import Detection

NUM_CLASSES_WITH_BG = len(CLASS_CODES) + 1
BACKBONES = ("mobilenet_v3", "resnet50")


def build_model(backbone: str = "mobilenet_v3", pretrained: bool = True, min_size: int = 640, max_size: int = 640):
    import torchvision
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    # pretrained=False also disables the ImageNet backbone download (used when loading a
    # checkpoint, whose state dict replaces every weight anyway, and for offline smoke tests).
    extra = {} if pretrained else {"weights_backbone": None}
    if backbone == "resnet50":
        weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=weights, min_size=min_size, max_size=max_size, **extra)
    elif backbone == "mobilenet_v3":
        weights = torchvision.models.detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT if pretrained else None
        model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights=weights, min_size=min_size, max_size=max_size, **extra)
    else:
        raise ValueError(f"backbone must be one of {BACKBONES}")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES_WITH_BG)
    return model


def load_checkpoint(path: str | Path, device: str = "cpu"):
    import torch

    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    meta = ckpt.get("meta", {})
    if meta.get("classes") and list(meta["classes"]) != list(CLASS_CODES):
        raise ValueError(f"Checkpoint classes {meta['classes']} != RoadScan classes {list(CLASS_CODES)}")
    model = build_model(meta.get("backbone", "mobilenet_v3"), pretrained=False,
                        min_size=meta.get("imgsz", 640), max_size=meta.get("imgsz", 640))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, meta


class FasterRCNNDetector:
    """Same interface as :class:`YoloDetector` (no tracking IDs: the pipeline then uses IoU association)."""

    def __init__(self, checkpoint: str | Path, conf: float = 0.25, device: str | None = None):
        import torch

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.meta = load_checkpoint(checkpoint, self.device)
        self.conf = conf

    def reset_tracker(self) -> None:  # no internal tracker
        return None

    def predict_raw(self, image_bgr: np.ndarray, conf: float | None = None):
        import torch

        rgb = np.ascontiguousarray(image_bgr[:, :, ::-1])
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(self.device)
        with torch.inference_mode():
            out = self.model([tensor])[0]
        keep = out["scores"] >= (self.conf if conf is None else conf)
        return (out["boxes"][keep].cpu().numpy(), out["scores"][keep].cpu().numpy(),
                out["labels"][keep].cpu().numpy().astype(int) - 1)

    def detect(self, image, frame_index: int = 0, timestamp_s: float = 0.0, track: bool = False, y_offset: int = 0):
        boxes, scores, labels = self.predict_raw(image)
        return [Detection(frame_index, timestamp_s, int(c), float(s),
                          (float(b[0]), float(b[1]) + y_offset, float(b[2]), float(b[3]) + y_offset))
                for b, s, c in zip(boxes, scores, labels) if 0 <= c < len(CLASS_CODES)]
