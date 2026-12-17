"""YOLO11 detector wrapper with ByteTrack tracking (Ultralytics).

Safety rules enforced here:

* Missing weights raise :class:`ModelNotFoundError` ("model not trained / not found").
* Weights whose class names are not the RoadScan classes (e.g. a COCO-pretrained
  ``yolo11n.pt``) raise :class:`ModelClassMismatchError`. Generic COCO detections are
  never substituted for road damage. A model with differently named classes can
  only be used through an explicit ``detector.class_map`` in ``config/settings.yaml``.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from roadscan.classes import CLASS_CODES, CLASS_NAMES, CODE_TO_ID
from roadscan.config import DetectorConfig, PROJECT_ROOT
from roadscan.errors import GPUMemoryError, ModelClassMismatchError, ModelNotFoundError
from roadscan.utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class Detection:
    """One detection in one frame (pixel coordinates of the processed frame)."""

    frame_index: int
    timestamp_s: float
    class_id: int
    confidence: float
    xyxy: tuple[float, float, float, float]
    track_id: int | None = None

    @property
    def class_code(self) -> str:
        return CLASS_CODES[self.class_id]

    @property
    def class_name(self) -> str:
        return CLASS_NAMES[self.class_code]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["class_code"], d["class_name"] = self.class_code, self.class_name
        return d


@dataclass
class ModelInfo:
    path: str
    exists: bool
    loadable: bool = False
    status: str = "not found"
    message: str = ""
    names: dict[int, str] = field(default_factory=dict)
    class_mapping: dict[int, str] = field(default_factory=dict)  # model class id -> RoadScan code
    unmapped: list[str] = field(default_factory=list)
    size_mb: float | None = None

    @property
    def usable(self) -> bool:
        return self.loadable and bool(self.class_mapping)


def resolve_weights(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (PROJECT_ROOT / p if not p.exists() else p)


def resolve_class_mapping(names: dict[int, str], class_map: dict[str, str] | None = None) -> tuple[dict[int, str], list[str]]:
    """Map model class ids to RoadScan codes. Exact code names map directly;
    anything else needs an explicit ``class_map`` entry, otherwise it is dropped."""
    class_map = {k.strip().lower(): v.strip().upper() for k, v in (class_map or {}).items()}
    for target in class_map.values():
        if target not in CODE_TO_ID:
            raise ValueError(f"detector.class_map target '{target}' is not one of {list(CLASS_CODES)}")
    mapping, unmapped = {}, []
    for idx, name in names.items():
        key = str(name).strip()
        if key.upper() in CODE_TO_ID:
            mapping[int(idx)] = key.upper()
        elif key.lower() in class_map:
            mapping[int(idx)] = class_map[key.lower()]
        else:
            unmapped.append(key)
    return mapping, unmapped


def inspect_model(weights: str | Path, class_map: dict[str, str] | None = None) -> ModelInfo:
    """Check weights without raising: exists? loadable? which classes? (used by the app)."""
    path = resolve_weights(weights)
    info = ModelInfo(path=str(path), exists=path.exists())
    if not info.exists:
        info.message = (
            f"No trained weights at '{weights}'. Train with training/train_yolo.py "
            "(see README) and copy best.pt to that path."
        )
        return info
    info.size_mb = round(path.stat().st_size / 1e6, 2)
    try:
        from ultralytics import YOLO

        model = YOLO(str(path))
        info.names = {int(k): str(v) for k, v in model.names.items()}
        info.loadable = True
    except Exception as exc:  # noqa: BLE001 - report any load failure to the user
        info.status, info.message = "unloadable", f"Could not load '{path.name}': {exc}"
        return info
    info.class_mapping, info.unmapped = resolve_class_mapping(info.names, class_map)
    if not info.class_mapping:
        info.status = "wrong classes"
        info.message = (
            f"'{path.name}' predicts {list(info.names.values())[:8]}{'...' if len(info.names) > 8 else ''}, "
            f"not the road damage classes {list(CLASS_CODES)}. A COCO-pretrained model cannot be used; "
            "fine-tune it on RDD2022 first."
        )
    else:
        info.status = "ready"
        info.message = f"Classes: {', '.join(sorted(set(info.class_mapping.values())))}"
        if info.unmapped:
            info.message += f" (ignored model classes: {', '.join(info.unmapped)})"
    return info


def tracker_settings(cfg: DetectorConfig) -> dict[str, Any]:
    """The tracker YAML with its confidence thresholds tied to the detector's.

    ByteTrack has its own thresholds for starting a track (0.25 by default). Left alone they
    silently override ``detector.conf``: with conf 0.15, boxes between 0.15 and 0.25 are
    detected but can never become tracks.
    """
    path = Path(cfg.tracker)
    if not path.exists() and (PROJECT_ROOT / path).exists():
        path = PROJECT_ROOT / path
    if not path.exists():  # a name such as "bytetrack.yaml" that ships with Ultralytics
        from ultralytics.utils.checks import check_yaml

        path = Path(check_yaml(str(cfg.tracker)))
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    settings["track_high_thresh"] = settings["new_track_thresh"] = cfg.conf
    settings["track_low_thresh"] = _lowest_conf(cfg)
    return settings


def _lowest_conf(cfg: DetectorConfig) -> float:
    return cfg.conf if cfg.track_low_conf is None else min(cfg.track_low_conf, cfg.conf)


def _is_cuda_oom(exc: BaseException) -> bool:
    try:
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except ImportError:
        pass
    return "out of memory" in str(exc).lower() and "cuda" in str(exc).lower()


class YoloDetector:
    """Runs YOLO11 + ByteTrack on frames and returns :class:`Detection` objects."""

    def __init__(self, cfg: DetectorConfig):
        self.cfg = cfg
        path = resolve_weights(cfg.weights)
        if not path.exists():
            raise ModelNotFoundError(
                f"Model not trained / not found: '{cfg.weights}'. Train it with "
                "`python training/train_yolo.py --model yolo11s.pt --data data/processed/rdd2022_yolo/rdd2022.yaml` "
                "(on Colab/Kaggle GPU) and place best.pt at that path."
            )
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ModelNotFoundError("The 'ultralytics' package is not installed: pip install -r requirements.txt") from exc
        self.model = YOLO(str(path))
        names = {int(k): str(v) for k, v in self.model.names.items()}
        self.mapping, unmapped = resolve_class_mapping(names, cfg.class_map)
        if not self.mapping:
            raise ModelClassMismatchError(inspect_model(path, cfg.class_map).message)
        if unmapped:
            log.warning("Model classes not mapped to RoadScan classes are ignored: %s", unmapped)
        self.weights_path = path
        self.device = cfg.device
        self.on_cpu_fallback = False
        self._id_lookup = {mid: CODE_TO_ID[code] for mid, code in self.mapping.items()}
        self._tracker_file: str | None = None

    @property
    def model_size_mb(self) -> float:
        return round(os.path.getsize(self.weights_path) / 1e6, 2)

    def reset_tracker(self) -> None:
        """Forget all tracks (call before each new video).

        The tracker itself is dropped, not just cleared, so that a detector reused with a
        new confidence or tracker file (as the app does) does not keep the old settings.
        """
        if self._tracker_file is not None:
            Path(self._tracker_file).unlink(missing_ok=True)
            self._tracker_file = None
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None:
            if hasattr(predictor, "trackers"):
                del predictor.trackers
            if hasattr(predictor, "vid_path"):
                predictor.vid_path = [None]

    def _tracker_yaml(self) -> str:
        """Ultralytics only accepts tracker settings as a file, so write ours to a temporary one."""
        if self._tracker_file is None or not Path(self._tracker_file).exists():
            with tempfile.NamedTemporaryFile("w", prefix="roadscan_tracker_", suffix=".yaml", delete=False,
                                             encoding="utf-8") as fh:
                yaml.safe_dump(tracker_settings(self.cfg), fh)
            self._tracker_file = fh.name
        return self._tracker_file

    def _run(self, image: np.ndarray, track: bool):
        kwargs = dict(conf=self.cfg.conf, iou=self.cfg.iou, imgsz=self.cfg.imgsz, verbose=False,
                      device=self.device, classes=sorted(self.mapping))
        if self.cfg.half and self.device != "cpu":
            kwargs["half"] = True  # FP16 on GPU only; omitted otherwise (deprecated no-op in new Ultralytics)
        if track:
            kwargs["conf"] = _lowest_conf(self.cfg)  # ByteTrack itself applies cfg.conf to new tracks
            return self.model.track(image, persist=True, tracker=self._tracker_yaml(), **kwargs)
        return self.model.predict(image, **kwargs)

    def detect(self, image: np.ndarray, frame_index: int = 0, timestamp_s: float = 0.0,
               track: bool = True, y_offset: int = 0) -> list[Detection]:
        try:
            results = self._run(image, track)
        except Exception as exc:  # noqa: BLE001
            if not _is_cuda_oom(exc):
                raise
            if not self.cfg.cpu_fallback_on_oom:
                raise GPUMemoryError("GPU out of memory. Lower detector.imgsz, use yolo11n, or set device: cpu.") from exc
            log.warning("GPU out of memory - switching inference to CPU for the rest of this run")
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
            self.device, self.on_cpu_fallback = "cpu", True
            results = self._run(image, track)
        if track and results[0].boxes is not None and results[0].boxes.id is None:
            # When no track is active, Ultralytics hands back the raw boxes without IDs: boxes
            # ByteTrack just declined to track. Passing them on would let the IoU fallback number
            # them 1, 2, 3 ..., the same IDs ByteTrack uses, and mix unrelated defects together.
            return []
        return self._to_detections(results[0], frame_index, timestamp_s, y_offset)

    def _to_detections(self, result, frame_index: int, timestamp_s: float, y_offset: int) -> list[Detection]:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(cls)
        out = []
        for b, c, k, tid in zip(xyxy, conf, cls, ids):
            if int(k) not in self._id_lookup:
                continue
            out.append(Detection(
                frame_index=frame_index, timestamp_s=timestamp_s, class_id=self._id_lookup[int(k)],
                confidence=float(c),
                xyxy=(float(b[0]), float(b[1]) + y_offset, float(b[2]), float(b[3]) + y_offset),
                track_id=int(tid) if tid is not None else None,
            ))
        return out
