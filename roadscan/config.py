"""Configuration loading.

Settings are split across three YAML files in ``config/``:

* ``settings.yaml``    - preprocessing, detector, tracking, GPS and output options
* ``severity.yaml``    - experimental severity thresholds (normalised by lane width)
* ``calibration.yaml`` - camera calibration (loaded separately, see
  :mod:`roadscan.pipeline.calibration`)

Every field has a default here, so a YAML file only needs the values it changes.
Unknown keys raise an error instead of being silently ignored.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
DEFAULT_SETTINGS = CONFIG_DIR / "settings.yaml"
DEFAULT_SEVERITY = CONFIG_DIR / "severity.yaml"
DEFAULT_CALIBRATION = CONFIG_DIR / "calibration.yaml"


@dataclass
class PreprocessConfig:
    # Downscale frames wider than this before processing (None = keep native size).
    max_width: int | None = 1280
    clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: int = 8
    # Bilateral filtering smooths noise; a small kernel keeps thin cracks visible.
    bilateral: bool = True
    bilateral_diameter: int = 5
    bilateral_sigma_color: float = 30.0
    bilateral_sigma_space: float = 30.0
    # Feed the enhanced frame to the detector (else the detector sees the raw frame).
    # Off by default: the models were trained on raw images and score lower on enhanced ones.
    enhance_for_detection: bool = False
    # Road region of interest starts at this fraction of frame height
    # when the calibration file does not define ``horizon_y``.
    horizon_frac: float = 0.45
    # Run the detector only on the road region below the horizon.
    crop_to_roi: bool = True
    # Bottom of the road region as a fraction of frame height (1.0 = frame bottom).
    # Set below 1.0 to cut off a car bonnet or dashboard that is visible in the frame.
    roi_bottom_frac: float = 1.0


@dataclass
class DetectorConfig:
    weights: str = "weights/roadscan_yolo11s.pt"
    conf: float = 0.25
    iou: float = 0.5
    imgsz: int = 640
    # None = automatic (CUDA GPU if available, else CPU); or "cpu", "0", "cuda:0".
    device: str | None = None
    half: bool = False
    # Ultralytics tracker config file. Its confidence thresholds are replaced by ``conf``
    # and ``track_low_conf`` at run time, so ``conf`` always decides what can start a track.
    tracker: str = "config/bytetrack_roadscan.yaml"
    # Boxes between this and ``conf`` may continue an existing track but never start one
    # (ByteTrack's second association step). None = off.
    track_low_conf: float | None = 0.1
    # Explicit mapping from a model's class names to RoadScan codes, e.g.
    # {"Potholes": "D40"}. Models trained with this repo already use D00/D10/D20/D40,
    # so this is normally empty. Classes that do not map are dropped and reported.
    class_map: dict[str, str] = field(default_factory=dict)
    # If the GPU runs out of memory, retry the frame on the CPU instead of failing.
    cpu_fallback_on_oom: bool = True


@dataclass
class TrackingConfig:
    # A track becomes a confirmed defect (counted once) after this many processed frames.
    min_track_frames: int = 5
    # Process every Nth video frame (1 = every frame).
    frame_stride: int = 1
    # A track not seen for this many processed frames is considered finished.
    max_missed_frames: int = 30
    # Fallback IoU association (only used when the detector returns no track IDs).
    iou_match_threshold: float = 0.3
    # Warn when a track's majority class holds less than this share of its observations.
    class_consistency_warn: float = 0.6
    # Merge confirmed defects that follow each other within this many seconds into one
    # defect (0 = off). For sparse photo sequences, where the tracker loses a long
    # damaged stretch between photos and restarts it. See roadscan/pipeline/defect_merge.py.
    merge_gap_s: float = 0.0
    # When merging, treat all crack classes (D00, D10, D20) as one damaged stretch;
    # potholes (D40) only merge with potholes.
    merge_crack_classes: bool = True


@dataclass
class SeverityConfig:
    enabled: bool = True
    min_box_height_px: int = 12
    min_box_width_px: int = 12
    # Defects further than this (in lane widths) beyond the near edge of the
    # calibration quad are too far away to measure reliably.
    max_measure_distance_lw: float = 8.0
    # Thresholds are [LOW->MEDIUM, MEDIUM->HIGH] boundaries, all normalised by lane width.
    linear_length_ratio: tuple[float, float] = (0.5, 1.0)       # D00/D10 length / lane width
    use_crack_width: bool = True
    crack_width_ratio: tuple[float, float] = (0.005, 0.012)     # mean crack width / lane width
    alligator_area_ratio: tuple[float, float] = (0.15, 0.40)    # D20 area / lane width^2
    pothole_width_ratio: tuple[float, float] = (0.10, 0.25)     # D40 width / lane width
    pothole_min_grade: str = "MEDIUM"
    # Share of the image covered by the box, in %: [SMALL->MEDIUM-SIZED, MEDIUM-SIZED->LARGE].
    # Reported next to severity, never used for it (it depends on the camera distance).
    relative_size_pct: tuple[float, float] = (2.0, 8.0)
    # Crack-pixel extraction inside the defect box.
    adaptive_block_size: int = 31
    adaptive_c: float = 7.0
    min_component_px: int = 15
    # A component must span this share of the box's longer side to count as crack...
    component_min_extent: float = 0.2
    # ...and the longest one must span at least this share (else the box extent is used).
    crack_min_extent: float = 0.5
    max_crack_fraction: float = 0.45
    crop_padding_px: int = 4


@dataclass
class GeotagConfig:
    # Seconds added to video time before the GPS lookup (fixes clock offsets).
    time_offset_s: float = 0.0
    # No position is attached when the bracketing GPS fixes are further apart than this.
    max_gap_s: float = 10.0
    # Fixes implying a jump faster than this are treated as GPS drift and dropped.
    max_speed_kmh: float = 160.0
    # Fixes with a reported accuracy worse than this (metres) are dropped, if the log has accuracy.
    max_accuracy_m: float = 50.0


@dataclass
class OutputConfig:
    outputs_dir: str = "outputs"
    write_video: bool = True
    video_fourcc: str = "mp4v"
    # Re-encode the annotated video to H.264 with ffmpeg so browsers can play it.
    browser_friendly_video: bool = True
    draw_hud: bool = True
    draw_unconfirmed: bool = True
    save_tracks_csv: bool = True


@dataclass
class RoadScanConfig:
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    severity: SeverityConfig = field(default_factory=SeverityConfig)
    geotag: GeotagConfig = field(default_factory=GeotagConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _merge_into(obj: Any, values: dict[str, Any], where: str) -> None:
    for key, value in values.items():
        if not hasattr(obj, key):
            raise KeyError(f"Unknown config key '{where}.{key}'")
        current = getattr(obj, key)
        if dataclasses.is_dataclass(current) and isinstance(value, dict):
            _merge_into(current, value, f"{where}.{key}")
        elif isinstance(current, tuple):
            if not isinstance(value, (list, tuple)) or len(value) != len(current):
                raise ValueError(f"Config key '{where}.{key}' must be a list of {len(current)} numbers")
            setattr(obj, key, tuple(float(v) for v in value))
        else:
            setattr(obj, key, value)


def _read_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def load_config(
    settings_path: str | Path | None = DEFAULT_SETTINGS,
    severity_path: str | Path | None = DEFAULT_SEVERITY,
    overrides: dict[str, Any] | None = None,
) -> RoadScanConfig:
    """Load defaults, then ``settings.yaml``, then ``severity.yaml``, then ``overrides``."""
    cfg = RoadScanConfig()
    if settings_path is not None and Path(settings_path).exists():
        _merge_into(cfg, _read_yaml(Path(settings_path)), "settings")
    if severity_path is not None and Path(severity_path).exists():
        data = _read_yaml(Path(severity_path))
        _merge_into(cfg.severity, data.get("severity", data), "severity")
    if overrides:
        _merge_into(cfg, overrides, "overrides")
    env_outputs = os.environ.get("ROADSCAN_OUTPUTS_DIR")
    if env_outputs:  # lets tests / deployments redirect outputs without editing settings.yaml
        cfg.output.outputs_dir = env_outputs
    validate_config(cfg)
    return cfg


def validate_config(cfg: RoadScanConfig) -> None:
    """Raise ``ValueError`` for settings that cannot work."""
    if cfg.tracking.min_track_frames < 1:
        raise ValueError("tracking.min_track_frames must be >= 1")
    if cfg.tracking.frame_stride < 1:
        raise ValueError("tracking.frame_stride must be >= 1")
    if not 0.0 < cfg.detector.conf < 1.0:
        raise ValueError("detector.conf must be between 0 and 1")
    if cfg.detector.track_low_conf is not None and not 0.0 < cfg.detector.track_low_conf < 1.0:
        raise ValueError("detector.track_low_conf must be between 0 and 1, or null")
    if not 0.0 < cfg.preprocess.horizon_frac < 1.0:
        raise ValueError("preprocess.horizon_frac must be between 0 and 1")
    if not cfg.preprocess.horizon_frac < cfg.preprocess.roi_bottom_frac <= 1.0:
        raise ValueError("preprocess.roi_bottom_frac must be above horizon_frac and at most 1")
    if cfg.tracking.merge_gap_s < 0:
        raise ValueError("tracking.merge_gap_s must be >= 0")
    for name in ("linear_length_ratio", "crack_width_ratio", "alligator_area_ratio", "pothole_width_ratio",
                 "relative_size_pct"):
        low, high = getattr(cfg.severity, name)
        if not 0 <= low < high:
            raise ValueError(f"severity.{name} must be [low, high] with 0 <= low < high")
    if cfg.severity.adaptive_block_size % 2 == 0 or cfg.severity.adaptive_block_size < 3:
        raise ValueError("severity.adaptive_block_size must be an odd number >= 3")
