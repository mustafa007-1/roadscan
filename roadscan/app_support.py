"""Non-UI helpers for the Streamlit app (kept here so they can be unit-tested)."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from roadscan.config import DEFAULT_CALIBRATION, PROJECT_ROOT, RoadScanConfig, load_config
from roadscan.utils.file_manager import list_runs

WEIGHT_GLOBS = ("weights/*.pt", "runs/train/*/weights/best.pt")


def find_weights(root: Path = PROJECT_ROOT) -> list[Path]:
    """Candidate trained models: weights/*.pt and runs/train/*/weights/best.pt (COCO files excluded)."""
    found: list[Path] = []
    for pattern in WEIGHT_GLOBS:
        found += sorted(root.glob(pattern))
    return [p for p in found if p.parent.name != "pretrained"]


def system_status() -> dict:
    status = {"torch": None, "cuda": False, "gpu": None, "ultralytics": None, "ffmpeg": bool(shutil.which("ffmpeg"))}
    try:
        import torch

        status["torch"] = torch.__version__
        status["cuda"] = torch.cuda.is_available()
        status["gpu"] = torch.cuda.get_device_name(0) if status["cuda"] else None
    except ImportError:
        pass
    try:
        import ultralytics

        status["ultralytics"] = ultralytics.__version__
    except ImportError:
        pass
    if not status["ffmpeg"]:
        try:
            import imageio_ffmpeg

            status["ffmpeg"] = bool(imageio_ffmpeg.get_ffmpeg_exe())
        except Exception:  # noqa: BLE001
            pass
    return status


def calibration_status(path: Path = DEFAULT_CALIBRATION) -> tuple[bool, str]:
    from roadscan.pipeline.calibration import load_calibration

    try:
        cal = load_calibration(path)
    except Exception as exc:  # noqa: BLE001 - shown to the user
        return False, f"Invalid calibration file: {exc}"
    if cal is None:
        return False, "Not calibrated - severities will be NOT MEASURED (run training/calibrate.py)."
    width = f", lane width {cal.lane_width_m} m" if cal.lane_width_m else ""
    return True, f"Calibrated for {cal.image_size[0]}x{cal.image_size[1]} frames, quad length {cal.quad_length_lw:.2f} lw{width}"


def dataset_reports(root: Path = PROJECT_ROOT) -> list[dict]:
    """Prepared datasets in data/processed/; if there are none (e.g. a fresh clone), the summary of the
    Colab conversion run kept in docs/results/dataset_report.json."""
    out = []
    reports = sorted((root / "data" / "processed").glob("*/dataset_report.json"))
    if not reports and (root / "docs" / "results" / "dataset_report.json").exists():
        reports = [root / "docs" / "results" / "dataset_report.json"]
    for rep in reports:
        try:
            data = json.loads(rep.read_text(encoding="utf-8"))
            out.append({"name": data.get("name", rep.parent.name), "instances": data.get("instances", {}),
                        "images": data.get("images", {}), "note": data.get("note"), "file": str(rep)})
        except (OSError, json.JSONDecodeError):
            continue
    return out


def evaluation_dir(root: Path = PROJECT_ROOT) -> Path:
    """runs/eval/ when local evaluations exist, otherwise the committed Colab results in docs/results/eval/."""
    local = root / "runs" / "eval"
    return local if any(local.glob("*.json")) else root / "docs" / "results" / "eval"


def evaluation_results(root: Path = PROJECT_ROOT) -> pd.DataFrame:
    rows = []
    for f in sorted(evaluation_dir(root).glob("*.json")):
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
            m = r["metrics"]
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            continue
        rows.append({"name": r.get("name"), "split": r.get("split"), "data": Path(r.get("data", "")).name,
                     "images": r.get("images_evaluated"), "precision": m["at_conf"]["precision"],
                     "recall": m["at_conf"]["recall"], "f1": m["at_conf"]["f1"], "mAP50": m["map50"],
                     "mAP50_95": m["map50_95"], "fps": r.get("speed", {}).get("fps"),
                     "device": r.get("speed", {}).get("device"), "size_mb": r.get("model_size_mb"), "file": str(f)})
    return pd.DataFrame(rows)


@dataclass
class RunView:
    run_id: str
    summary: dict
    defects: pd.DataFrame
    tracks: pd.DataFrame | None
    reports_dir: Path
    outputs_dir: Path

    def path(self, kind: str) -> Path:
        o, r = self.outputs_dir, self.run_id
        return {
            "video": o / "videos" / f"{r}_annotated.mp4",
            "defects_csv": o / "reports" / f"{r}_defects.csv",
            "tracks_csv": o / "reports" / f"{r}_tracks.csv",
            "summary_json": o / "reports" / f"{r}_summary.json",
            "summary_md": o / "reports" / f"{r}_summary.md",
            "map": o / "maps" / f"{r}_map.html",
            "log": o / "reports" / f"{r}.log",
            "crops": o / "reports" / f"{r}_crops",
        }[kind]


def load_run(run_id: str, outputs_dir: str | Path) -> RunView:
    outputs = Path(outputs_dir)
    reports = outputs / "reports"
    summary = json.loads((reports / f"{run_id}_summary.json").read_text(encoding="utf-8"))
    defects = pd.read_csv(reports / f"{run_id}_defects.csv")
    tracks_path = reports / f"{run_id}_tracks.csv"
    tracks = pd.read_csv(tracks_path) if tracks_path.exists() and tracks_path.stat().st_size > 1 else None
    return RunView(run_id, summary, defects, tracks, reports, outputs)


def available_runs(cfg: RoadScanConfig | None = None) -> list[str]:
    cfg = cfg or load_config()
    return list_runs(PROJECT_ROOT / cfg.output.outputs_dir if not Path(cfg.output.outputs_dir).is_absolute()
                     else cfg.output.outputs_dir)


def outputs_dir(cfg: RoadScanConfig) -> Path:
    p = Path(cfg.output.outputs_dir)
    return p if p.is_absolute() else PROJECT_ROOT / p
