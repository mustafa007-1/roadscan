"""Output folder layout for each processed video."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


def safe_stem(name: str) -> str:
    """Turn a filename into a safe folder name."""
    stem = Path(name).stem
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return stem or "video"


@dataclass(frozen=True)
class RunPaths:
    """Where one analysis run writes its outputs (``outputs/{videos,reports,maps}``)."""

    run_id: str
    video: Path
    video_raw: Path
    defects_csv: Path
    tracks_csv: Path
    summary_json: Path
    summary_md: Path
    map_html: Path
    log: Path

    def existing(self) -> dict[str, Path]:
        return {k: v for k, v in self.__dict__.items() if isinstance(v, Path) and v.exists()}


def make_run_paths(outputs_dir: str | Path, video_name: str, run_id: str | None = None) -> RunPaths:
    outputs = Path(outputs_dir)
    run_id = run_id or f"{safe_stem(video_name)}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    videos, reports, maps = outputs / "videos", outputs / "reports", outputs / "maps"
    for d in (videos, reports, maps):
        d.mkdir(parents=True, exist_ok=True)
    return RunPaths(
        run_id=run_id,
        video=videos / f"{run_id}_annotated.mp4",
        video_raw=videos / f"{run_id}_annotated_raw.mp4",
        defects_csv=reports / f"{run_id}_defects.csv",
        tracks_csv=reports / f"{run_id}_tracks.csv",
        summary_json=reports / f"{run_id}_summary.json",
        summary_md=reports / f"{run_id}_summary.md",
        map_html=maps / f"{run_id}_map.html",
        log=reports / f"{run_id}.log",
    )


def list_runs(outputs_dir: str | Path) -> list[str]:
    """Run IDs that have a summary report, newest first."""
    reports = Path(outputs_dir) / "reports"
    if not reports.is_dir():
        return []
    runs = [p.name[: -len("_summary.json")] for p in reports.glob("*_summary.json")]
    return sorted(runs, key=lambda r: (reports / f"{r}_summary.json").stat().st_mtime, reverse=True)
