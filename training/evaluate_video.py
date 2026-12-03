"""Evaluate counting and severity of one processed video against a human reference CSV.

    python training/evaluate_video.py --defects outputs/reports/<run>_defects.csv \
        --reference data/annotations/<video>_reference.csv --out runs/eval/<run>_video

Reference CSV format (one row per physical defect, filled in while watching the video):

    ref_id,damage_class,timestamp_s,severity
    1,D40,12.4,HIGH
    2,D00,15.0,LOW

Reports count accuracy (target +/-15%), duplicates, missed defects, false positives,
severity agreement (target >= 70%), quadratic-weighted kappa and the confusion matrix.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from roadscan.evaluation.video_evaluation import counting_metrics, load_reference, match_defects, severity_metrics
from roadscan.visualization import charts


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--defects", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--tolerance", type=float, default=1.5, help="seconds of slack when matching defects in time")
    p.add_argument("--out", default="runs/eval/video_eval")
    args = p.parse_args()
    pred = pd.read_csv(args.defects)
    ref = load_reference(args.reference)
    matches = match_defects(pred, ref, args.tolerance)
    result = {"defects_csv": args.defects, "reference_csv": args.reference, "tolerance_s": args.tolerance,
              "counting": counting_metrics(pred, ref, matches), "severity": severity_metrics(matches)}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(result, indent=2, default=str))
    matches.to_csv(out.with_name(out.name + "_matches.csv"), index=False)
    cm = np.array(result["severity"]["confusion_matrix"]["rows_reference_cols_roadscan"])
    if cm.sum():
        charts.save(charts.confusion_matrix_plot(cm, result["severity"]["confusion_matrix"]["labels"],
                                                 "Severity: human vs RoadScan", "RoadScan", "human"),
                    out.with_name(out.name + "_severity_cm.png"))
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
