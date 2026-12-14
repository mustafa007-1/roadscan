"""Section-level evaluation of one or more RoadScan runs against damaged road sections.

    python training/evaluate_sections.py --sections docs/results/eval/mly7Awv_ai_reference_sections.json \
        --key confident --run baseline=outputs/reports/RUN_defects.csv --run big=other_defects.csv

The sections file holds {"all": [[start_s, end_s], ...], "confident": [...]}, or a plain list.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadscan.evaluation.video_evaluation import evaluate_sections  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sections", required=True)
    p.add_argument("--key", default="confident", help="which list in the sections file (default: confident)")
    p.add_argument("--run", action="append", required=True, help="NAME=path/to/defects.csv (repeatable)")
    p.add_argument("--margin-s", type=float, default=2.0)
    p.add_argument("--out", help="write all results to this JSON file")
    a = p.parse_args(argv)
    data = json.loads(Path(a.sections).read_text())
    sections = [tuple(x) for x in (data[a.key] if isinstance(data, dict) else data)]
    results = {}
    print(f"{'run':24s} {'found':>9s} {'recall':>7s} {'defects':>8s} {'on dmg':>7s} {'extra':>6s}")
    for spec in a.run:
        name, _, path = spec.partition("=")
        r = evaluate_sections(pd.read_csv(path), sections, a.margin_s)
        results[name] = r
        print(f"{name:24s} {r['sections_found']:>4d}/{r['sections']:<4d} {r['section_recall'] or 0:>7.2f} "
              f"{r['pipeline_defects']:>8d} {r['defects_on_a_section']:>7d} {r['extra_defects_in_found_sections']:>6d}")
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
