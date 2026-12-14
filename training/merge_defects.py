"""Apply defect merging to an existing defects CSV (no re-run of the video needed).

    python training/merge_defects.py outputs/reports/RUN_defects.csv --gap-s 3 --out merged.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadscan.pipeline.defect_merge import merge_defects  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("defects_csv")
    p.add_argument("--gap-s", type=float, required=True, help="merge defects within this many seconds")
    p.add_argument("--same-class-only", action="store_true", help="do not merge different crack classes")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    df = pd.read_csv(a.defects_csv)
    out = merge_defects(df, a.gap_s, crack_group=not a.same_class_only)
    out.to_csv(a.out, index=False)
    print(f"{len(df)} defects -> {len(out)} after merging (gap {a.gap_s:g} s); written to {a.out}")
    for _, r in out.iterrows():
        if "+" in str(r["merged_defect_ids"]):
            print(f"  merged {r['merged_defect_ids']} -> defect {r['defect_id']} ({r['damage_class']}, {r['severity']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
