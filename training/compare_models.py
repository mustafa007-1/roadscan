"""Compare evaluation results (e.g. YOLO11n vs YOLO11s vs Faster R-CNN) in one table and chart.

    python training/compare_models.py runs/eval/rdd_y11n_val.json runs/eval/rdd_y11s_val.json \
        runs/eval/frcnn_mbv3_val.json --out docs/results/model_comparison

All inputs should be evaluated on the same split; a warning is printed otherwise.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from roadscan.classes import CLASS_CODES
from roadscan.visualization import charts

TARGETS = {"map50": 0.50, "f1": 0.60}


def fmt(v, nd=3):
    return "n/a" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def rows_from(files: list[str]) -> list[dict]:
    rows = []
    missing = [f for f in files if not Path(f).exists()]
    if missing:
        raise SystemExit(f"Evaluation result(s) not found: {missing}. Run training/evaluate.py first.")
    for f in files:
        r = json.loads(Path(f).read_text())
        m = r["metrics"]
        rows.append({
            "model": r["name"], "split": r["split"], "data": r["data"], "images": r["images_evaluated"],
            "precision": m["at_conf"]["precision"], "recall": m["at_conf"]["recall"], "f1": m["at_conf"]["f1"],
            "map50": m["map50"], "map50_95": m["map50_95"], "fps": r["speed"]["fps"], "device": r["speed"]["device"],
            "size_mb": r["model_size_mb"], "params_m": round(r["parameters"] / 1e6, 2) if r.get("parameters") else None,
            "gpu_mb": r.get("peak_gpu_memory_mb"), **{f"AP50_{c}": m["ap50_per_class"].get(c) for c in CLASS_CODES},
        })
    return rows


def markdown(rows: list[dict]) -> str:
    head = "| Model | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 | FPS (device) | Size MB | Params M |"
    lines = [head, "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['model']} | {fmt(r['precision'])} | {fmt(r['recall'])} | {fmt(r['f1'])} | {fmt(r['map50'])} | "
                     f"{fmt(r['map50_95'])} | {fmt(r['fps'], 1)} ({r['device']}) | {fmt(r['size_mb'], 1)} | {fmt(r['params_m'], 2)} |")
    lines += ["", "| Model | " + " | ".join(f"AP50 {c}" for c in CLASS_CODES) + " |", "|---|" + "---:|" * len(CLASS_CODES)]
    for r in rows:
        lines.append(f"| {r['model']} | " + " | ".join(fmt(r[f'AP50_{c}']) for c in CLASS_CODES) + " |")
    lines += ["", f"Proposal targets (not guaranteed): mAP@0.5 >= {TARGETS['map50']}, F1 >= {TARGETS['f1']}."]
    for r in rows:
        if r["map50"] is not None:
            lines.append(f"- {r['model']}: mAP@0.5 {'meets' if r['map50'] >= TARGETS['map50'] else 'does NOT meet'} target; "
                         f"F1 {'meets' if r['f1'] >= TARGETS['f1'] else 'does NOT meet'} target.")
    return "\n".join(lines) + "\n"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", nargs="+")
    p.add_argument("--out", default="runs/eval/model_comparison")
    args = p.parse_args()
    rows = rows_from(args.results)
    if len({(r["split"], r["data"]) for r in rows}) > 1:
        print("WARNING: results come from different datasets/splits - the comparison is not like-for-like.")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    md = markdown(rows)
    out.with_suffix(".md").write_text(md)
    out.with_suffix(".json").write_text(json.dumps(rows, indent=2))
    charts.save(charts.metric_comparison(rows, ["precision", "recall", "f1", "map50", "map50_95"]), out.with_suffix(".png"))
    print(md)
    print(f"Saved {out.with_suffix('.md')}, .json and .png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
