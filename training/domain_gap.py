"""Domain-gap report: RDD2022-only model vs locally fine-tuned model on the SAME unseen local test routes.

    python training/domain_gap.py --before runs/eval/y11s_rdd_on_local_test.json \
        --after runs/eval/y11s_finetuned_on_local_test.json --out docs/results/domain_gap

Both evaluations must use the same local_test.yaml; the script refuses otherwise.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from roadscan.classes import CLASS_CODES
from roadscan.visualization import charts


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--before", required=True, help="eval JSON of the RDD2022-trained model on the local test split")
    p.add_argument("--after", required=True, help="eval JSON of the locally fine-tuned model on the same split")
    p.add_argument("--out", default="runs/eval/domain_gap")
    p.add_argument("--title", default="Domain gap: RDD2022-only vs fine-tuned", help="chart title")
    args = p.parse_args()
    before, after = (json.loads(Path(f).read_text()) for f in (args.before, args.after))
    if (before["data"], before["split"]) != (after["data"], after["split"]):
        raise SystemExit("The two evaluations use different data/splits - the domain-gap comparison would be invalid.")
    keys = [("precision", "at_conf"), ("recall", "at_conf"), ("f1", "at_conf"), ("map50", None), ("map50_95", None)]

    def get(r, k, sub):
        return r["metrics"][sub][k] if sub else r["metrics"][k]

    rows, lines = [], ["| Metric | RDD2022 only | Fine-tuned | Change |", "|---|---:|---:|---:|"]
    for k, sub in keys:
        b, a = get(before, k, sub), get(after, k, sub)
        delta = None if a is None or b is None else a - b
        rows.append({"metric": k, "before": b, "after": a, "delta": delta})
        lines.append(f"| {k} | {b:.3f} | {a:.3f} | {delta:+.3f} |" if delta is not None else f"| {k} | {b} | {a} | n/a |")
    lines += ["", "| AP@0.5 per class | RDD2022 only | Fine-tuned | Change |", "|---|---:|---:|---:|"]
    for c in CLASS_CODES:
        b, a = before["metrics"]["ap50_per_class"].get(c), after["metrics"]["ap50_per_class"].get(c)
        lines.append(f"| {c} | {b if b is None else f'{b:.3f}'} | {a if a is None else f'{a:.3f}'} | "
                     f"{'n/a' if a is None or b is None else f'{a - b:+.3f}'} |")
    lines += ["", f"Test images: {after['images_evaluated']} held out from fine-tuning ({after['data']}, split '{after['split']}')."]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    out.with_suffix(".json").write_text(json.dumps({"before": args.before, "after": args.after, "rows": rows}, indent=2))
    charts.save(charts.metric_comparison([{"model": "RDD2022 only", **{r["metric"]: r["before"] for r in rows}},
                                          {"model": "fine-tuned", **{r["metric"]: r["after"] for r in rows}}],
                                         ["precision", "recall", "f1", "map50", "map50_95"], args.title),
                out.with_suffix(".png"))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
