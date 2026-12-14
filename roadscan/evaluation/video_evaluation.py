"""Counting and severity evaluation of one processed video against a human reference.

The reference is a CSV the team fills in while watching the video, one row per
physical defect::

    ref_id,damage_class,timestamp_s,severity
    1,D40,12.4,HIGH
    2,D00,15.0,LOW

``timestamp_s`` is when the defect passes the bottom of the frame (closest to the car);
``severity`` is the human grade (LOW / MEDIUM / HIGH) and may be empty.

Pipeline defects are matched to reference defects of the same class whose time lies
within ``[first_seen - tol, last_seen + tol]`` of the pipeline track (closest
representative time wins). From the matching:

* **duplicates** - extra pipeline defects that match an already-matched reference;
* **missed**     - reference defects with no pipeline defect;
* **false positives** - pipeline defects matching no reference defect;
* **count accuracy**  - ``1 - |pipeline count - reference count| / reference count``
  (overall and per class), checked against the +/-15% target;
* **severity agreement** on matched pairs where both sides have a grade, with a
  confusion matrix and per-class agreement. Pairs where RoadScan said NOT MEASURED
  are reported separately and are not counted as agreement.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from roadscan.classes import CLASS_CODES, Severity

GRADES = [s.value for s in Severity.graded()]


def load_reference(path) -> pd.DataFrame:
    ref = pd.read_csv(path)
    missing = {"ref_id", "damage_class", "timestamp_s"} - set(ref.columns)
    if missing:
        raise ValueError(f"Reference CSV is missing columns: {sorted(missing)}")
    ref["damage_class"] = ref["damage_class"].astype(str).str.strip().str.upper()
    bad = set(ref["damage_class"]) - set(CLASS_CODES)
    if bad:
        raise ValueError(f"Reference CSV has unknown classes {sorted(bad)}; use {list(CLASS_CODES)}")
    if "severity" in ref.columns:
        ref["severity"] = ref["severity"].apply(lambda v: Severity.parse(v).value if pd.notna(v) and str(v).strip() else None)
    else:
        ref["severity"] = None
    return ref


def match_defects(pred: pd.DataFrame, ref: pd.DataFrame, tolerance_s: float = 1.5) -> pd.DataFrame:
    """One row per pipeline defect with the reference defect it matched (or none)."""
    rows, matched_refs = [], set()
    order = pred.sort_values("representative_timestamp")
    for _, p in order.iterrows():
        lo, hi = p["first_seen_timestamp"] - tolerance_s, p["last_seen_timestamp"] + tolerance_s
        cands = ref[(ref["damage_class"] == p["damage_class"]) & ref["timestamp_s"].between(lo, hi)]
        best, kind = None, "false_positive"
        if not cands.empty:
            dist = (cands["timestamp_s"] - p["representative_timestamp"]).abs()
            free = cands[~cands["ref_id"].isin(matched_refs)]
            if not free.empty:
                best = free.loc[(free["timestamp_s"] - p["representative_timestamp"]).abs().idxmin()]
                matched_refs.add(best["ref_id"])
                kind = "matched"
            else:
                best = cands.loc[dist.idxmin()]
                kind = "duplicate"
        rows.append({
            "defect_id": p["defect_id"], "damage_class": p["damage_class"],
            "representative_timestamp": p["representative_timestamp"], "match": kind,
            "ref_id": None if best is None else best["ref_id"],
            "ref_timestamp_s": None if best is None else best["timestamp_s"],
            "severity": p["severity"], "ref_severity": None if best is None else best["severity"],
        })
    return pd.DataFrame(rows)


def counting_metrics(pred: pd.DataFrame, ref: pd.DataFrame, matches: pd.DataFrame) -> dict:
    def acc(n_pred: int, n_ref: int) -> float | None:
        return None if n_ref == 0 else 1.0 - abs(n_pred - n_ref) / n_ref

    kinds = Counter(matches["match"]) if not matches.empty else Counter()
    matched_ids = set(matches.loc[matches["match"] == "matched", "ref_id"]) if not matches.empty else set()
    per_class = {}
    for c in CLASS_CODES:
        n_p, n_r = int((pred["damage_class"] == c).sum()), int((ref["damage_class"] == c).sum())
        per_class[c] = {"pipeline": n_p, "reference": n_r, "count_accuracy": acc(n_p, n_r),
                        "count_error_pct": None if n_r == 0 else round(100 * (n_p - n_r) / n_r, 1)}
    n_pred, n_ref = len(pred), len(ref)
    error_pct = None if n_ref == 0 else round(100 * (n_pred - n_ref) / n_ref, 1)
    return {
        "pipeline_count": n_pred, "reference_count": n_ref,
        "count_accuracy": acc(n_pred, n_ref), "count_error_pct": error_pct,
        "within_15pct_target": None if error_pct is None else abs(error_pct) <= 15.0,
        "matched": kinds.get("matched", 0), "duplicates": kinds.get("duplicate", 0),
        "false_positives": kinds.get("false_positive", 0),
        "missed": int((~ref["ref_id"].isin(matched_ids)).sum()),
        "per_class": per_class,
    }


def severity_metrics(matches: pd.DataFrame) -> dict:
    m = matches[(matches["match"] == "matched") & matches["ref_severity"].notna()] if not matches.empty else matches
    graded = m[m["severity"].isin(GRADES)] if not m.empty else m
    not_measured = int((m["severity"] == Severity.UNMEASURED.value).sum()) if not m.empty else 0
    cm = np.zeros((3, 3), dtype=int)
    for _, r in graded.iterrows():
        cm[GRADES.index(r["ref_severity"]), GRADES.index(r["severity"])] += 1
    n = int(cm.sum())
    per_class = {}
    for c in CLASS_CODES:
        sub = graded[graded["damage_class"] == c] if not graded.empty else graded
        per_class[c] = {"pairs": len(sub), "agreement": float((sub["severity"] == sub["ref_severity"]).mean()) if len(sub) else None}
    return {
        "pairs_with_human_grade": len(m),
        "pairs_compared": n,
        "not_measured_pairs": not_measured,
        "agreement": float(np.trace(cm) / n) if n else None,
        "within_one_grade": float(sum(cm[i, j] for i in range(3) for j in range(3) if abs(i - j) <= 1) / n) if n else None,
        "meets_70pct_target": (float(np.trace(cm) / n) >= 0.70) if n else None,
        "weighted_kappa": quadratic_kappa(cm) if n else None,
        "confusion_matrix": {"labels": GRADES, "rows_reference_cols_roadscan": cm.tolist()},
        "per_class": per_class,
    }


def quadratic_kappa(cm: np.ndarray) -> float | None:
    """Cohen's kappa with quadratic weights (ordinal LOW < MEDIUM < HIGH)."""
    cm = np.asarray(cm, dtype=float)
    n = cm.sum()
    if n == 0:
        return None
    k = cm.shape[0]
    w = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    expected = np.outer(cm.sum(axis=1), cm.sum(axis=0)) / n
    denom = (w * expected).sum()
    return float(1 - (w * cm).sum() / denom) if denom else None


def evaluate_sections(defects: "pd.DataFrame", sections: list[tuple[float, float]], margin_s: float = 2.0) -> dict:
    """Class-agnostic, section-level check of a run against damaged road sections.

    ``sections`` are (start_s, end_s) intervals of damaged road from a reference. A section
    is *found* if any pipeline defect's seen interval overlaps it (± ``margin_s``). Also
    reports pipeline defects outside every section and extra defects inside an already
    found section (double counting). Useful when the reference splits damage at a finer
    granularity than one-defect-per-track (e.g. every crack branch as its own row).
    """
    spans = [(float(r.first_seen_timestamp), float(r.last_seen_timestamp), int(r.defect_id))
             for r in defects.itertuples()]

    def overlaps(a: float, b: float, lo: float, hi: float) -> bool:
        return a <= hi + margin_s and b >= lo - margin_s

    per_section = [[d for a, b, d in spans if overlaps(a, b, lo, hi)] for lo, hi in sections]
    outside = [d for a, b, d in spans if not any(overlaps(a, b, lo, hi) for lo, hi in sections)]
    found = sum(1 for ids in per_section if ids)
    n = len(sections)
    return {
        "sections": n,
        "sections_found": found,
        "section_recall": round(found / n, 3) if n else None,
        "pipeline_defects": len(spans),
        "defects_on_a_section": len(spans) - len(outside),
        "defect_precision": round((len(spans) - len(outside)) / len(spans), 3) if spans else None,
        "defects_outside_sections": outside,
        "extra_defects_in_found_sections": sum(max(0, len(ids) - 1) for ids in per_section),
        "margin_s": margin_s,
        "per_section": [{"start_s": lo, "end_s": hi, "defect_ids": ids} for (lo, hi), ids in zip(sections, per_section)],
    }
