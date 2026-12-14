"""Merge confirmed defects that belong to one continuous damaged stretch.

On sparse photo sequences (about 1 photo per second) the view changes a lot between
photos, so the tracker can lose a long crack or a cracked section and start a new track
for the same damage a few photos later. Those defects are then counted twice.

``merge_defects`` joins defects whose seen intervals follow each other within ``gap_s``
seconds and whose classes are compatible (all crack classes D00/D10/D20 together if
``crack_group``; otherwise the same class only; potholes only with potholes).
The merged defect keeps the row of its most severe member (ties: the member seen in
most frames, then highest confidence),
spans the union of their seen intervals, and lists the original IDs in
``merged_defect_ids``. Off by default (``tracking.merge_gap_s = 0``).
"""

from __future__ import annotations

import pandas as pd

CRACKS = {"D00", "D10", "D20"}
_SEVERITY_RANK = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}


def _compatible(a: str, b: str, crack_group: bool) -> bool:
    if a == b:
        return True
    return crack_group and a in CRACKS and b in CRACKS


def merge_defects(df: pd.DataFrame, gap_s: float, crack_group: bool = True) -> pd.DataFrame:
    """Return a new defects table with neighbouring defects merged (see module docstring)."""
    if df.empty or gap_s <= 0:
        out = df.copy()
        if "merged_defect_ids" not in out:
            out["merged_defect_ids"] = out["defect_id"].astype(str) if not out.empty else pd.Series(dtype=str)
        return out
    rows = df.sort_values(["first_seen_timestamp", "defect_id"]).to_dict("records")
    groups: list[list[dict]] = []
    for r in rows:
        placed = False
        # Look back at open groups (most recent first) for a compatible neighbour.
        for g in reversed(groups):
            end = max(x["last_seen_timestamp"] for x in g)
            if r["first_seen_timestamp"] - end > gap_s:
                continue
            if all(_compatible(r["damage_class"], x["damage_class"], crack_group) for x in g):
                g.append(r)
                placed = True
                break
        if not placed:
            groups.append([r])

    merged = []
    for g in groups:
        rep = max(g, key=lambda x: (_SEVERITY_RANK.get(x["severity"], 0), x.get("total_track_frames") or 0,
                                    x.get("max_confidence") or 0))
        row = dict(rep)
        row["first_seen_timestamp"] = min(x["first_seen_timestamp"] for x in g)
        row["last_seen_timestamp"] = max(x["last_seen_timestamp"] for x in g)
        if "first_frame" in row:
            row["first_frame"] = min(x["first_frame"] for x in g)
            row["last_frame"] = max(x["last_frame"] for x in g)
        if "total_track_frames" in row:
            row["total_track_frames"] = int(sum(x["total_track_frames"] for x in g))
        row["merged_defect_ids"] = "+".join(str(x["defect_id"]) for x in sorted(g, key=lambda x: x["defect_id"]))
        merged.append(row)
    out = pd.DataFrame(merged, columns=[*df.columns, *(["merged_defect_ids"] if "merged_defect_ids" not in df else [])])
    return out.sort_values("defect_id").reset_index(drop=True)
