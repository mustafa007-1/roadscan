"""Brazilian highway photos with pothole masks (MIT License) -> pothole test set (D40).

    git clone --depth 1 https://github.com/biankatpas/Cracks-and-Potholes-in-Road-Images-Dataset data/raw/br_highways
    python training/prepare_br_highways.py --src data/raw/br_highways --out data/processed/br_highways
    python training/evaluate.py --weights weights/roadscan_yolo11s.pt --data data/processed/br_highways/br_highways.yaml \
        --split val --name y11s_on_br                  # add --enhance to test CLAHE + bilateral

Only potholes are labelled, so read the D40 figures (AP50 and per-class precision / recall),
not the pooled ones: crack detections on these photos would all count as false positives.

Credit: B. T. Passos, M. J. Cassaniga, A. M. R. Fernandes, K. B. Medeiros, E. Comunello,
"Cracks and Potholes in Road Images Dataset", images from DNIT (Brazil), MIT License.
"""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401

from roadscan.datasets.br_highways import convert


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default="data/raw/br_highways")
    p.add_argument("--out", default="data/processed/br_highways")
    p.add_argument("--limit", type=int, help="use only the first N photos by name (RESULTS_LOG section 17 used 735)")
    a = p.parse_args()
    print(json.dumps(convert(a.src, a.out, a.limit), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
