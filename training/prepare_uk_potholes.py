"""UK potholes dataset (Mendeley Data tp95cdvgm8, CC BY 4.0): download, convert, mix.

    # 1) download Potholes.zip (290 MB) and the front dashcam clip (96 MB), resumable
    python training/prepare_uk_potholes.py download --out data/raw/uk_potholes

    # 2) convert to YOLO with class D40, 80/20 split
    python training/prepare_uk_potholes.py convert --src data/raw/uk_potholes/extracted \
        --out data/processed/uk_potholes

    # 3) fine-tuning YAML: UK train + 4,000 replayed RDD2022 train images
    python training/prepare_uk_potholes.py mix --rdd-yaml data/processed/rdd2022_yolo/rdd2022.yaml \
        --uk data/processed/uk_potholes --out data/processed/uk_mix/uk_mix.yaml --replay 4000

The dashcam clip (Dashcam-Front.mp4) is never used for training: it is kept for
testing the full video pipeline.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import _bootstrap  # noqa: F401

from download_rdd2022 import download
from roadscan.datasets.uk_potholes import convert_uk_potholes, write_mixed_yaml

BASE = "https://data.mendeley.com/public-files/datasets/tp95cdvgm8/files"
FILES = {
    "Potholes.zip": ("6eb812d0-cf9b-46ec-bcd7-6d9fe1b8d768", 290_505_592),
    "Dashcam-Front.mp4": ("021b0ea3-9e32-4357-ac71-30ab98076f26", 96_383_988),
    "Dashcam-Rear.mp4": ("88c05e36-70a6-49ec-afb9-7426004d44eb", 93_494_153),
    "ReadMe.txt": ("5abdb93e-f20b-43ff-a26f-9c10f205e24c", 756),
}
CREDIT = (
    "Data: 'An annotated water-filled, and dry potholes dataset for deep learning applications', "
    "Mendeley Data, doi:10.17632/tp95cdvgm8.1, licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)."
)


def cmd_download(out: Path, rear: bool) -> None:
    names = ["ReadMe.txt", "Potholes.zip", "Dashcam-Front.mp4"] + (["Dashcam-Rear.mp4"] if rear else [])
    for name in names:
        file_id, size = FILES[name]
        print(f"Downloading {name} ({size / 1e6:.1f} MB)")
        download(f"{BASE}/{file_id}/file_downloaded", out / name, size)
    extracted = out / "extracted"
    if not extracted.exists():
        print("Extracting Potholes.zip ...")
        with zipfile.ZipFile(out / "Potholes.zip") as zf:
            for member in zf.namelist():
                target = (extracted / member).resolve()
                if not str(target).startswith(str(extracted.resolve())):
                    raise RuntimeError(f"Unsafe path in archive: {member}")
            zf.extractall(extracted)
    (out / "CREDIT.txt").write_text(CREDIT + "\n")
    print((out / "ReadMe.txt").read_text(errors="replace"))
    print(f"Done. Images in {extracted}; dashcam clip: {out / 'Dashcam-Front.mp4'}\n{CREDIT}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--out", default="data/raw/uk_potholes")
    d.add_argument("--rear", action="store_true", help="also download the rear dashcam clip")
    c = sub.add_parser("convert")
    c.add_argument("--src", default="data/raw/uk_potholes/extracted")
    c.add_argument("--out", default="data/processed/uk_potholes")
    c.add_argument("--val-frac", type=float, default=0.2)
    c.add_argument("--seed", type=int, default=42)
    m = sub.add_parser("mix")
    m.add_argument("--rdd-yaml", default="data/processed/rdd2022_yolo/rdd2022.yaml")
    m.add_argument("--uk", default="data/processed/uk_potholes")
    m.add_argument("--out", default="data/processed/uk_mix/uk_mix.yaml")
    m.add_argument("--replay", type=int, default=4000, help="RDD2022 training images mixed in to prevent forgetting")
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--uk-repeat", type=int, default=1, help="copies of each UK training image (balances the replay)")
    a = p.parse_args()

    if a.cmd == "download":
        cmd_download(Path(a.out), a.rear)
    elif a.cmd == "convert":
        print(json.dumps(convert_uk_potholes(a.src, a.out, a.val_frac, a.seed), indent=2))
    else:
        print(json.dumps(write_mixed_yaml(a.rdd_yaml, a.uk, a.out, a.replay, a.seed, a.uk_repeat), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
