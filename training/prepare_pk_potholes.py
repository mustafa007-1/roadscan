"""Pakistan road-anomaly dataset (Zenodo 13832363, CC BY 4.0) -> pothole test set (D40).

Images and videos collected at sites in Pakistan with mobile and surveillance
cameras, with YOLO labels for five classes (accidents, vehicle fire, fighting,
snatching, potholes). Only the pothole images are used, as a **test set** for
how the models transfer to Pakistani roads; nothing here is used for training.

    python training/prepare_pk_potholes.py download --out data/raw/pk_anomaly
    python training/prepare_pk_potholes.py convert --src data/raw/pk_anomaly/extracted \
        --out data/processed/pk_potholes          # add --class-id N if names are missing

Credit: "Comprehensive Dataset for Detecting Road Anomalies in Diverse Real-World
Situations", Quaid-e-Awam University of Engineering, Science and Technology, Zenodo
(2024), https://zenodo.org/records/13832363, CC BY 4.0.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import _bootstrap  # noqa: F401

from download_rdd2022 import download, md5sum
from roadscan.datasets.yolo_subset import extract_class

URL = "https://zenodo.org/records/13832363/files/Road_Anomaly_Dataset.zip?download=1"
MD5 = "f8feea5c9829d62d7f4a67222fee97c2"
CREDIT = ("Data: 'Comprehensive Dataset for Detecting Road Anomalies in Diverse Real-World Situations', "
          "Quaid-e-Awam University of Engineering, Science and Technology, Zenodo record 13832363, CC BY 4.0.")


def cmd_download(out: Path) -> None:
    archive = out / "Road_Anomaly_Dataset.zip"
    if not (archive.exists() and md5sum(archive) == MD5):
        print("Downloading Road_Anomaly_Dataset.zip (about 1.8 GB) from Zenodo")
        download(URL, archive, None)
        digest = md5sum(archive)
        if digest != MD5:
            raise SystemExit(f"MD5 mismatch ({digest} != {MD5}): delete {archive} and run again")
    print("MD5 OK")
    extracted = out / "extracted"
    if not extracted.exists():
        with zipfile.ZipFile(archive) as zf:
            for m in zf.namelist():
                if not str((extracted / m).resolve()).startswith(str(extracted.resolve())):
                    raise SystemExit(f"Unsafe path in archive: {m}")
            zf.extractall(extracted)
    (out / "CREDIT.txt").write_text(CREDIT + "\n")
    print(f"Extracted to {extracted}\n{CREDIT}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--out", default="data/raw/pk_anomaly")
    c = sub.add_parser("convert")
    c.add_argument("--src", default="data/raw/pk_anomaly/extracted")
    c.add_argument("--out", default="data/processed/pk_potholes")
    c.add_argument("--class-name", default="pothole")
    c.add_argument("--class-id", type=int)
    a = p.parse_args()
    if a.cmd == "download":
        cmd_download(Path(a.out))
    else:
        print(json.dumps(extract_class(a.src, a.out, a.class_name, a.class_id, "D40"), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
