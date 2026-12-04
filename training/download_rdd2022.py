"""Download RDD2022 from FigShare (official mirror), verify it, and extract selected countries.

The per-country links on the CRDDC Amazon S3 bucket listed in the sekilab README no longer
serve files (they return an error page, which `wget` saves as a broken "zip"). The dataset
authors also publish RDD2022 on FigShare (article 21431547) as one archive:

    RDD2022_released_through_CRDDC2022.zip   13,264,172,619 bytes   MD5 b62bd51d2ffcfaa76c60f234f0cc2bb3

This script:
  1. downloads it with resume support (re-run after a disconnect to continue),
  2. checks the size and MD5 before trusting the file,
  3. extracts only the countries you ask for (including country zips nested inside the archive),
  4. optionally deletes the 13 GB archive afterwards to free disk space.

    # Japan + India + Czech + United States (about 2.2 GB extracted)
    python training/download_rdd2022.py --countries Japan India Czech United_States

    # everything (needs ~30 GB free disk)
    python training/download_rdd2022.py --countries all

Nothing is downloaded unless you run this script. On Colab, keep the archive on the local
disk (/content), not on Google Drive (the free Drive quota is 15 GB).
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import _bootstrap  # noqa: F401

FIGSHARE_URL = "https://ndownloader.figshare.com/files/38030910"
EXPECTED_SIZE = 13_264_172_619
EXPECTED_MD5 = "b62bd51d2ffcfaa76c60f234f0cc2bb3"
COUNTRIES = ("Japan", "India", "Czech", "Norway", "United_States", "China_MotorBike", "China_Drone")
CHUNK = 8 * 1024 * 1024


def download(url: str, dest: Path, expected_size: int | None, retries: int = 20) -> Path:
    """Download with HTTP Range resume. Raises if the server returns something that is not the file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        have = dest.stat().st_size if dest.exists() else 0
        if expected_size and have == expected_size:
            return dest
        if expected_size and have > expected_size:
            print(f"{dest} is larger than expected ({have} > {expected_size}); starting over")
            dest.unlink()
            have = 0
        req = urllib.request.Request(url, headers={"User-Agent": "roadscan-downloader/1.0"})
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                ctype = resp.headers.get("Content-Type", "")
                if "text/html" in ctype or "xml" in ctype:
                    raise RuntimeError(f"Server returned {ctype} instead of the archive (link broken or blocked)")
                if have and resp.status != 206:  # server ignored the Range header: restart cleanly
                    have = 0
                mode = "ab" if have else "wb"
                total = expected_size or (have + int(resp.headers.get("Content-Length", 0) or 0))
                done, t0, last = have, time.time(), 0.0
                with open(dest, mode) as fh:
                    while True:
                        block = resp.read(CHUNK)
                        if not block:
                            break
                        fh.write(block)
                        done += len(block)
                        now = time.time()
                        if now - last > 5:
                            speed = (done - have) / max(now - t0, 1e-6) / 1e6
                            pct = f"{100 * done / total:5.1f}%" if total else ""
                            print(f"  {done / 1e9:6.2f} GB {pct}  {speed:5.1f} MB/s", flush=True)
                            last = now
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            print(f"Download interrupted ({exc}); retry {attempt}/{retries} in 10 s ...", file=sys.stderr)
            time.sleep(10)
            continue
        if not expected_size or dest.stat().st_size == expected_size:
            return dest
        print(f"Incomplete ({dest.stat().st_size} of {expected_size} bytes); resuming ...", file=sys.stderr)
    raise RuntimeError(f"Download failed after {retries} attempts; re-run the script to resume.")


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _matches(name: str, wanted: set[str]) -> bool:
    """True if a zip member belongs to one of the wanted countries (folder or nested-zip name)."""
    parts = [p.lower() for p in Path(name).parts]
    for country in wanted:
        c = country.lower()
        for p in parts:
            stem = p[:-4] if p.endswith(".zip") else p
            # "Japan", "RDD2022_Japan", "Japan_train" ... but "China_Drone" never matches "China_MotorBike"
            if stem == c or stem.endswith("_" + c) or stem.startswith(c + "_"):
                return True
    return False


def extract(archive: Path, out_dir: Path, countries: list[str] | None) -> list[str]:
    """Extract wanted countries; nested country zips are extracted too. Returns the countries found."""
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = None if countries is None else set(countries)
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        members = names if wanted is None else [n for n in names if _matches(n, wanted)]
        if wanted is not None and not members:
            top = sorted({Path(n).parts[0] for n in names})[:20]
            raise RuntimeError(f"No members for {sorted(wanted)} in {archive.name}. Top-level entries: {top}")
        print(f"Extracting {len(members)} of {len(names)} entries from {archive.name} ...")
        for n in members:
            z.extract(n, out_dir)
    # Nested archives (e.g. RDD2022_Japan.zip inside the big zip): extract next to themselves, then delete.
    for nested in sorted(out_dir.rglob("*.zip")):
        if wanted is not None and not _matches(nested.name, wanted) and not _matches(str(nested.relative_to(out_dir)), wanted):
            continue
        print(f"  unpacking nested {nested.relative_to(out_dir)}")
        with zipfile.ZipFile(nested) as z:
            z.extractall(nested.parent)
        nested.unlink()
    found = sorted({c for c in COUNTRIES if any(_matches(str(p.relative_to(out_dir)), {c}) for p in out_dir.rglob("*.xml"))})
    return found


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--countries", nargs="+", default=["Japan", "India", "Czech", "United_States"],
                   help=f"any of {', '.join(COUNTRIES)}, or 'all'")
    p.add_argument("--archive", default="data/raw/zips/RDD2022_released_through_CRDDC2022.zip")
    p.add_argument("--out", default="data/raw/RDD2022")
    p.add_argument("--skip-md5", action="store_true", help="skip the MD5 check (size is still checked)")
    p.add_argument("--delete-archive", action="store_true", help="delete the 13 GB archive after extraction")
    args = p.parse_args()

    countries = None if [c.lower() for c in args.countries] == ["all"] else args.countries
    if countries:
        unknown = [c for c in countries if c not in COUNTRIES]
        if unknown:
            raise SystemExit(f"Unknown countries {unknown}; choose from {list(COUNTRIES)} or 'all'")
    archive = Path(args.archive)
    free = shutil.disk_usage(archive.parent if archive.parent.exists() else Path(".")).free
    need = EXPECTED_SIZE - (archive.stat().st_size if archive.exists() else 0) + 3e9
    if free < need:
        raise SystemExit(f"Not enough disk space: {free / 1e9:.1f} GB free, about {need / 1e9:.1f} GB needed.")

    print(f"Downloading RDD2022 from FigShare ({EXPECTED_SIZE / 1e9:.1f} GB) to {archive} - resumable")
    download(FIGSHARE_URL, archive, EXPECTED_SIZE)
    if archive.stat().st_size != EXPECTED_SIZE:
        raise SystemExit(f"Size mismatch: {archive.stat().st_size} != {EXPECTED_SIZE}. Delete {archive} and retry.")
    if not args.skip_md5:
        print("Verifying MD5 (about a minute) ...")
        digest = md5sum(archive)
        if digest != EXPECTED_MD5:
            raise SystemExit(f"MD5 mismatch ({digest}); the file is corrupted. Delete {archive} and re-run.")
        print("MD5 OK")
    if not zipfile.is_zipfile(archive):
        raise SystemExit(f"{archive} is not a valid zip file. Delete it and re-run.")
    found = extract(archive, Path(args.out), countries)
    print(f"Countries with annotations now in {args.out}: {found}")
    if args.delete_archive:
        archive.unlink()
        print(f"Deleted {archive}")
    print(f"Next: python training/prepare_dataset.py inspect --rdd-root {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
