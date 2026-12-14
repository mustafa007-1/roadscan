"""Download Islamabad street-level sequences from Mapillary (images CC BY-SA 4.0).

Needs a free Mapillary access token: sign in at mapillary.com -> Dashboard ->
Developers -> Register application -> copy the "Client Token" (starts with MLY|).

    # 1) list the longest sequences in an area (default: Islamabad)
    python training/download_mapillary.py find --token "MLY|..." --min-images 80

    # 2) download chosen sequences: frames + GPS + attribution + stitched video
    python training/download_mapillary.py fetch --token "MLY|..." --sequences SEQ1 SEQ2 \
        --out data/mapillary_islamabad

Each sequence ends up in data/mapillary_islamabad/<route>/ (see roadscan/datasets/mapillary.py).
Frames can be annotated (CVAT/Roboflow) and then go through prepare_local.py exactly
like the team's own dashcam frames; the stitched video + gps_video.csv go into
`python -m roadscan analyze`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import _bootstrap  # noqa: F401

from roadscan.datasets.mapillary import (
    ISLAMABAD_BBOX,
    LICENSE,
    auto_fps,
    order_images,
    parse_image,
    pick_sequences,
    route_name,
    stitch_video,
    tiles,
    write_sequence_csvs,
)

API = "https://graph.mapillary.com"
FIELDS = "id,captured_at,computed_geometry,geometry,sequence,is_pano,thumb_2048_url,creator"


def get_json(url: str, retries: int = 5) -> dict:
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "roadscan/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")[:300]
            if exc.code in (401, 403):
                raise SystemExit(f"Mapillary refused the token (HTTP {exc.code}): {body}") from exc
            if exc.code == 400 and ("OAuthException" in body or '"code":190' in body):
                raise SystemExit("Mapillary could not read the access token (OAuthException 190). "
                                 "Pass your real client token, e.g. --token 'MLY|1234...|abcd...' "
                                 f"(not the placeholder). Server said: {body}") from exc
            if exc.code == 400:
                raise RuntimeError(f"Bad request (HTTP 400): {body}") from exc
            wait = 5 * attempt
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            wait = 5 * attempt
            print(f"  network error {exc}; retry in {wait}s", file=sys.stderr)
        time.sleep(wait)
    raise RuntimeError(f"Request failed after {retries} attempts")


def token_of(args) -> str:
    tok = args.token or os.environ.get("MAPILLARY_TOKEN")
    if not tok:
        raise SystemExit("Pass --token 'MLY|...' or set MAPILLARY_TOKEN")
    return tok


def cmd_find(args) -> int:
    tok = token_of(args)
    bbox = tuple(args.bbox) if args.bbox else ISLAMABAD_BBOX
    images, cells = [], tiles(bbox, args.step)
    print(f"Scanning {len(cells)} tiles in bbox {bbox} ...")
    for k, (a, b, c, d) in enumerate(cells, 1):
        q = urllib.parse.urlencode(
            {"access_token": tok, "fields": "id,captured_at,geometry,sequence,is_pano", "bbox": f"{a},{b},{c},{d}", "limit": 2000}
        )
        try:
            recs = get_json(f"{API}/images?{q}").get("data", [])
        except RuntimeError as exc:
            print(f"  tile {k}: {exc}", file=sys.stderr)
            continue
        images += [im for im in (parse_image(r) for r in recs) if im]
        if k % 25 == 0:
            print(f"  {k}/{len(cells)} tiles, {len(images)} images so far")
    seqs = pick_sequences(images, args.min_images, args.max_sequences)
    first_pos = {}
    for im in images:
        first_pos.setdefault(im.sequence, im)
    print(f"\nFound {len(images)} images; longest non-panoramic sequences (>= {args.min_images} images in the area):")
    for s, n in seqs:
        im = first_pos[s]
        print(f"  {s}  {n:4d} images  starts near {im.lat:.5f},{im.lon:.5f}  https://www.mapillary.com/app/?pKey={im.id}")
    if not seqs:
        print("  none - lower --min-images or widen --bbox")
    print("\nOpen the links, keep sequences filmed forward-facing from a vehicle, then run 'fetch'.")
    return 0


def sequence_images(tok: str, seq: str) -> list:
    q = urllib.parse.urlencode({"access_token": tok, "sequence_id": seq})
    ids = [r["id"] for r in get_json(f"{API}/image_ids?{q}").get("data", [])]
    out = []
    for i in range(0, len(ids), 50):
        chunk = ids[i : i + 50]
        q = urllib.parse.urlencode({"access_token": tok, "image_ids": ",".join(chunk), "fields": FIELDS})
        try:
            recs = get_json(f"{API}/images?{q}").get("data", [])
        except RuntimeError:  # fall back to one request per image
            recs = []
            for iid in chunk:
                q1 = urllib.parse.urlencode({"access_token": tok, "fields": FIELDS})
                recs.append(get_json(f"{API}/{iid}?{q1}"))
        out += [im for im in (parse_image(r) for r in recs) if im]
    return order_images(out)


def download_file(url: str, dest: Path) -> bool:
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                dest.write_bytes(resp.read())
            return True
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(3 * (attempt + 1))
    return False


def cmd_fetch(args) -> int:
    tok = token_of(args)
    root = Path(args.out)
    summary = []
    for seq in args.sequences:
        images = sequence_images(tok, seq)
        if args.max_frames:
            images = images[: args.max_frames]
        route = route_name(seq)
        seq_dir = root / route
        frames_dir = seq_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        print(f"{seq} -> {seq_dir}: {len(images)} images")
        kept, names = [], []
        for k, im in enumerate(images):
            if im.is_pano or not im.url:
                continue
            name = f"{route}__{k:05d}.jpg"
            dest = frames_dir / name
            if dest.exists() or download_file(im.url, dest):
                kept.append(im)
                names.append(name)
            if (k + 1) % 50 == 0:
                print(f"  {k + 1}/{len(images)}")
        if not kept:
            print("  nothing downloaded (panoramic or no thumbnails) - skipped")
            continue
        fps = args.fps or auto_fps(kept)
        write_sequence_csvs(kept, names, seq_dir, fps)
        vid = stitch_video([frames_dir / n for n in names], seq_dir / "video.mp4", fps, args.width)
        info = {"sequence": seq, "route": route, "frames": len(kept), "video": vid, "license": LICENSE,
                "start": kept[0].captured_at_ms, "end": kept[-1].captured_at_ms}
        (seq_dir / "sequence.json").write_text(json.dumps(info, indent=2))
        summary.append(info)
    print(json.dumps(summary, indent=2))
    print(f"\nImages: Mapillary contributors, {LICENSE}. Keep ATTRIBUTION.csv with any frames you publish.")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("find")
    f.add_argument("--token")
    f.add_argument("--bbox", nargs=4, type=float, metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"))
    f.add_argument("--step", type=float, default=0.01, help="tile size in degrees (the API limits bbox size)")
    f.add_argument("--min-images", type=int, default=60)
    f.add_argument("--max-sequences", type=int, default=10)
    g = sub.add_parser("fetch")
    g.add_argument("--token")
    g.add_argument("--sequences", nargs="+", required=True)
    g.add_argument("--out", default="data/mapillary_islamabad")
    g.add_argument("--fps", type=float, default=0.0, help="stitched video frame rate (0 = match real capture interval)")
    g.add_argument("--width", type=int, default=1280)
    g.add_argument("--max-frames", type=int)
    a = p.parse_args()
    return cmd_find(a) if a.cmd == "find" else cmd_fetch(a)


if __name__ == "__main__":
    raise SystemExit(main())
