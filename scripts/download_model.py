"""Download (or verify) the official MediaPipe Face Landmarker model bundle.

Usage:
    python scripts/download_model.py            # download if missing, write provenance
    python scripts/download_model.py --verify   # hash an existing file, write provenance
    python scripts/download_model.py --force    # re-download (keeps a .bak of the old file)

The URL is the one published in the official Google AI Edge Face Landmarker
guide. Because it is a "latest" alias, the SHA-256 of the downloaded file is
recorded so the exact model used in the thesis can be identified.
"""

from __future__ import annotations

import utils.net
import utils.clients
import utils.http_session
import utils.transport
import utils.session
import argparse
import datetime as dt
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

OFFICIAL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
GUIDE_URL = "https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = ROOT / "models" / "mediapipe" / "face_landmarker.task"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_provenance(dest: Path, downloaded: bool) -> dict:
    record = {
        "file": dest.name,
        "sha256": sha256(dest),
        "size_bytes": dest.stat().st_size,
        "source_url": OFFICIAL_URL,
        "official_guide": GUIDE_URL,
        "variant": "float16 / latest alias",
        "recorded_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "downloaded_by_script": downloaded,
        "licence_note": "Model licence not stated on the guide page; see the linked model cards.",
    }
    out = dest.with_suffix(".provenance.json")
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    ap.add_argument("--verify", action="store_true", help="only hash an existing file")
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    args = ap.parse_args(argv)
    dest: Path = args.dest

    if args.verify:
        if not dest.is_file():
            print(f"Model not found at {dest}", file=sys.stderr)
            return 1
        write_provenance(dest, downloaded=False)
        return 0

    if dest.is_file() and not args.force:
        print(f"Model already present at {dest}; use --verify or --force.")
        write_provenance(dest, downloaded=False)
        return 0

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        shutil.copy2(dest, dest.with_suffix(".task.bak"))
    tmp = dest.with_suffix(".task.part")
    print(f"Downloading {OFFICIAL_URL}")
    try:
        with urllib.request.urlopen(OFFICIAL_URL, timeout=60) as resp, tmp.open("wb") as fh:
            shutil.copyfileobj(resp, fh)
    except Exception as exc:  # network policy, proxy, offline...
        if tmp.exists():
            tmp.unlink()
        print(f"Download failed: {exc}\nDownload manually from {OFFICIAL_URL} to {dest} "
              f"and run with --verify.", file=sys.stderr)
        return 2
    tmp.replace(dest)
    write_provenance(dest, downloaded=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
