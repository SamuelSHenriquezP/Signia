"""
Downloads and extracts the official LSC5 dataset (Universidad de Antioquia,
Figshare DOI: 10.6084/m9.figshare.33311781, CC BY 4.0) containing 1,500
multi-view MediaPipe Holistic .npy clips across 4 Colombian signers and 3 angles.
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import requests

LSC5_LANDMARKS_URL = "https://ndownloader.figshare.com/files/67738527"


def download_lsc5(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / "landmarks.zip"
    marker = out_dir / ".extracted_ok"

    if marker.exists():
        print(f"LSC5 already extracted in {out_dir}")
        return

    if not zip_path.exists():
        print(f"Downloading LSC5 landmarks.zip (~507 MB) -> {zip_path} ...")
        with requests.get(LSC5_LANDMARKS_URL, stream=True, allow_redirects=True, timeout=120) as r:
            r.raise_for_status()
            total = int(r.headers.get("Content-Length", 0))
            downloaded = 0
            next_report = 50 * 1024 * 1024
            with zip_path.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    f.write(chunk)
                    downloaded += len(chunk)
                    if downloaded >= next_report:
                        mb = downloaded / (1024 * 1024)
                        tot_mb = total / (1024 * 1024) if total else 507.6
                        print(f"  Downloaded {mb:.1f} / {tot_mb:.1f} MB ...", flush=True)
                        next_report += 50 * 1024 * 1024
        print("Download complete. Extracting .npy files ...", flush=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)

    zip_path.unlink(missing_ok=True)
    marker.write_text("ok", encoding="utf-8")
    npy_count = len(list(out_dir.rglob("*.npy")))
    print(f"LSC5 extracted successfully: {npy_count} .npy clips in {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download LSC5 Holistic landmarks from Figshare")
    parser.add_argument("--out-dir", type=Path, default=Path("training/data/lsc5"))
    args = parser.parse_args()
    download_lsc5(args.out_dir)


if __name__ == "__main__":
    main()
