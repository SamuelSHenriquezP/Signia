"""
Fast HTTP-Range downloader for the official LSC50 dataset on Figshare
(DOI: 10.6084/m9.figshare.27383016, LANDMARKS.zip).

Downloads BODY_LANDMARKS (52 MB) + HANDS_LANDMARKS (68 MB) for all 50 LSC signs
and all 5 real Colombian signers (1,000 clips) directly without downloading the
entire 2.64 GB archive, and optionally supports --include-face for FACE_LANDMARKS.
"""

from __future__ import annotations

import argparse
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

import requests

FIGSHARE_LANDMARKS_URL = "https://ndownloader.figshare.com/files/50117670"


def _read_central_directory(session: requests.Session, url: str) -> Tuple[str, List[Tuple[str, int, int, int]]]:
    r0 = session.get(url, headers={"Range": "bytes=0-0"}, allow_redirects=True, timeout=30)
    r0.raise_for_status()
    final_url = r0.url
    total_size = int(r0.headers["Content-Range"].split("/")[-1])

    tail_start = max(0, total_size - 65536)
    tail = session.get(final_url, headers={"Range": f"bytes={tail_start}-{total_size - 1}"}, timeout=30).content
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise RuntimeError("Could not locate ZIP End of Central Directory")
    cd_size, cd_off = struct.unpack_from("<II", tail, eocd + 12)

    cd = session.get(final_url, headers={"Range": f"bytes={cd_off}-{cd_off + cd_size - 1}"}, timeout=60).content
    entries: List[Tuple[str, int, int, int]] = []
    pos = 0
    while pos < len(cd) - 46 and cd[pos : pos + 4] == b"PK\x01\x02":
        comp_method = struct.unpack_from("<H", cd, pos + 10)[0]
        comp_sz, _uncomp_sz, nlen, elen, clen = struct.unpack_from("<IIHHH", cd, pos + 20)
        local_off = struct.unpack_from("<I", cd, pos + 42)[0]
        name = cd[pos + 46 : pos + 46 + nlen].decode("utf-8", "ignore")
        if name.endswith(".csv"):
            entries.append((name, local_off, comp_sz, comp_method))
        pos += 46 + nlen + elen + clen
    return final_url, entries


def _download_batch(
    final_url: str,
    batch: List[Tuple[str, int, int, int]],
    out_root: Path,
) -> int:
    """Downloads a contiguous byte span covering `batch` in one HTTP Range request."""
    if not batch:
        return 0
    batch_sorted = sorted(batch, key=lambda e: e[1])
    span_start = batch_sorted[0][1]
    last_name, last_off, last_csz, _ = batch_sorted[-1]
    span_end = last_off + 30 + len(last_name.encode("utf-8")) + 256 + last_csz

    resp = requests.get(
        FIGSHARE_LANDMARKS_URL,
        headers={"Range": f"bytes={span_start}-{span_end}"},
        allow_redirects=True,
        timeout=120,
    )
    resp.raise_for_status()
    buf = resp.content

    written = 0
    for name, loff, csz, comp_method in batch_sorted:
        rel = loff - span_start
        lnlen, lelen = struct.unpack_from("<HH", buf, rel + 26)
        data_start = rel + 30 + lnlen + lelen
        comp_data = buf[data_start : data_start + csz]
        raw = zlib.decompress(comp_data, -15) if comp_method == 8 else comp_data

        dest = out_root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
        written += 1
    return written


def download_lsc50(
    out_root: Path,
    include_face: bool = False,
    max_classes: int = 50,
    workers: int = 4,
) -> None:
    session = requests.Session()
    print("Reading LSC50 LANDMARKS.zip directory from Figshare...")
    final_url, all_entries = _read_central_directory(session, FIGSHARE_LANDMARKS_URL)

    wanted: List[Tuple[str, int, int, int]] = []
    for entry in all_entries:
        name = entry[0]
        is_body = name.startswith("LANDMARKS/BODY_LANDMARKS/")
        is_hands = name.startswith("LANDMARKS/HANDS_LANDMARKS/")
        is_face = name.startswith("LANDMARKS/FACE_LANDMARKS/")
        if not (is_body or is_hands or (include_face and is_face)):
            continue
        stem = Path(name).stem
        parts = stem.split("_")
        if len(parts) >= 3 and parts[0].isdigit():
            if int(parts[0]) >= max_classes:
                continue
        if (out_root / name).exists():
            continue
        wanted.append(entry)

    if not wanted:
        print(f"All requested LSC50 CSV files already exist in {out_root}.")
        return

    wanted.sort(key=lambda e: e[1])
    total_mb = sum(e[2] for e in wanted) / (1024 * 1024)
    print(f"Downloading {len(wanted)} CSV files ({total_mb:.2f} MB compressed) using {workers} threads...")

    # Group contiguous entries into ~4 MB HTTP Range batches
    batches: List[List[Tuple[str, int, int, int]]] = []
    cur: List[Tuple[str, int, int, int]] = []
    cur_start = -1
    for e in wanted:
        if not cur:
            cur = [e]
            cur_start = e[1]
            continue
        prev = cur[-1]
        gap = e[1] - (prev[1] + prev[2])
        span = (e[1] + e[2]) - cur_start
        if gap > 256 * 1024 or span > 4 * 1024 * 1024 or len(cur) >= 80:
            batches.append(cur)
            cur = [e]
            cur_start = e[1]
        else:
            cur.append(e)
    if cur:
        batches.append(cur)

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_download_batch, final_url, b, out_root) for b in batches]
        for fut in as_completed(futs):
            done += fut.result()
            if done % 250 == 0 or done == len(wanted):
                print(f"  Downloaded {done}/{len(wanted)} CSVs...")

    print(f"LSC50 download complete -> {out_root / 'LANDMARKS'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official LSC50 landmarks from Figshare")
    parser.add_argument("--out-dir", type=Path, default=Path("training/data/lsc50"))
    parser.add_argument("--include-face", action="store_true", help="Also download FACE_LANDMARKS (~2.5 GB)")
    parser.add_argument("--max-classes", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    download_lsc50(
        out_root=args.out_dir,
        include_face=args.include_face,
        max_classes=args.max_classes,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
