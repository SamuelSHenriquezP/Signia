"""
Incremental JSONL dataset merger for Signia LSC.

Safely merges any newly exported `.jsonl` files from the phone (Capture Mode or
3D Avatar Self-Learning) into a permanent master dataset without ever losing or
duplicating previous recordings.

Usage:
  python training/merge_exports.py --input path/to/signia_learned_variants.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Set


def _record_key(rec: dict) -> str:
    cid = rec.get("clip_id")
    if cid:
        return str(cid)
    raw = json.dumps(
        {
            "label": rec.get("label"),
            "participant_id": rec.get("participant_id"),
            "frame_count": len(rec.get("frames", [])),
            "first": (rec.get("frames") or [None])[0],
        },
        sort_keys=True,
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def merge_jsonl_files(input_paths: list[Path], master_path: Path) -> tuple[int, int]:
    master_path.parent.mkdir(parents=True, exist_ok=True)
    seen: Set[str] = set()
    existing_count = 0

    if master_path.exists():
        with master_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    seen.add(_record_key(rec))
                    existing_count += 1
                except json.JSONDecodeError:
                    continue

    added = 0
    with master_path.open("a", encoding="utf-8") as out_fh:
        for in_path in input_paths:
            if not in_path.exists():
                continue
            with in_path.open("r", encoding="utf-8") as in_fh:
                for line in in_fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    key = _record_key(rec)
                    if key in seen:
                        continue
                    rec["clip_id"] = key
                    out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    seen.add(key)
                    added += 1

    return added, existing_count + added


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge exported Signia JSONL clips into permanent master dataset")
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="One or more exported .jsonl files")
    parser.add_argument(
        "--master",
        type=Path,
        default=Path("training/data/user_exports/master_user_variants.jsonl"),
        help="Permanent master JSONL path",
    )
    args = parser.parse_args()
    added, total = merge_jsonl_files(args.input, args.master)
    print(f"Merged cleanly into {args.master}: +{added} new clips ({total} total unique clips).")


if __name__ == "__main__":
    main()
