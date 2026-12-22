"""
Continuous development auto-retraining pipeline for Signia LSC.

Drop any `.jsonl` files exported/shared from the Android app ("Enviar datos a
desarrollo" or Modo Captura) into `training/data/user_feedback/` and run:

  One-shot retrain (only runs if new unseen clips exist, unless --force):
    python training/auto_retrain.py

  Continuous watch daemon (checks every 60s and auto-retrains whenever new
  phone feedback files arrive):
    python training/auto_retrain.py --watch --interval 60

Key guarantees:
- Cumulative & lossless: merges all incoming `.jsonl` files into a permanent
  deduplicated corpus (`merged_train.jsonl` / `merged_eval.jsonl`) by `clip_id`.
- Zero evaluation leakage: records marked `"split": "test_eval"` are NEVER
  included in training.
- Incremental warm-start: resumes from `training/checkpoints/signia_latest.weights.h5`
  so all 54 existing LSC signs are preserved while integrating every new user
  confirmation, correction, and taught sign.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Set, Tuple


def _record_fingerprint(rec: Dict) -> str:
    cid = str(rec.get("clip_id") or "").strip()
    if cid:
        return cid
    label = str(rec.get("label") or "").strip()
    frames = rec.get("frames") or []
    first_ts = frames[0].get("timestamp_ms", 0) if frames else 0
    last_ts = frames[-1].get("timestamp_ms", 0) if frames else 0
    raw = f"{label}|{len(frames)}|{first_ts}|{last_ts}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:12]


def merge_feedback_dir(feedback_dir: Path) -> Tuple[Path, Path, Dict[str, Dict]]:
    """Merges and deduplicates all incoming JSONL files in `feedback_dir`."""
    feedback_dir.mkdir(parents=True, exist_ok=True)
    train_dir = feedback_dir / "_merged_train"
    eval_dir = feedback_dir / "_merged_eval"
    train_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    train_records: Dict[str, Dict] = {}
    eval_records: Dict[str, Dict] = {}

    jsonl_files = sorted(
        p
        for p in feedback_dir.rglob("*.jsonl")
        if "_merged_train" not in p.parts and "_merged_eval" not in p.parts
    )
    for jf in jsonl_files:
        try:
            lines = jf.read_text(encoding="utf-8").splitlines()
        except Exception as exc:
            print(f"[warn] Could not read {jf}: {exc}", flush=True)
            continue
        for line in lines:
            trimmed = line.strip()
            if not trimmed:
                continue
            try:
                rec = json.loads(trimmed)
            except Exception:
                continue
            frames = rec.get("frames")
            label = str(rec.get("label") or "").strip()
            if not label or not isinstance(frames, list) or len(frames) < 4:
                continue
            cid = _record_fingerprint(rec)
            rec["clip_id"] = cid
            split = str(rec.get("split") or "train_refs").strip().lower()
            if split == "test_eval":
                eval_records[cid] = rec
            else:
                train_records[cid] = rec

    train_out = train_dir / "corpus_train.jsonl"
    eval_out = eval_dir / "corpus_eval.jsonl"

    if train_records:
        with train_out.open("w", encoding="utf-8") as fh:
            for rec in train_records.values():
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    elif train_out.exists():
        train_out.unlink()

    if eval_records:
        with eval_out.open("w", encoding="utf-8") as fh:
            for rec in eval_records.values():
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    elif eval_out.exists():
        eval_out.unlink()

    return train_dir, eval_dir, train_records


def load_state(state_path: Path) -> Dict:
    if not state_path.exists():
        return {"trained_clip_ids": [], "runs": []}
    try:
        return json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return {"trained_clip_ids": [], "runs": []}


def save_state(state_path: Path, state: Dict) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def run_once(args: argparse.Namespace) -> bool:
    train_dir, _eval_dir, train_records = merge_feedback_dir(args.feedback_dir)
    state = load_state(args.state_file)
    seen_ids: Set[str] = set(state.get("trained_clip_ids", []))
    new_ids = [cid for cid in train_records if cid not in seen_ids]

    print(
        f"[auto_retrain] Corpus: {len(train_records)} train clips "
        f"({len(new_ids)} new since last run).",
        flush=True,
    )
    if not args.force and len(new_ids) < args.min_new:
        print(
            f"[auto_retrain] Need at least {args.min_new} new clip(s) to retrain "
            "(pass --force to retrain anyway).",
            flush=True,
        )
        return False

    cmd: List[str] = [
        sys.executable,
        str(Path("training/train.py")),
        "--lsc50-dir",
        str(args.lsc50_dir),
        "--lsc5-dir",
        str(args.lsc5_dir),
        "--final-all-signers",
        "--epochs",
        str(args.epochs),
        "--aug-copies",
        str(args.aug_copies),
        "--checkpoint-out",
        str(args.checkpoint),
    ]
    if train_records:
        cmd.extend(["--jsonl-dir", str(train_dir)])
    if args.checkpoint.exists():
        cmd.extend(["--resume-checkpoint", str(args.checkpoint)])

    print(f"[auto_retrain] Launching: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        print(f"[auto_retrain] Retrain failed with exit code {proc.returncode}", flush=True)
        return False

    updated_seen = sorted(seen_ids.union(train_records.keys()))
    new_labels = sorted({str(train_records[cid].get("label", "")) for cid in new_ids})
    state["trained_clip_ids"] = updated_seen
    state.setdefault("runs", []).append(
        {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "new_clips": len(new_ids),
            "total_feedback_clips": len(train_records),
            "new_labels": new_labels,
        }
    )
    save_state(args.state_file, state)
    print(
        f"[auto_retrain] Retrain complete! Model updated in assets/ml/model.tflite "
        f"(+{len(new_ids)} new clips, labels: {new_labels}).",
        flush=True,
    )
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Continuous auto-retraining pipeline for Signia user feedback JSONL files"
    )
    parser.add_argument(
        "--feedback-dir",
        type=Path,
        default=Path("training/data/user_feedback"),
        help="Folder where phone-exported .jsonl files are placed",
    )
    parser.add_argument("--lsc50-dir", type=Path, default=Path("training/data/lsc50"))
    parser.add_argument("--lsc5-dir", type=Path, default=Path("training/data/lsc5"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("training/checkpoints/signia_latest.weights.h5"),
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=Path("training/reports/retrain_state.json"),
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--aug-copies", type=int, default=8)
    parser.add_argument("--min-new", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--watch", action="store_true", help="Continuously watch feedback-dir")
    parser.add_argument("--interval", type=int, default=60, help="Watch poll interval in seconds")
    args = parser.parse_args()

    args.feedback_dir.mkdir(parents=True, exist_ok=True)
    if not args.watch:
        run_once(args)
        return

    print(
        f"[auto_retrain] Watching {args.feedback_dir} every {args.interval}s "
        f"(min_new={args.min_new}). Press Ctrl+C to stop.",
        flush=True,
    )
    while True:
        try:
            run_once(args)
            time.sleep(max(5, args.interval))
        except KeyboardInterrupt:
            print("\n[auto_retrain] Stopped.", flush=True)
            break


if __name__ == "__main__":
    main()
