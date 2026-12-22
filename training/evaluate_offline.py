"""
Rigorous zero-leakage offline evaluation & error-diagnosis script for Signia LSC.

Measures real detector behavior (not just raw argmax!):
- Applies exact per-class `threshold` and `min_margin` from `assets/ml/labels.json`
- Separates test recordings strictly from reference/training recordings:
  * Supports `--test-jsonl-dir` (user's own held-out test recordings)
  * Or evaluates strictly on held-out participants from LSC50 + LSC5
- Reports:
  1. Overall accepted accuracy, raw top-1 accuracy, macro F1, and NINGUNA FPR
  2. Exact **Blank Gestures** (signs rejected as blank: predicted NINGUNA, below threshold, or low margin)
  3. Exact **Confusion Pairs** (signs emitted as the wrong class: Actual -> Predicted)
  4. Optional `--portrait-closeup` stress test simulating mobile selfie framing (480x640, 1.35x zoom)
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report

from dataset import (
    SignSample,
    generate_synthetic_lsc_dataset,
    load_jsonl_captures,
    load_lsc5_landmarks_dir,
    load_lsc50_landmarks_dir,
)
from features import FEATURE_DIM, SEQUENCE_LENGTH, extract_sequence_features
from train import split_by_participant


def _simulate_portrait_closeup(sample: SignSample, zoom: float = 1.35) -> SignSample:
    frames = []
    for f in sample.frames:
        pf = copy.deepcopy(f)
        pf.width, pf.height = 480, 640
        for arr in (pf.pose, pf.left_hand, pf.right_hand):
            if arr is not None:
                arr[:, 0] = (arr[:, 0] - 0.5) * zoom + 0.5
                arr[:, 1] = (arr[:, 1] - 0.35) * zoom + 0.44
                arr[:, 2] = arr[:, 2] * (zoom * 0.72)
        if pf.pose is not None and len(pf.pose) >= 25:
            pf.pose[23, 3] = 0.0
            pf.pose[24, 3] = 0.0
        frames.append(pf)
    return SignSample(
        label=sample.label,
        participant_id=sample.participant_id,
        frames=frames,
        source=f"{sample.source}_closeup",
    )


def _apply_decision_rules(
    probs: np.ndarray,
    thresholds: List[float],
    none_idx: int,
    min_margin: float,
) -> Tuple[int, str, float, float]:
    """Mirrors SignDecisionEngine's exact threshold + margin rejection rules.
    Returns (emitted_idx_or_none, reason, top_prob, margin)."""
    order = np.argsort(probs)[::-1]
    best_idx = int(order[0])
    best_p = float(probs[best_idx])
    second_p = float(probs[int(order[1])]) if len(order) > 1 else 0.0
    margin = best_p - second_p

    if best_idx == none_idx:
        return none_idx, "predicted_ninguna", best_p, margin
    if best_p < thresholds[best_idx]:
        return none_idx, "below_threshold", best_p, margin
    if margin < min_margin:
        return none_idx, "low_margin", best_p, margin
    return best_idx, "accepted", best_p, margin


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict zero-leakage offline audit for Signia LSC")
    parser.add_argument("--model", type=Path, default=Path("assets/ml/model.tflite"))
    parser.add_argument("--labels", type=Path, default=Path("assets/ml/labels.json"))
    parser.add_argument("--lsc50-dir", type=Path, default=Path("training/data/lsc50"))
    parser.add_argument("--lsc5-dir", type=Path, default=Path("training/data/lsc5"))
    parser.add_argument(
        "--test-jsonl-dir",
        type=Path,
        default=None,
        help="Strictly held-out folder of user test .jsonl captures (never mixed with references)",
    )
    parser.add_argument(
        "--portrait-closeup",
        action="store_true",
        help="Stress-test with simulated close-up mobile portrait framing (480x640, 1.35x zoom)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-report",
        type=Path,
        default=Path("training/reports/diagnostic_audit.json"),
    )
    args = parser.parse_args()

    labels_meta = json.loads(args.labels.read_text(encoding="utf-8"))
    labels = [item["name"] for item in labels_meta["labels"]]
    thresholds = [float(item.get("threshold", labels_meta.get("default_threshold", 0.50))) for item in labels_meta["labels"]]
    none_idx = int(labels_meta.get("none_index", 0))
    min_margin = float(labels_meta.get("min_margin", 0.12))
    label_to_idx = {name: i for i, name in enumerate(labels)}

    interpreter = tf.lite.Interpreter(model_path=str(args.model), num_threads=4)
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]

    assert tuple(in_det["shape"]) == (1, SEQUENCE_LENGTH, FEATURE_DIM), (
        f"Unexpected input shape: {in_det['shape']}"
    )
    assert int(out_det["shape"][-1]) == len(labels), (
        f"Output classes {out_det['shape'][-1]} != labels {len(labels)}"
    )

    test_s: List[SignSample] = []
    if args.test_jsonl_dir and args.test_jsonl_dir.exists():
        jsonl_files = sorted(args.test_jsonl_dir.rglob("*.jsonl"))
        test_s = load_jsonl_captures(jsonl_files)
        dataset_name = f"user_heldout_jsonl ({len(jsonl_files)} files)"
    else:
        samples: List[SignSample] = []
        if args.lsc50_dir.exists() and (args.lsc50_dir / "LANDMARKS" / "BODY_LANDMARKS").exists():
            samples.extend(load_lsc50_landmarks_dir(args.lsc50_dir, seed=args.seed))
        if args.lsc5_dir.exists():
            samples.extend(load_lsc5_landmarks_dir(args.lsc5_dir, include_face=False, seed=args.seed))
        if not samples:
            samples = generate_synthetic_lsc_dataset(
                num_participants=12, samples_per_class_per_participant=4, seed=args.seed
            )
            dataset_name = "synthetic"
        else:
            dataset_name = "LSC50+LSC5_heldout"
        _, _, test_s = split_by_participant(samples, seed=args.seed)

    test_s = [s for s in test_s if s.label in label_to_idx]
    if args.portrait_closeup:
        test_s = [_simulate_portrait_closeup(s) for s in test_s]
        dataset_name += "_portrait_closeup"

    y_true: List[int] = []
    y_raw_pred: List[int] = []
    y_decided: List[int] = []
    latencies_ms: List[float] = []

    blanks_by_sign: Dict[str, Counter] = defaultdict(Counter)
    totals_by_sign: Counter = Counter()
    confusion_pairs: Counter = Counter()
    blank_reason_counts: Counter = Counter()

    for s in test_s:
        x = extract_sequence_features(s.frames, target_length=SEQUENCE_LENGTH)[None, :, :]
        t0 = time.perf_counter()
        interpreter.set_tensor(in_det["index"], x.astype(np.float32))
        interpreter.invoke()
        probs = interpreter.get_tensor(out_det["index"])[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        gt_idx = label_to_idx[s.label]
        raw_idx = int(np.argmax(probs))
        dec_idx, reason, best_p, margin = _apply_decision_rules(
            probs, thresholds, none_idx, min_margin
        )

        y_true.append(gt_idx)
        y_raw_pred.append(raw_idx)
        y_decided.append(dec_idx)
        totals_by_sign[s.label] += 1

        if gt_idx != none_idx:
            if dec_idx == none_idx:
                blanks_by_sign[s.label][reason] += 1
                blank_reason_counts[reason] += 1
            elif dec_idx != gt_idx:
                confusion_pairs[(s.label, labels[dec_idx])] += 1

    y_true_arr = np.asarray(y_true)
    y_raw_arr = np.asarray(y_raw_pred)
    y_dec_arr = np.asarray(y_decided)

    sign_mask = y_true_arr != none_idx
    ninguna_mask = y_true_arr == none_idx

    raw_acc = float(np.mean(y_raw_arr == y_true_arr)) if len(y_true_arr) else 0.0
    decided_acc = float(np.mean(y_dec_arr == y_true_arr)) if len(y_true_arr) else 0.0
    sign_blank_rate = (
        float(np.mean(y_dec_arr[sign_mask] == none_idx)) if np.any(sign_mask) else 0.0
    )
    sign_confusion_rate = (
        float(np.mean((y_dec_arr[sign_mask] != none_idx) & (y_dec_arr[sign_mask] != y_true_arr[sign_mask])))
        if np.any(sign_mask)
        else 0.0
    )
    ninguna_fpr = float(np.mean(y_dec_arr[ninguna_mask] != none_idx)) if np.any(ninguna_mask) else 0.0

    report = classification_report(
        y_true_arr,
        y_dec_arr,
        labels=list(range(len(labels))),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )

    top_blanks = sorted(
        [
            {
                "sign": sign,
                "blanks": sum(cnt.values()),
                "total": totals_by_sign[sign],
                "blank_rate": round(sum(cnt.values()) / max(1, totals_by_sign[sign]), 3),
                "reasons": dict(cnt),
            }
            for sign, cnt in blanks_by_sign.items()
        ],
        key=lambda r: (-r["blank_rate"], -r["blanks"]),
    )[:15]

    top_confusions = [
        {"actual": a, "predicted": p, "count": c}
        for (a, p), c in confusion_pairs.most_common(15)
    ]

    summary = {
        "dataset": dataset_name,
        "held_out_participants": sorted({s.participant_id for s in test_s}),
        "test_samples": int(len(y_true)),
        "num_classes": len(labels),
        "model_size_mb": round(args.model.stat().st_size / (1024.0 * 1024.0), 3),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 3) if latencies_ms else 0.0,
        "raw_top1_accuracy": round(raw_acc, 4),
        "detector_accuracy": round(decided_acc, 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "sign_blank_rate": round(sign_blank_rate, 4),
        "sign_confusion_rate": round(sign_confusion_rate, 4),
        "ninguna_fpr": round(ninguna_fpr, 4),
        "blank_reasons": dict(blank_reason_counts),
        "top_blank_signs": top_blanks,
        "top_confusions": top_confusions,
    }

    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
