"""
Offline verification script for the exported Signia TFLite model.
Loads `assets/ml/model.tflite` with TFLite Interpreter, benchmarks latency,
verifies input/output shapes, and evaluates accuracy & NINGUNA FPR on held-out participants.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from dataset import generate_synthetic_lsc_dataset, load_lsc50_landmarks_dir
from features import FEATURE_DIM, SEQUENCE_LENGTH, extract_sequence_features
from train import split_by_participant


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline TFLite evaluation for Signia LSC")
    parser.add_argument("--model", type=Path, default=Path("assets/ml/model.tflite"))
    parser.add_argument("--labels", type=Path, default=Path("assets/ml/labels.json"))
    parser.add_argument("--lsc50-dir", type=Path, default=Path("training/data/lsc50"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    labels_meta = json.loads(args.labels.read_text(encoding="utf-8"))
    labels = [item["name"] for item in labels_meta["labels"]]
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

    if args.lsc50_dir.exists() and (args.lsc50_dir / "LANDMARKS" / "BODY_LANDMARKS").exists():
        samples = load_lsc50_landmarks_dir(args.lsc50_dir, seed=args.seed)
        dataset_name = "LSC50_real"
    else:
        samples = generate_synthetic_lsc_dataset(
            num_participants=12, samples_per_class_per_participant=4, seed=args.seed
        )
        dataset_name = "synthetic"

    _, _, test_s = split_by_participant(samples, seed=args.seed)
    test_s = [s for s in test_s if s.label in label_to_idx]

    y_true = []
    y_pred = []
    latencies_ms = []

    for s in test_s:
        x = extract_sequence_features(s.frames, target_length=SEQUENCE_LENGTH)[None, :, :]
        t0 = time.perf_counter()
        interpreter.set_tensor(in_det["index"], x.astype(np.float32))
        interpreter.invoke()
        probs = interpreter.get_tensor(out_det["index"])[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        y_true.append(label_to_idx[s.label])
        y_pred.append(int(np.argmax(probs)))

    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    report = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=list(range(len(labels))),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    ninguna_mask = y_true_arr == 0
    ninguna_fpr = float(np.mean(y_pred_arr[ninguna_mask] != 0)) if np.any(ninguna_mask) else 0.0
    size_mb = args.model.stat().st_size / (1024.0 * 1024.0)

    summary = {
        "dataset": dataset_name,
        "held_out_participants": sorted({s.participant_id for s in test_s}),
        "test_samples": int(len(y_true)),
        "num_classes": len(labels),
        "model_size_mb": round(size_mb, 3),
        "input_shape": [int(v) for v in in_det["shape"]],
        "output_shape": [int(v) for v in out_det["shape"]],
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 3),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        "held_out_accuracy": round(float(report["accuracy"]), 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "ninguna_fpr": round(ninguna_fpr, 4),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
