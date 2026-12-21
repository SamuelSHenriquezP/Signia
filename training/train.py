"""
Rigorous training, participant-disjoint evaluation, threshold calibration,
and FP16 TFLite export for Signia LSC.

Key features for real-world imperfect signing:
- Strict participant-disjoint split (no signer leakage)
- Heavy imperfect-sign augmentation (8x copies: time warp, boundary jitter,
  body proportion jitter, hand-shape drift, burst occlusion, anatomical mirroring)
- Label smoothing (0.10) + CosineDecay LR + strong regularization (dropout 0.35)
- Per-class confidence threshold calibration on the held-out participant
- FP16 TFLite export (100% TFLITE_BUILTINS, XNNPACK-ready)

Usage:
  python training/train.py --lsc50-dir training/data/lsc50 --epochs 55 --aug-copies 8
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

from augmentation import augment_sequence
from dataset import (
    SignSample,
    generate_synthetic_lsc_dataset,
    load_jsonl_captures,
    load_lsc5_landmarks_dir,
    load_lsc50_landmarks_dir,
    load_lsc54_landmarks_dir,
)
from features import FEATURE_DIM, SEQUENCE_LENGTH, extract_sequence_features
from model import build_signia_model


def build_label_map(samples: List[SignSample]) -> List[str]:
    unique = sorted({s.label for s in samples if s.label != "NINGUNA"})
    return ["NINGUNA"] + unique


def split_by_participant(
    samples: List[SignSample], seed: int = 42
) -> Tuple[List[SignSample], List[SignSample], List[SignSample]]:
    """Strict participant-disjoint train / val / test split."""
    groups = np.array([s.participant_id for s in samples])
    indices = np.arange(len(samples))
    unique_groups = np.unique(groups)
    if len(unique_groups) < 3:
        raise ValueError(
            f"Need at least 3 distinct participants for train/val/test split, got {len(unique_groups)}"
        )

    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    train_val_idx, test_idx = next(gss_test.split(indices, groups=groups))

    tv_groups = groups[train_val_idx]
    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed + 1)
    tr_rel, val_rel = next(gss_val.split(train_val_idx, groups=tv_groups))
    train_idx = train_val_idx[tr_rel]
    val_idx = train_val_idx[val_rel]

    return (
        [samples[i] for i in train_idx],
        [samples[i] for i in val_idx],
        [samples[i] for i in test_idx],
    )


def split_stratified_calibration(
    samples: List[SignSample], val_fraction: float = 0.10, seed: int = 42
) -> Tuple[List[SignSample], List[SignSample]]:
    """Holds out a small stratified calibration/early-stopping slice across all signers
    when running `--final-all-signers`, keeping singleton user classes in training."""
    by_label: Dict[str, List[int]] = {}
    for idx, s in enumerate(samples):
        by_label.setdefault(s.label, []).append(idx)

    singleton_idx: List[int] = []
    splittable_idx: List[int] = []
    splittable_labels: List[str] = []
    for lbl, idxs in by_label.items():
        if len(idxs) < 2:
            singleton_idx.extend(idxs)
        else:
            splittable_idx.extend(idxs)
            splittable_labels.extend([lbl] * len(idxs))

    if len(splittable_idx) < 10 or len(set(splittable_labels)) < 2:
        return samples, samples

    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    tr_rel, cal_rel = next(sss.split(splittable_idx, splittable_labels))
    train_indices = singleton_idx + [splittable_idx[i] for i in tr_rel]
    cal_indices = [splittable_idx[i] for i in cal_rel]
    return [samples[i] for i in train_indices], [samples[i] for i in cal_indices]


def featurize_samples(
    samples: List[SignSample],
    label_to_idx: Dict[str, int],
    augment_copies: int = 0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xs: List[np.ndarray] = []
    ys: List[int] = []

    # Balance augmentation copies so high-volume sources (LSC5) don't swamp LSC50
    for sample in samples:
        y = label_to_idx[sample.label]
        xs.append(extract_sequence_features(sample.frames, target_length=SEQUENCE_LENGTH))
        ys.append(y)

        is_lsc5 = sample.source.startswith("lsc5/")
        copies = max(1, augment_copies // 3) if (is_lsc5 and augment_copies > 0) else augment_copies

        for _ in range(copies):
            aug_frames = augment_sequence(sample.frames, rng=rng, allow_mirror=True)
            xs.append(extract_sequence_features(aug_frames, target_length=SEQUENCE_LENGTH))
            ys.append(y)

            # Hard NINGUNA negative: incomplete sign fragment (<35% of motion)
            if sample.label != "NINGUNA" and len(sample.frames) >= 16 and rng.random() < 0.10:
                cut = max(6, int(len(sample.frames) * rng.uniform(0.18, 0.34)))
                start = int(rng.integers(0, max(1, len(sample.frames) - cut)))
                frag = sample.frames[start : start + cut]
                xs.append(extract_sequence_features(frag, target_length=SEQUENCE_LENGTH))
                ys.append(0)

    # Hard Chained-Sign Transition Negatives (Seña A tail -> Seña B head => NINGUNA)
    # Teaches the model NOT to fire false positives during continuous sign-to-sign transitions.
    if augment_copies > 0 and len(samples) >= 20:
        sign_only = [s for s in samples if s.label != "NINGUNA" and len(s.frames) >= 14]
        n_transitions = min(220, len(sign_only) // 3)
        for _ in range(n_transitions):
            a = sign_only[int(rng.integers(0, len(sign_only)))]
            b = sign_only[int(rng.integers(0, len(sign_only)))]
            if a.label == b.label:
                continue
            tail_a = a.frames[-max(6, len(a.frames) // 3) :]
            head_b = b.frames[: max(6, len(b.frames) // 3)]
            spliced = []
            for idx_t, f in enumerate(tail_a + head_b):
                spliced.append(
                    type(f)(
                        timestamp_ms=idx_t * 33,
                        width=f.width,
                        height=f.height,
                        pose=f.pose,
                        face=f.face,
                        left_hand=f.left_hand,
                        right_hand=f.right_hand,
                    )
                )
            xs.append(extract_sequence_features(spliced, target_length=SEQUENCE_LENGTH))
            ys.append(0)

    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int32)


def export_tflite_fp16(model: tf.keras.Model, out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    tflite_bytes = converter.convert()
    out_path.write_bytes(tflite_bytes)
    return len(tflite_bytes)


def compute_balanced_class_weights(y: np.ndarray, num_classes: int) -> Dict[int, float]:
    """Computes bounded inverse-frequency class weights so low-support LSC50
    classes (4 reps/signer) are not drowned out by high-volume classes."""
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    total = float(len(y))
    weights: Dict[int, float] = {}
    for c in range(num_classes):
        if counts[c] <= 0:
            weights[c] = 1.0
        else:
            raw_w = total / (num_classes * counts[c])
            weights[c] = round(float(np.clip(raw_w, 0.5, 3.0)), 4)
    return weights


def load_existing_thresholds(labels_path: Path) -> Dict[str, float]:
    if not labels_path.exists():
        return {}
    try:
        data = json.loads(labels_path.read_text(encoding="utf-8"))
        return {
            str(item["name"]): float(item["threshold"])
            for item in data.get("labels", [])
            if "name" in item and "threshold" in item
        }
    except Exception:
        return {}


def calibrate_thresholds(
    val_probs: np.ndarray, val_true: np.ndarray, num_classes: int
) -> List[float]:
    """Calibrates per-class confidence thresholds to keep false positives near zero."""
    thresholds = [0.50] + [0.68] * (num_classes - 1)
    for c in range(1, num_classes):
        neg_scores = val_probs[val_true != c, c]
        pos_scores = val_probs[val_true == c, c]
        if len(neg_scores) > 0:
            p99_neg = float(np.percentile(neg_scores, 99))
            med_pos = float(np.median(pos_scores)) if len(pos_scores) > 0 else 0.70
            # Place threshold comfortably above negative 99th percentile, capped for practical live recall
            thr = max(0.48, min(0.62, max(p99_neg + 0.05, 0.5 * (p99_neg + med_pos))))
            thresholds[c] = round(thr, 3)
    return thresholds


def _warm_start_model(model: tf.keras.Model, checkpoint_path: Path) -> bool:
    """Loads weights from a previous checkpoint for continuous incremental training.
    Automatically transfers the full backbone even when new sign classes are added."""
    if not checkpoint_path.exists():
        print(f"Checkpoint not found at {checkpoint_path}, training from scratch.", flush=True)
        return False
    try:
        model.load_weights(str(checkpoint_path))
        print(f"Resumed exact weights from {checkpoint_path}", flush=True)
        return True
    except Exception:
        try:
            model.load_weights(str(checkpoint_path), skip_mismatch=True)
            print(
                f"Transferred backbone weights from {checkpoint_path} (expanded classifier head for new classes)",
                flush=True,
            )
            return True
        except Exception as exc:
            print(f"Could not resume from {checkpoint_path} ({exc}); training from scratch.", flush=True)
            return False


def _save_checkpoint(model: tf.keras.Model, checkpoint_out: Path, labels: List[str]) -> None:
    checkpoint_out.parent.mkdir(parents=True, exist_ok=True)
    model.save_weights(str(checkpoint_out))
    meta_path = checkpoint_out.with_suffix(".meta.json")
    meta_path.write_text(
        json.dumps({"num_classes": len(labels), "labels": labels}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved reusable checkpoint -> {checkpoint_out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Signia LSC TFLite model (supports incremental fine-tuning)")
    parser.add_argument("--lsc50-dir", type=Path, default=None, help="Directory with LSC50 LANDMARKS")
    parser.add_argument("--lsc5-dir", type=Path, default=None, help="Directory with LSC5 Holistic .npy clips")
    parser.add_argument("--lsc54-dir", type=Path, default=None, help="Directory with LSC-54 JSON landmark clips")
    parser.add_argument("--jsonl-dir", type=Path, default=None, help="Directory with exported JSONL captures/variants")
    parser.add_argument("--synthetic", action="store_true", help="Include synthetic LSC bootstrap dataset")
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--aug-copies", type=int, default=8)
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        default=None,
        help="Optional previous .weights.h5 checkpoint to continue training incrementally",
    )
    parser.add_argument(
        "--checkpoint-out",
        type=Path,
        default=Path("training/checkpoints/signia_latest.weights.h5"),
        help="Where to save reusable weights for future incremental training",
    )
    parser.add_argument(
        "--final-all-signers",
        action="store_true",
        help="Train final production TFLite model on ALL participants (preserving existing held-out report)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-model", type=Path, default=Path("assets/ml/model.tflite"))
    parser.add_argument("--out-labels", type=Path, default=Path("assets/ml/labels.json"))
    parser.add_argument("--out-report", type=Path, default=Path("training/reports/evaluation_report.json"))
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(args.seed)

    samples: List[SignSample] = []
    if args.lsc50_dir and args.lsc50_dir.exists():
        samples.extend(load_lsc50_landmarks_dir(args.lsc50_dir, seed=args.seed))
    if args.lsc5_dir and args.lsc5_dir.exists():
        samples.extend(load_lsc5_landmarks_dir(args.lsc5_dir, include_face=False, seed=args.seed))
    if args.lsc54_dir and args.lsc54_dir.exists():
        samples.extend(load_lsc54_landmarks_dir(args.lsc54_dir, include_face=False, seed=args.seed))
    if args.jsonl_dir and args.jsonl_dir.exists():
        jsonl_files = sorted(args.jsonl_dir.rglob("*.jsonl"))
        samples.extend(load_jsonl_captures(jsonl_files))
    if args.synthetic or not samples:
        samples.extend(generate_synthetic_lsc_dataset(num_participants=12, samples_per_class_per_participant=4, seed=args.seed))

    labels = build_label_map(samples)
    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}
    num_classes = len(labels)

    if args.final_all_signers:
        print(
            f"FINAL PRODUCTION MODE -> training on ALL {len({s.participant_id for s in samples})} participants: "
            f"{sorted({s.participant_id for s in samples})}",
            flush=True,
        )
        train_all_s, cal_all_s = split_stratified_calibration(
            samples, val_fraction=0.10, seed=args.seed
        )
        x_train, y_train = featurize_samples(
            train_all_s, label_to_idx, augment_copies=args.aug_copies, seed=args.seed
        )
        x_cal, y_cal = featurize_samples(
            cal_all_s, label_to_idx, augment_copies=0, seed=args.seed + 17
        )
        print(
            f"Final dataset shape -> train: {x_train.shape}, cal_holdout: {x_cal.shape}",
            flush=True,
        )
        y_train_oh = tf.keras.utils.to_categorical(y_train, num_classes=num_classes)
        y_cal_oh = tf.keras.utils.to_categorical(y_cal, num_classes=num_classes)

        steps_per_epoch = max(1, math.ceil(len(x_train) / args.batch_size))
        model = build_signia_model(num_classes=num_classes, seq_len=SEQUENCE_LENGTH, feature_dim=FEATURE_DIM)
        resumed = _warm_start_model(model, args.resume_checkpoint) if args.resume_checkpoint else False
        init_lr = 4e-4 if resumed else 1.2e-3
        lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=init_lr,
            decay_steps=steps_per_epoch * args.epochs,
            alpha=0.05,
        )
        model.compile(
            optimizer=tf.keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=5e-4, clipnorm=1.0),
            loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.10),
            metrics=["accuracy"],
        )
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                mode="max",
                patience=14,
                restore_best_weights=True,
            ),
        ]
        class_weights = compute_balanced_class_weights(y_train, num_classes)
        model.fit(
            x_train,
            y_train_oh,
            validation_data=(x_cal, y_cal_oh),
            epochs=args.epochs,
            batch_size=args.batch_size,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=2,
        )
        cal_probs = model.predict(x_cal, verbose=0)
        cal_thresholds = calibrate_thresholds(cal_probs, y_cal, num_classes)

        _save_checkpoint(model, args.checkpoint_out, labels)
        size_bytes = export_tflite_fp16(model, args.out_model)
        size_mb = size_bytes / (1024.0 * 1024.0)
        # Preserve participant-disjoint calibrated thresholds for existing classes
        # while assigning real data-calibrated thresholds to any newly added classes!
        existing_thr = load_existing_thresholds(args.out_labels)
        args.out_labels.parent.mkdir(parents=True, exist_ok=True)
        labels_payload = {
            "version": 5,
            "sequence_length": SEQUENCE_LENGTH,
            "feature_dim": FEATURE_DIM,
            "none_index": 0,
            "use_face_features": False,
            "default_threshold": 0.50,
            "min_margin": 0.12,
            "labels": [
                {
                    "index": i,
                    "name": name,
                    "threshold": existing_thr.get(name, cal_thresholds[i]),
                }
                for i, name in enumerate(labels)
            ],
        }
        args.out_labels.write_text(json.dumps(labels_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Exported FINAL {len({s.participant_id for s in samples})}-signer FP16 TFLite model to {args.out_model} ({size_mb:.2f} MB, {num_classes} classes)", flush=True)
        return

    train_s, val_s, test_s = split_by_participant(samples, seed=args.seed)
    print(
        f"Participants -> train: {sorted({s.participant_id for s in train_s})}, "
        f"val: {sorted({s.participant_id for s in val_s})}, "
        f"test: {sorted({s.participant_id for s in test_s})}",
        flush=True,
    )

    x_train, y_train = featurize_samples(train_s, label_to_idx, augment_copies=args.aug_copies, seed=args.seed)
    x_val, y_val = featurize_samples(val_s, label_to_idx, augment_copies=0, seed=args.seed + 10)
    x_test, y_test = featurize_samples(test_s, label_to_idx, augment_copies=0, seed=args.seed + 20)

    print(
        f"Dataset shapes -> train: {x_train.shape}, val: {x_val.shape}, test: {x_test.shape}",
        flush=True,
    )

    y_train_oh = tf.keras.utils.to_categorical(y_train, num_classes=num_classes)
    y_val_oh = tf.keras.utils.to_categorical(y_val, num_classes=num_classes)

    steps_per_epoch = max(1, math.ceil(len(x_train) / args.batch_size))
    model = build_signia_model(num_classes=num_classes, seq_len=SEQUENCE_LENGTH, feature_dim=FEATURE_DIM)
    resumed = _warm_start_model(model, args.resume_checkpoint) if args.resume_checkpoint else False
    init_lr = 4e-4 if resumed else 1.2e-3
    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=init_lr,
        decay_steps=steps_per_epoch * args.epochs,
        alpha=0.05,
    )
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=5e-4, clipnorm=1.0),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.10),
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=16,
            restore_best_weights=True,
        ),
    ]

    class_weights = compute_balanced_class_weights(y_train, num_classes)
    model.fit(
        x_train,
        y_train_oh,
        validation_data=(x_val, y_val_oh),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2,
    )

    val_probs = model.predict(x_val, verbose=0)
    thresholds = calibrate_thresholds(val_probs, y_val, num_classes)

    # Evaluate on strictly held-out test participant
    test_probs = model.predict(x_test, verbose=0)
    test_preds = np.argmax(test_probs, axis=1)
    top3_hits = sum(
        1 for i in range(len(y_test)) if y_test[i] in np.argsort(test_probs[i])[-3:]
    )
    top3_acc = top3_hits / max(len(y_test), 1)

    report_dict = classification_report(
        y_test,
        test_preds,
        labels=list(range(num_classes)),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, test_preds, labels=list(range(num_classes))).tolist()

    ninguna_mask = y_test == 0
    ninguna_fpr = (
        float(np.mean(test_preds[ninguna_mask] != 0)) if np.any(ninguna_mask) else 0.0
    )

    _save_checkpoint(model, args.checkpoint_out, labels)
    size_bytes = export_tflite_fp16(model, args.out_model)
    size_mb = size_bytes / (1024.0 * 1024.0)
    print(f"Exported FP16 TFLite model to {args.out_model} ({size_mb:.2f} MB)", flush=True)

    args.out_labels.parent.mkdir(parents=True, exist_ok=True)
    labels_payload = {
        "version": 5,
        "sequence_length": SEQUENCE_LENGTH,
        "feature_dim": FEATURE_DIM,
        "none_index": 0,
        "use_face_features": False,
        "default_threshold": 0.50,
        "min_margin": 0.12,
        "labels": [
            {
                "index": i,
                "name": name,
                "threshold": thresholds[i],
            }
            for i, name in enumerate(labels)
        ],
    }
    args.out_labels.write_text(json.dumps(labels_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    eval_payload = {
        "model_path": str(args.out_model),
        "model_size_bytes": size_bytes,
        "model_size_mb": round(size_mb, 3),
        "num_classes": num_classes,
        "labels": labels,
        "held_out_participants": sorted({s.participant_id for s in test_s}),
        "test_samples": int(len(y_test)),
        "top1_accuracy": round(float(report_dict["accuracy"]), 4),
        "top3_accuracy": round(float(top3_acc), 4),
        "macro_f1": round(float(report_dict["macro avg"]["f1-score"]), 4),
        "ninguna_false_positive_rate": round(ninguna_fpr, 4),
        "classification_report": report_dict,
        "confusion_matrix": cm,
    }
    args.out_report.write_text(json.dumps(eval_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Held-out top1={report_dict['accuracy']:.4f}, top3={top3_acc:.4f}, "
        f"macro_F1={report_dict['macro avg']['f1-score']:.4f}, "
        f"NINGUNA_FPR={ninguna_fpr:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
