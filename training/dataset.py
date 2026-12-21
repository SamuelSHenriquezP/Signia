"""
Unified dataset loader for Signia LSC:
1. Official LSC50 dataset (Figshare DOI 10.6084/m9.figshare.27383016):
   LANDMARKS/BODY_LANDMARKS/{sign}_{subj}_{rep}.csv
   LANDMARKS/HANDS_LANDMARKS/LEFT_HAND_LANDMARKS/{sign}_{subj}_{rep}.csv
   LANDMARKS/HANDS_LANDMARKS/RIGHT_HAND_LANDMARKS/{sign}_{subj}_{rep}.csv
   LANDMARKS/FACE_LANDMARKS/{sign}_{subj}_{rep}.csv (optional)
2. App-captured JSONL files (from Signia Capture Mode)
3. Synthetic multi-participant LSC bootstrap dataset for offline fallback/unit testing.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from features import FACE_SUBSET_INDICES, RawHolisticFrame

# Official 50-class LSC50 mapping (Universidad de los Andes, Nature Scientific Data 2024,
# PMC11655960 Table 2: "Set of 50 signs of the Colombian sign language considered in the dataset")
LSC50_CLASS_MAPPING: Dict[int, str] = {
    0: "Gracias",
    1: "Buenos días",
    2: "Buenas tardes",
    3: "Buenas noches",
    4: "Seña",
    5: "Nombre",
    6: "Trabajar",
    7: "Comer",
    8: "Vivir",
    9: "Poco",
    10: "Familia",
    11: "Personas",
    12: "Mujer",
    13: "Hombre",
    14: "Niño",
    15: "Niña",
    16: "Abuelo",
    17: "Tío",
    18: "Hermano",
    19: "Hambre",
    20: "Feliz",
    21: "Contento",
    22: "Triste",
    23: "Aburrido",
    24: "Bien",
    25: "Mal",
    26: "¿Cómo estás?",
    27: "Más o menos",
    28: "Sentir",
    29: "Juicioso",
    30: "Hola",
    31: "Adiós",
    32: "Por favor",
    33: "Con gusto",
    34: "Bienvenido",
    35: "Perdón",
    36: "Permiso",
    37: "Nunca",
    38: "Yo",
    39: "Tú",
    40: "Ustedes",
    41: "¿Qué?",
    42: "¿Cuándo?",
    43: "¿Dónde?",
    44: "¿Cómo?",
    45: "¿Por qué?",
    46: "¿Quién?",
    47: "Diferente",
    48: "Todos",
    49: "Mucho",
}

# Official LSC5 mapping (Universidad de Antioquia, Figshare 33311781, CC BY 4.0)
LSC5_CLASS_MAPPING: Dict[str, str] = {
    "sign_01": "Café",
    "sign_02": "Aromática",
    "sign_03": "Hola",
    "sign_04": "¿Qué necesitas?",
    "sign_05": "Con gusto",
}

INITIAL_VOCABULARY: List[str] = [
    "NINGUNA",
    "Buenos días",
    "Hambre",
    "Gracias",
    "Por favor",
    "Ayuda",
]


@dataclass
class SignSample:
    label: str
    participant_id: str
    frames: List[RawHolisticFrame]
    source: str = "lsc50"


def _parse_landmark_csv(path: Path, expected_points: int, subset_indices: Optional[List[int]] = None) -> Optional[np.ndarray]:
    """Parses a MediaPipe LSC50 CSV (,landmark_0_x,landmark_0_y,landmark_0_z,...) -> (T, N, 3)."""
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if df.empty:
        return None
    # Drop unnamed index column if present
    cols = [c for c in df.columns if c.startswith("landmark_")]
    if len(cols) < expected_points * 3:
        return None
    arr = df[cols[: expected_points * 3]].to_numpy(dtype=np.float64)
    arr = arr.reshape(len(df), expected_points, 3)
    if subset_indices is not None:
        arr = arr[:, subset_indices, :]
    return arr


def _trim_dead_margins(frames: List[RawHolisticFrame], min_keep: int = 12) -> List[RawHolisticFrame]:
    """Trims leading/trailing frames where neither hand is detected, preserving 2-frame pre/post-roll."""
    if len(frames) <= min_keep:
        return frames
    active = [i for i, f in enumerate(frames) if (f.left_hand is not None or f.right_hand is not None)]
    if len(active) < min_keep:
        return frames
    lo = max(0, active[0] - 2)
    hi = min(len(frames), active[-1] + 3)
    if hi - lo < min_keep:
        return frames
    trimmed = frames[lo:hi]
    for idx, f in enumerate(trimmed):
        f.timestamp_ms = idx * 33
    return trimmed


def _valid_hand_frame(pts: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if pts is None:
        return None
    if np.isnan(pts).any():
        return None
    # MediaPipe emits all zeros when a hand is not detected
    if float(np.max(np.abs(pts))) < 1e-6:
        return None
    return pts


def load_lsc50_landmarks_dir(
    lsc50_dir: Path,
    selected_class_ids: Optional[Sequence[int]] = None,
    generate_real_negatives: bool = True,
    seed: int = 42,
) -> List[SignSample]:
    """
    Loads the official LSC50 LANDMARKS directory (BODY_LANDMARKS, HANDS_LANDMARKS,
    and optional FACE_LANDMARKS).
    Also synthesizes realistic NINGUNA background clips from real LSC50 signers
    (idle rest segments, static held poses, and <35% incomplete fragments).
    """
    root = lsc50_dir / "LANDMARKS" if (lsc50_dir / "LANDMARKS").exists() else lsc50_dir
    body_dir = root / "BODY_LANDMARKS"
    left_dir = root / "HANDS_LANDMARKS" / "LEFT_HAND_LANDMARKS"
    right_dir = root / "HANDS_LANDMARKS" / "RIGHT_HAND_LANDMARKS"
    face_dir = root / "FACE_LANDMARKS"

    if not body_dir.exists():
        raise FileNotFoundError(f"BODY_LANDMARKS not found under {root}")

    allowed = set(selected_class_ids) if selected_class_ids is not None else None
    samples: List[SignSample] = []
    rng = np.random.default_rng(seed)

    for body_csv in sorted(body_dir.glob("*.csv")):
        stem = body_csv.stem
        parts = stem.split("_")
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        class_id = int(parts[0])
        if allowed is not None and class_id not in allowed:
            continue
        label = LSC50_CLASS_MAPPING.get(class_id, f"LSC_{class_id:02d}")
        participant_id = f"LSC50_S{int(parts[1]):02d}"

        body_arr = _parse_landmark_csv(body_csv, expected_points=33)
        if body_arr is None or len(body_arr) < 4:
            continue
        left_arr = _parse_landmark_csv(left_dir / body_csv.name, expected_points=21)
        right_arr = _parse_landmark_csv(right_dir / body_csv.name, expected_points=21)
        face_arr = (
            _parse_landmark_csv(
                face_dir / body_csv.name,
                expected_points=468,
                subset_indices=FACE_SUBSET_INDICES,
            )
            if (face_dir / body_csv.name).exists()
            else None
        )

        n_frames = len(body_arr)
        frames: List[RawHolisticFrame] = []
        for t in range(n_frames):
            pose5 = np.ones((33, 5), dtype=np.float64)
            pose5[:, :3] = np.nan_to_num(body_arr[t], nan=0.0)
            if float(np.max(np.abs(pose5[:, :3]))) < 1e-6:
                pose_frame = None
            else:
                pose_frame = pose5

            lh = _valid_hand_frame(left_arr[t]) if (left_arr is not None and t < len(left_arr)) else None
            rh = _valid_hand_frame(right_arr[t]) if (right_arr is not None and t < len(right_arr)) else None
            fc = _valid_hand_frame(face_arr[t]) if (face_arr is not None and t < len(face_arr)) else None

            frames.append(
                RawHolisticFrame(
                    timestamp_ms=t * 33,  # ~30 FPS 16:9 Kinect RGB camera in LSC50
                    width=1280,
                    height=720,
                    pose=pose_frame,
                    face=fc,
                    left_hand=lh,
                    right_hand=rh,
                )
            )

        if frames:
            frames = _trim_dead_margins(frames)
            samples.append(
                SignSample(
                    label=label,
                    participant_id=participant_id,
                    frames=frames,
                    source=body_csv.name,
                )
            )

    if generate_real_negatives and samples:
        # Build realistic NINGUNA samples per real participant from:
        # (a) static/idle start & end frames of real signers
        # (b) short incomplete fragments (<30% of clip)
        # (c) hands-down / no-hands resting poses
        by_participant: Dict[str, List[SignSample]] = {}
        for s in samples:
            by_participant.setdefault(s.participant_id, []).append(s)

        for pid, p_samples in by_participant.items():
            # ~28 diverse real NINGUNA clips per participant
            chosen = rng.choice(len(p_samples), size=min(28, len(p_samples)), replace=False)
            for idx_k, s_idx in enumerate(chosen):
                base = p_samples[int(s_idx)].frames
                mode = idx_k % 4
                if mode == 0:
                    # Static held rest pose from start/end of clip with tiny natural jitter
                    ref = base[0] if (idx_k % 2 == 0) else base[-1]
                    neg_frames = []
                    for t in range(24):
                        pose_c = ref.pose.copy() if ref.pose is not None else None
                        if pose_c is not None:
                            pose_c[:, :3] += rng.normal(0.0, 0.002, size=(33, 3))
                        neg_frames.append(
                            RawHolisticFrame(
                                timestamp_ms=t * 33,
                                width=ref.width,
                                height=ref.height,
                                pose=pose_c,
                                face=ref.face,
                                left_hand=None,
                                right_hand=None,
                            )
                        )
                elif mode == 1:
                    # First 22% preparation phase (raising hands before sign)
                    cut = max(5, int(len(base) * 0.22))
                    neg_frames = [
                        RawHolisticFrame(
                            timestamp_ms=t * 33,
                            width=f.width,
                            height=f.height,
                            pose=f.pose,
                            face=f.face,
                            left_hand=f.left_hand,
                            right_hand=f.right_hand,
                        )
                        for t, f in enumerate(base[:cut])
                    ]
                elif mode == 2:
                    # Last 22% retraction phase (lowering hands after sign)
                    cut = max(5, int(len(base) * 0.22))
                    neg_frames = [
                        RawHolisticFrame(
                            timestamp_ms=t * 33,
                            width=f.width,
                            height=f.height,
                            pose=f.pose,
                            face=f.face,
                            left_hand=f.left_hand,
                            right_hand=f.right_hand,
                        )
                        for t, f in enumerate(base[-cut:])
                    ]
                else:
                    # Frozen/hesitating mid-clip hold with small tremor (non-sign pause)
                    ref = base[len(base) // 2]
                    neg_frames = []
                    for t in range(22):
                        lh_c = ref.left_hand + rng.normal(0.0, 0.003, size=ref.left_hand.shape) if ref.left_hand is not None else None
                        rh_c = ref.right_hand + rng.normal(0.0, 0.003, size=ref.right_hand.shape) if ref.right_hand is not None else None
                        neg_frames.append(
                            RawHolisticFrame(
                                timestamp_ms=t * 33,
                                width=ref.width,
                                height=ref.height,
                                pose=ref.pose,
                                face=ref.face,
                                left_hand=lh_c,
                                right_hand=rh_c,
                            )
                        )
                samples.append(
                    SignSample(
                        label="NINGUNA",
                        participant_id=pid,
                        frames=neg_frames,
                        source=f"lsc50_real_neg_{mode}",
                    )
                )

    return samples


def load_lsc5_landmarks_dir(
    lsc5_dir: Path,
    include_face: bool = False,
    max_per_signer_per_class: int = 24,
    generate_real_negatives: bool = True,
    seed: int = 42,
) -> List[SignSample]:
    """
    Loads the official LSC5 multi-view MediaPipe Holistic .npy dataset
    (shape (T, 1662): pose 33x4 + face 468x3 + left_hand 21x3 + right_hand 21x3).
    """
    rng = np.random.default_rng(seed)
    samples: List[SignSample] = []
    by_signer_class: Dict[tuple[str, str], List[Path]] = {}

    for npy_path in sorted(lsc5_dir.rglob("*.npy")):
        folder = npy_path.parent.name
        label = LSC5_CLASS_MAPPING.get(folder)
        if label is None:
            continue
        # Filename: S01_M01_V01_C01_Clip001.npy
        parts = npy_path.stem.split("_")
        signer_tok = next((p for p in parts if p.startswith("M")), "M01")
        pid = f"LSC5_{signer_tok}"
        by_signer_class.setdefault((pid, label), []).append(npy_path)

    for (pid, label), paths in sorted(by_signer_class.items()):
        # Sample evenly across all camera views V01/V02/V03
        if len(paths) > max_per_signer_per_class:
            idx = np.linspace(0, len(paths) - 1, max_per_signer_per_class, dtype=int)
            paths = [paths[int(i)] for i in idx]

        for npy_path in paths:
            arr = np.load(npy_path)
            if arr.ndim != 2 or arr.shape[1] < 1662 or len(arr) < 6:
                continue
            frames: List[RawHolisticFrame] = []
            for t in range(len(arr)):
                row = arr[t]
                pose4 = row[0:132].reshape(33, 4)
                pose5 = np.ones((33, 5), dtype=np.float64)
                pose5[:, :4] = np.nan_to_num(pose4, nan=0.0)
                pose_frame = None if float(np.max(np.abs(pose5[:, :3]))) < 1e-6 else pose5

                face_raw = row[132 : 132 + 1404].reshape(468, 3) if include_face else None
                fc = (
                    _valid_hand_frame(face_raw[FACE_SUBSET_INDICES])
                    if face_raw is not None
                    else None
                )
                lh = _valid_hand_frame(row[1536 : 1536 + 63].reshape(21, 3))
                rh = _valid_hand_frame(row[1599 : 1599 + 63].reshape(21, 3))

                frames.append(
                    RawHolisticFrame(
                        timestamp_ms=t * 33,
                        width=1280,
                        height=720,
                        pose=pose_frame,
                        face=fc,
                        left_hand=lh,
                        right_hand=rh,
                    )
                )
            frames = _trim_dead_margins(frames)
            if len(frames) >= 6:
                samples.append(
                    SignSample(
                        label=label,
                        participant_id=pid,
                        frames=frames,
                        source=f"lsc5/{npy_path.name}",
                    )
                )

    if generate_real_negatives and samples:
        by_pid: Dict[str, List[SignSample]] = {}
        for s in samples:
            by_pid.setdefault(s.participant_id, []).append(s)
        for pid, p_samples in by_pid.items():
            chosen = rng.choice(len(p_samples), size=min(12, len(p_samples)), replace=False)
            for k, s_idx in enumerate(chosen):
                base = p_samples[int(s_idx)].frames
                cut = max(5, int(len(base) * 0.22))
                seg = base[:cut] if (k % 2 == 0) else base[-cut:]
                neg_frames = [
                    RawHolisticFrame(
                        timestamp_ms=t * 33,
                        width=f.width,
                        height=f.height,
                        pose=f.pose,
                        face=f.face,
                        left_hand=f.left_hand,
                        right_hand=f.right_hand,
                    )
                    for t, f in enumerate(seg)
                ]
                samples.append(
                    SignSample(
                        label="NINGUNA",
                        participant_id=pid,
                        frames=neg_frames,
                        source="lsc5_real_neg",
                    )
                )
    return samples


def load_jsonl_captures(jsonl_paths: Sequence[Path]) -> List[SignSample]:
    """Loads holistic sign recordings exported by Signia's Capture Mode or 3D Avatar
    Self-Learning, automatically deduplicating by `clip_id` so incremental exports
    can be merged safely without duplicating samples."""
    samples: List[SignSample] = []
    seen_ids: set[str] = set()
    for path in jsonl_paths:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                clip_id = str(rec.get("clip_id", "")).strip()
                if clip_id:
                    if clip_id in seen_ids:
                        continue
                    seen_ids.add(clip_id)
                label = normalize_lsc_label(str(rec["label"]).strip())
                participant_id = str(rec.get("participant_id", "unknown")).strip()
                raw_frames = rec.get("frames", [])
                frames: List[RawHolisticFrame] = []
                for rf in raw_frames:
                    pose = np.asarray(rf["pose"], dtype=np.float64) if rf.get("pose") else None
                    face_raw = rf.get("face_full") or rf.get("face")
                    face = np.asarray(face_raw, dtype=np.float64) if face_raw else None
                    lh = np.asarray(rf["left_hand"], dtype=np.float64) if rf.get("left_hand") else None
                    rh = np.asarray(rf["right_hand"], dtype=np.float64) if rf.get("right_hand") else None
                    frames.append(
                        RawHolisticFrame(
                            timestamp_ms=int(rf.get("timestamp_ms", len(frames) * 40)),
                            width=int(rf.get("width", 480)),
                            height=int(rf.get("height", 640)),
                            pose=pose,
                            face=face,
                            left_hand=lh,
                            right_hand=rh,
                        )
                    )
                if frames:
                    samples.append(
                        SignSample(
                            label=label,
                            participant_id=participant_id,
                            frames=frames,
                            source=str(path.name),
                        )
                    )
    return samples


def _slug_lsc_key(text: str) -> str:
    """Accent- and punctuation-insensitive lookup key for canonical LSC labels."""
    nfd = unicodedata.normalize("NFD", text.strip().lower())
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    cleaned = re.sub(r"[¿?¡!.,;:\-_]+", " ", stripped)
    return re.sub(r"\s+", " ", cleaned).strip()


# Canonical label normalization map across LSC50, LSC5, LSC-54, and user JSONL exports
LSC54_LABEL_ALIASES: Dict[str, str] = {
    "ninguna": "NINGUNA",
    **{_slug_lsc_key(v): v for v in LSC50_CLASS_MAPPING.values()},
    **{_slug_lsc_key(v): v for v in LSC5_CLASS_MAPPING.values()},
}


def normalize_lsc_label(raw_label: str) -> str:
    """Maps any raw folder/JSONL label (e.g. 'que_necesitas', 'como estas', 'cafe')
    to its canonical accented LSC label ('¿Qué necesitas?', '¿Cómo estás?', 'Café')."""
    cleaned = raw_label.replace("_", " ").strip()
    if not cleaned:
        return cleaned
    key = _slug_lsc_key(cleaned)
    if key in LSC54_LABEL_ALIASES:
        return LSC54_LABEL_ALIASES[key]
    return cleaned[0].upper() + cleaned[1:]


def load_lsc54_landmarks_dir(
    lsc54_dir: Path,
    include_face: bool = False,
    generate_real_negatives: bool = True,
    seed: int = 42,
) -> List[SignSample]:
    """
    Loads MediaPipe Holistic JSON files from the LSC-54 dataset
    (Universidad de La Sabana, DOI 10.57760/sciencedb.25639, 22 signers, 54 signs).
    Automatically aligns overlapping courtesy/question signs with LSC50/LSC5 canonical
    labels and optionally synthesizes real signer NINGUNA background clips.
    """
    rng = np.random.default_rng(seed)
    samples: List[SignSample] = []
    for json_path in sorted(lsc54_dir.rglob("*.json")):
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        raw_label = str(data.get("sign") or data.get("label") or json_path.parent.name).strip()
        if not raw_label:
            continue
        label = normalize_lsc_label(raw_label)

        raw_pid = str(data.get("participant") or data.get("signer") or json_path.stem.split("_")[0]).strip()
        pid = f"LSC54_{raw_pid}"

        raw_frames = data.get("frames") if isinstance(data, dict) else None
        if not isinstance(raw_frames, list) or len(raw_frames) < 4:
            continue

        frames: List[RawHolisticFrame] = []
        for idx_t, rf in enumerate(raw_frames):
            if not isinstance(rf, dict):
                continue
            pose_raw = rf.get("pose") or rf.get("pose_landmarks")
            lh_raw = rf.get("left_hand") or rf.get("left_hand_landmarks")
            rh_raw = rf.get("right_hand") or rf.get("right_hand_landmarks")
            fc_raw = (rf.get("face") or rf.get("face_landmarks")) if include_face else None

            pose_arr = None
            if pose_raw and len(pose_raw) >= 33:
                p_np = np.asarray(pose_raw[:33], dtype=np.float64)
                if p_np.ndim == 2 and p_np.shape[1] >= 3:
                    pose5 = np.ones((33, 5), dtype=np.float64)
                    pose5[:, : min(5, p_np.shape[1])] = np.nan_to_num(p_np[:, : min(5, p_np.shape[1])], nan=0.0)
                    pose_arr = None if float(np.max(np.abs(pose5[:, :3]))) < 1e-6 else pose5

            lh_arr = _valid_hand_frame(np.asarray(lh_raw[:21], dtype=np.float64)[:, :3]) if (lh_raw and len(lh_raw) >= 21) else None
            rh_arr = _valid_hand_frame(np.asarray(rh_raw[:21], dtype=np.float64)[:, :3]) if (rh_raw and len(rh_raw) >= 21) else None
            fc_arr = None
            if fc_raw is not None:
                f_np = np.asarray(fc_raw, dtype=np.float64)
                if f_np.ndim == 2 and len(f_np) >= 468:
                    fc_arr = _valid_hand_frame(f_np[FACE_SUBSET_INDICES, :3])
                elif f_np.ndim == 2 and len(f_np) >= 52:
                    fc_arr = _valid_hand_frame(f_np[:52, :3])

            frames.append(
                RawHolisticFrame(
                    timestamp_ms=int(rf.get("timestamp_ms", idx_t * 33)),
                    width=int(rf.get("width", 1280)),
                    height=int(rf.get("height", 720)),
                    pose=pose_arr,
                    face=fc_arr,
                    left_hand=lh_arr,
                    right_hand=rh_arr,
                )
            )

        frames = _trim_dead_margins(frames)
        if len(frames) >= 6:
            samples.append(
                SignSample(
                    label=label,
                    participant_id=pid,
                    frames=frames,
                    source=f"lsc54/{json_path.name}",
                )
            )

    if generate_real_negatives and samples:
        by_pid: Dict[str, List[SignSample]] = {}
        for s in samples:
            by_pid.setdefault(s.participant_id, []).append(s)
        for pid, p_samples in by_pid.items():
            chosen = rng.choice(len(p_samples), size=min(14, len(p_samples)), replace=False)
            for k, s_idx in enumerate(chosen):
                base = p_samples[int(s_idx)].frames
                cut = max(5, int(len(base) * 0.22))
                seg = base[:cut] if (k % 2 == 0) else base[-cut:]
                neg_frames = [
                    RawHolisticFrame(
                        timestamp_ms=t * 33,
                        width=f.width,
                        height=f.height,
                        pose=f.pose,
                        face=f.face,
                        left_hand=f.left_hand,
                        right_hand=f.right_hand,
                    )
                    for t, f in enumerate(seg)
                ]
                samples.append(
                    SignSample(
                        label="NINGUNA",
                        participant_id=pid,
                        frames=neg_frames,
                        source="lsc54_real_neg",
                    )
                )
    return samples


# --- Synthetic bootstrap generator (kept for quick unit tests / offline CI) ---

def _make_base_pose(rng: np.random.Generator, body_scale: float, cx: float, cy: float) -> np.ndarray:
    pose = np.zeros((33, 5), dtype=np.float64)
    pose[:, 3] = 0.95
    pose[:, 4] = 0.95
    sw = 0.28 * body_scale
    pose[0, :3] = [cx, cy - 0.17 * body_scale, -0.02]
    pose[2, :3] = [cx - 0.03 * body_scale, cy - 0.19 * body_scale, -0.02]
    pose[5, :3] = [cx + 0.03 * body_scale, cy - 0.19 * body_scale, -0.02]
    pose[7, :3] = [cx - 0.06 * body_scale, cy - 0.18 * body_scale, 0.01]
    pose[8, :3] = [cx + 0.06 * body_scale, cy - 0.18 * body_scale, 0.01]
    pose[11, :3] = [cx - sw / 2, cy, 0.0]
    pose[12, :3] = [cx + sw / 2, cy, 0.0]
    pose[13, :3] = [cx - sw * 0.72, cy + 0.18 * body_scale, 0.0]
    pose[14, :3] = [cx + sw * 0.72, cy + 0.18 * body_scale, 0.0]
    pose[15, :3] = [cx - sw * 0.55, cy + 0.30 * body_scale, -0.03]
    pose[16, :3] = [cx + sw * 0.55, cy + 0.30 * body_scale, -0.03]
    pose[23, :3] = [cx - sw * 0.38, cy + 0.38 * body_scale, 0.0]
    pose[24, :3] = [cx + sw * 0.38, cy + 0.38 * body_scale, 0.0]
    pose[:, :3] += rng.normal(0, 0.002, size=(33, 3))
    return pose


def _make_hand(wrist: np.ndarray, body_scale: float, curl: float, spread: float, is_left: bool) -> np.ndarray:
    h = np.zeros((21, 3), dtype=np.float64)
    p = 0.095 * body_scale
    sign_x = -1.0 if is_left else 1.0
    h[0] = wrist
    finger_offsets = [-0.45, -0.22, 0.0, 0.22, 0.42]
    finger_lens = [0.75, 1.0, 1.08, 0.98, 0.80]
    for f_idx in range(5):
        base_x = sign_x * finger_offsets[f_idx] * p * (0.8 + 0.5 * spread)
        flen = finger_lens[f_idx] * p
        for j in range(4):
            lm_idx = 1 + f_idx * 4 + j
            frac = (j + 1) / 4.0
            bend = curl * (frac ** 1.4)
            h[lm_idx] = wrist + np.array([
                base_x * (1.0 + 0.3 * spread * frac),
                -flen * frac * (1.0 - 0.68 * bend),
                -flen * 0.45 * bend,
            ])
    return h


def generate_synthetic_lsc_dataset(
    num_participants: int = 12,
    samples_per_class_per_participant: int = 4,
    seed: int = 42,
) -> List[SignSample]:
    rng = np.random.default_rng(seed)
    samples: List[SignSample] = []
    for p_idx in range(num_participants):
        pid = f"P{p_idx:02d}"
        body_scale = float(rng.uniform(0.85, 1.18))
        cx = float(rng.uniform(0.45, 0.55))
        cy = float(rng.uniform(0.42, 0.52))
        for label in INITIAL_VOCABULARY:
            for _ in range(samples_per_class_per_participant):
                frames: List[RawHolisticFrame] = []
                for t_idx in range(28):
                    u = t_idx / 27.0
                    pose = _make_base_pose(rng, body_scale, cx, cy)
                    nose = pose[0, :3]
                    lw = np.array([cx - 0.15 * body_scale, cy + 0.30 * body_scale, -0.02])
                    rw = np.array([cx + 0.15 * body_scale, cy + 0.30 * body_scale, -0.02])
                    if label == "Buenos días":
                        rw = nose + np.array([0.04 + 0.18 * u, 0.11, -0.04 - 0.12 * u]) * body_scale
                    elif label == "Hambre":
                        rw = np.array([cx + 0.02 * body_scale, cy + (0.08 + 0.26 * u) * body_scale, -0.08])
                    elif label == "Gracias":
                        rw = nose + np.array([0.02, 0.10 + 0.18 * u, -0.04 - 0.16 * u]) * body_scale
                    elif label == "Por favor":
                        ang = u * 2.0 * math.pi * 1.4
                        rw = np.array([cx + 0.07 * math.cos(ang) * body_scale, cy + (0.14 + 0.06 * math.sin(ang)) * body_scale, -0.07])
                    elif label == "Ayuda":
                        lift = -0.14 * math.sin(u * math.pi) * body_scale
                        lw = np.array([cx - 0.02 * body_scale, cy + 0.18 * body_scale + lift, -0.08])
                        rw = np.array([cx + 0.02 * body_scale, cy + 0.12 * body_scale + lift, -0.09])
                    frames.append(
                        RawHolisticFrame(
                            timestamp_ms=t_idx * 40,
                            pose=pose,
                            left_hand=_make_hand(lw, body_scale, 0.2, 0.2, True),
                            right_hand=_make_hand(rw, body_scale, 0.2, 0.2, False),
                        )
                    )
                samples.append(SignSample(label=label, participant_id=pid, frames=frames, source="synthetic"))
    return samples
