"""
Extracts 1 cleanest real Colombian human signer 3D reference clip for every
sign in Signia's 53-sign LSC vocabulary directly from the official LSC50
(Universidad de los Andes) and LSC5 (Universidad de Antioquia) landmark datasets.

Outputs `assets/ml/lsc_reference_clips.json` directly in Flutter's
`AvatarClip3D.toJson()` schema so `HumanoidAvatar3D` replays 100% authentic
human Colombian Sign Language motion (shoulders, elbows, wrists, and all 21
3D landmarks of both hands) instead of synthetic procedural trajectories.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from dataset import (
    SignSample,
    load_lsc5_landmarks_dir,
    load_lsc50_landmarks_dir,
)


def _round3(v: float) -> float:
    return round(float(v), 3)


def _score_clip_quality(sample: SignSample) -> float:
    """Scores a real human signer clip for clean 3D avatar playback:
    prefers high hand-tracking completeness, moderate natural duration (24..55 frames),
    and smooth continuous hand trajectories without tracking dropouts."""
    frames = sample.frames
    n = len(frames)
    if n < 12:
        return -1e9
    valid_pose = sum(1 for f in frames if f.pose is not None)
    valid_r = sum(1 for f in frames if f.right_hand is not None)
    valid_l = sum(1 for f in frames if f.left_hand is not None)
    valid_any = sum(1 for f in frames if (f.right_hand is not None or f.left_hand is not None))

    pose_ratio = valid_pose / n
    any_ratio = valid_any / n
    if pose_ratio < 0.9 or any_ratio < 0.75:
        return -1e6

    # Prefer natural duration around 32..48 frames (~1.1s..1.6s @ 30fps)
    dur_score = 1.0 - min(1.0, abs(n - 38) / 40.0)
    # Prefer LSC5 front-view clips when available (high-res MediaPipe Holistic)
    source_bonus = 0.8 if sample.source.startswith("lsc5/") else 0.0
    hand_score = (valid_r / n) * 1.2 + (valid_l / n) * 0.6

    # Reward clips where at least one hand clearly enters the upper signing space
    # (near chest/chin/face) and shows genuine signing range rather than low-lap motion.
    ys = []
    for f in frames:
        if f.pose is not None and len(f.pose) >= 17:
            sh_y = 0.5 * (float(f.pose[11, 1]) + float(f.pose[12, 1]))
            sw = max(abs(float(f.pose[11, 0]) - float(f.pose[12, 0])), 0.04)
            ly = (float(f.pose[15, 1]) - sh_y) / sw
            ry = (float(f.pose[16, 1]) - sh_y) / sw
            ys.append(min(ly, ry))
    elev_bonus = 1.0 if (ys and min(ys) < 0.25) else (0.4 if (ys and min(ys) < 0.55) else 0.0)
    return pose_ratio * 2.0 + any_ratio * 2.5 + hand_score + dur_score + source_bonus + elev_bonus


def _smooth_series(arr: np.ndarray, window: int = 3) -> np.ndarray:
    """Light 3-frame triangular smoothing [0.25, 0.5, 0.25] to remove MediaPipe micro-jitter
    while preserving crisp human signing peaks and finger shapes."""
    if len(arr) < 3 or window < 3:
        return arr
    out = arr.copy()
    for t in range(1, len(arr) - 1):
        out[t] = 0.25 * arr[t - 1] + 0.50 * arr[t] + 0.25 * arr[t + 1]
    return out


def _trim_active_signing_window(raw_frames: list) -> list:
    """Trims dead leading/trailing lap-resting padding so all 24 exported frames
    capture the actual LSC sign onset, peak, and follow-through instead of idle arms."""
    n = len(raw_frames)
    if n <= 14:
        return list(raw_frames)

    min_ys = []
    lw_pts = []
    rw_pts = []
    for f in raw_frames:
        if f.pose is not None and len(f.pose) >= 17:
            sh_y = 0.5 * (float(f.pose[11, 1]) + float(f.pose[12, 1]))
            sw = max(abs(float(f.pose[11, 0]) - float(f.pose[12, 0])), 0.04)
            lx = float(f.pose[15, 0]) / sw
            ly = (float(f.pose[15, 1]) - sh_y) / sw
            rx = float(f.pose[16, 0]) / sw
            ry = (float(f.pose[16, 1]) - sh_y) / sw
            min_ys.append(min(ly, ry))
            lw_pts.append((lx, ly))
            rw_pts.append((rx, ry))
        else:
            min_ys.append(min_ys[-1] if min_ys else 1.0)
            lw_pts.append(lw_pts[-1] if lw_pts else (0.0, 1.0))
            rw_pts.append(rw_pts[-1] if rw_pts else (0.0, 1.0))

    rest_y = float(np.percentile(min_ys, 90))
    peak_y = float(min(min_ys))
    span_y = max(0.0, rest_y - peak_y)
    elev_thresh = min(0.64, rest_y - max(0.12, 0.22 * span_y))

    active = []
    for i in range(n):
        is_lifted = min_ys[i] < elev_thresh
        if is_lifted:
            active.append(i)

    if len(active) < 6:
        return list(raw_frames)

    start = max(0, active[0] - 1)
    end = min(n - 1, active[-1] + 1)
    if end - start + 1 < 12:
        pad = (12 - (end - start + 1) + 1) // 2
        start = max(0, start - pad)
        end = min(n - 1, end + pad)
    return list(raw_frames[start : end + 1])


def _convert_sample_to_avatar_clip_json(
    sample: SignSample, max_frames: int = 26
) -> Optional[dict]:
    raw_frames = _trim_active_signing_window(sample.frames)
    if len(raw_frames) < 6:
        return None

    # Uniformly subsample to max_frames preserving exact relative millisecond timestamps
    if len(raw_frames) > max_frames:
        idxs = np.linspace(0, len(raw_frames) - 1, max_frames, dtype=int)
        selected = [raw_frames[int(i)] for i in idxs]
    else:
        selected = list(raw_frames)

    t0 = selected[0].timestamp_ms
    T = len(selected)

    # Extract normalized body-centered 3D poses matching AvatarPose3D.fromHolisticFrame:
    # Origin = shoulder midpoint, unit = shoulder width, +X = anatomical left, +Y = down, -Z = forward
    body_pts = np.zeros((T, 9, 3), dtype=np.float64)
    l_hands: List[Optional[np.ndarray]] = [None] * T
    r_hands: List[Optional[np.ndarray]] = [None] * T
    timestamps: List[int] = []

    last_l_hand: Optional[np.ndarray] = None
    last_r_hand: Optional[np.ndarray] = None

    for t, f in enumerate(selected):
        timestamps.append(max(0, int(f.timestamp_ms - t0)))
        aspect = float(f.width) / max(1.0, float(f.height))

        def iso_body(p: np.ndarray) -> np.ndarray:
            # MediaPipe Pose Z is in normalized image-width units with ~0.4x depth gain;
            # keep Z at realistic anatomical scale relative to shoulder width.
            return np.array([p[0] * aspect, p[1], p[2] * 0.42], dtype=np.float64)

        if f.pose is None or len(f.pose) < 25:
            if t > 0:
                body_pts[t] = body_pts[t - 1]
            continue

        l_sh = iso_body(f.pose[11, :3])
        r_sh = iso_body(f.pose[12, :3])
        mid = 0.5 * (l_sh + r_sh)
        sw = max(float(np.linalg.norm(l_sh[:2] - r_sh[:2])), 0.05)

        # LSC50 was recorded on a mirrored camera for 4/5 signers so MediaPipe
        # labeled their dominant right hand as left; un-mirror consistently by
        # checking whether the clip is strictly left-dominant in LSC50.
        unmirror_lsc50 = False
        if sample.participant_id.startswith("LSC50_"):
            ly_vals = [float(fr.pose[15, 1]) for fr in selected if fr.pose is not None]
            ry_vals = [float(fr.pose[16, 1]) for fr in selected if fr.pose is not None]
            if ly_vals and ry_vals:
                l_span = max(ly_vals) - min(ly_vals)
                r_span = max(ry_vals) - min(ry_vals)
                if l_span > r_span * 1.35:
                    unmirror_lsc50 = True

        # Ensure +X is anatomical left (if dataset camera is mirrored, un-mirror cleanly)
        x_flip = -1.0 if (l_sh[0] - r_sh[0]) < 0 else 1.0
        if unmirror_lsc50:
            x_flip *= -1.0

        def norm_body(p: np.ndarray) -> np.ndarray:
            v = (iso_body(p) - mid) / sw
            v[0] *= x_flip
            return v

        def norm_hand_anchored(hand_pts: np.ndarray, anchor_wrist: np.ndarray) -> np.ndarray:
            out = np.zeros((len(hand_pts), 3), dtype=np.float64)
            w_raw_z = float(hand_pts[0, 2])
            for k, hp in enumerate(hand_pts):
                vx = ((hp[0] * aspect) - mid[0]) / sw * x_flip
                vy = (hp[1] - mid[1]) / sw
                vz = anchor_wrist[2] + ((hp[2] - w_raw_z) * aspect / sw) * 0.65
                out[k] = [vx, vy, vz]
            return out

        nose = norm_body(f.pose[0, :3])
        if unmirror_lsc50:
            ls = norm_body(f.pose[12, :3])
            rs = norm_body(f.pose[11, :3])
            le = norm_body(f.pose[14, :3])
            re = norm_body(f.pose[13, :3])
            lw = norm_body(f.pose[16, :3])
            rw = norm_body(f.pose[15, :3])
            lh_hip = norm_body(f.pose[24, :3]) if f.pose[24, 3] > 0.35 else np.array([0.34, 1.32, 0.0])
            rh_hip = norm_body(f.pose[23, :3]) if f.pose[23, 3] > 0.35 else np.array([-0.34, 1.32, 0.0])
            raw_lh, raw_rh = f.right_hand, f.left_hand
        else:
            ls = norm_body(f.pose[11, :3])
            rs = norm_body(f.pose[12, :3])
            le = norm_body(f.pose[13, :3])
            re = norm_body(f.pose[14, :3])
            lw = norm_body(f.pose[15, :3])
            rw = norm_body(f.pose[16, :3])
            lh_hip = norm_body(f.pose[23, :3]) if f.pose[23, 3] > 0.35 else np.array([0.34, 1.32, 0.0])
            rh_hip = norm_body(f.pose[24, :3]) if f.pose[24, 3] > 0.35 else np.array([-0.34, 1.32, 0.0])
            raw_lh, raw_rh = f.left_hand, f.right_hand

        lh_arr = norm_hand_anchored(raw_lh, lw) if raw_lh is not None else None
        rh_arr = norm_hand_anchored(raw_rh, rw) if raw_rh is not None else None

        # Ensure each detected hand stays attached to its nearest body wrist in 2D (X, Y)
        if lh_arr is not None and rh_arr is not None:
            d_same = np.linalg.norm(lh_arr[0, :2] - lw[:2]) + np.linalg.norm(rh_arr[0, :2] - rw[:2])
            d_swap = np.linalg.norm(lh_arr[0, :2] - rw[:2]) + np.linalg.norm(rh_arr[0, :2] - lw[:2])
            if d_swap < d_same * 0.85:
                lh_arr, rh_arr = norm_hand_anchored(raw_rh, lw), norm_hand_anchored(raw_lh, rw)
        elif lh_arr is not None:
            if np.linalg.norm(lh_arr[0, :2] - rw[:2]) < np.linalg.norm(lh_arr[0, :2] - lw[:2]) * 0.8:
                rh_arr, lh_arr = norm_hand_anchored(raw_lh, rw), None
        elif rh_arr is not None:
            if np.linalg.norm(rh_arr[0, :2] - lw[:2]) < np.linalg.norm(rh_arr[0, :2] - rw[:2]) * 0.8:
                lh_arr, rh_arr = norm_hand_anchored(raw_rh, lw), None

        if lh_arr is not None:
            lw = lh_arr[0]
            last_l_hand = lh_arr
        elif last_l_hand is not None:
            lh_arr = last_l_hand + (lw - last_l_hand[0])

        if rh_arr is not None:
            rw = rh_arr[0]
            last_r_hand = rh_arr
        elif last_r_hand is not None:
            rh_arr = last_r_hand + (rw - last_r_hand[0])

        body_pts[t] = np.stack([nose, ls, rs, le, re, lw, rw, lh_hip, rh_hip], axis=0)
        l_hands[t] = lh_arr
        r_hands[t] = rh_arr

    body_pts = _smooth_series(body_pts)

    # Smooth continuous hand sequences
    if all(h is not None for h in l_hands):
        sm_l = _smooth_series(np.stack(l_hands, axis=0))
        l_hands = [sm_l[t] for t in range(T)]
    if all(h is not None for h in r_hands):
        sm_r = _smooth_series(np.stack(r_hands, axis=0))
        r_hands = [sm_r[t] for t in range(T)]

    # Set natural RNM cues for questions & warm greetings
    lower = sample.label.strip().lower()
    brow = -0.55 if lower.startswith("¿") else (0.25 if lower in ("hola", "feliz", "contento") else 0.0)
    smile = 0.65 if lower in ("hola", "gracias", "feliz", "contento", "bienvenido", "buenos días", "con gusto") else (
        -0.55 if lower in ("triste", "mal", "aburrido") else 0.15
    )

    frames_out = []
    for t in range(T):
        def enc_pt(p: np.ndarray) -> List[float]:
            return [_round3(p[0]), _round3(p[1]), _round3(p[2])]

        lh_json = [enc_pt(p) for p in l_hands[t]] if l_hands[t] is not None else []
        rh_json = [enc_pt(p) for p in r_hands[t]] if r_hands[t] is not None else []

        frames_out.append({
            "t": timestamps[t],
            "n": enc_pt(body_pts[t, 0]),
            "ls": enc_pt(body_pts[t, 1]),
            "rs": enc_pt(body_pts[t, 2]),
            "le": enc_pt(body_pts[t, 3]),
            "re": enc_pt(body_pts[t, 4]),
            "lw": enc_pt(body_pts[t, 5]),
            "rw": enc_pt(body_pts[t, 6]),
            "lh": enc_pt(body_pts[t, 7]),
            "rh": enc_pt(body_pts[t, 8]),
            "lhand": lh_json,
            "rhand": rh_json,
            "hp": 0.0,
            "hy": 0.0,
            "hr": 0.0,
            "br": brow,
            "sm": smile,
            "mo": 0.08,
        })

    return {
        "label": sample.label,
        "source_tag": f"Seña real LSC ({sample.participant_id})",
        "frames": frames_out,
    }


def main() -> None:
    samples: List[SignSample] = []
    lsc50_dir = Path("training/data/lsc50")
    lsc5_dir = Path("training/data/lsc5")

    if lsc50_dir.exists():
        print("Loading LSC50 real human landmarks...", flush=True)
        samples.extend(load_lsc50_landmarks_dir(lsc50_dir, generate_real_negatives=False))
    if lsc5_dir.exists():
        print("Loading LSC5 real human landmarks...", flush=True)
        samples.extend(load_lsc5_landmarks_dir(lsc5_dir, include_face=False, generate_real_negatives=False))

    by_label: Dict[str, List[SignSample]] = {}
    for s in samples:
        if s.label == "NINGUNA":
            continue
        by_label.setdefault(s.label, []).append(s)

    out_clips: Dict[str, dict] = {}
    for label, cand_list in sorted(by_label.items()):
        cand_list.sort(key=_score_clip_quality, reverse=True)
        for cand in cand_list[:5]:
            clip_json = _convert_sample_to_avatar_clip_json(cand, max_frames=24)
            if clip_json is not None:
                out_clips[label] = clip_json
                break

    out_path = Path("assets/ml/lsc_reference_clips.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "source": "LSC50 (Uniandes) + LSC5 (UdeA) real Colombian human signers",
        "clips": out_clips,
    }
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    out_path.write_text(encoded, encoding="utf-8")
    print(
        f"Exported {len(out_clips)} real human Colombian LSC 3D reference clips -> "
        f"{out_path} ({len(encoded) / 1024:.1f} KB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
