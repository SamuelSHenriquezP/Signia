"""
Imperfect-sign & front-camera 3D/temporal data augmentation for holistic LSC sequences.

Simulates real-world human variability so the model learns to trace the true
movement trajectory rather than memorizing clean studio executions:
- Complete anatomical mirroring (left <-> right hand & pose/face symmetry)
- Non-linear temporal warping (hesitations, faster start / slower end)
- Random temporal start/end crop jitter (±12%)
- Variable FPS simulation (8–24 FPS) + temporal stretch (0.7x–1.35x)
- 3D camera tilt rotation + scale + translation
- Anatomical body proportion jitter (non-uniform X/Y aspect jitter)
- Imperfect hand-shape & wrist trajectory drift (smooth sinusoidal drift)
- Burst occlusion dropout (1–4 consecutive frames of hand loss) + Gaussian noise
"""

from __future__ import annotations

import copy
import math
from typing import List, Optional, Sequence

import numpy as np

from features import RawHolisticFrame

POSE_SWAP_PAIRS = [
    (1, 4), (2, 5), (3, 6), (7, 8), (9, 10),
    (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
    (23, 24), (25, 26), (27, 28), (29, 30), (31, 32),
]

FACE52_SWAP_PAIRS = [
    (0, 9), (1, 8), (2, 7), (3, 6), (4, 5),
    (10, 19), (11, 18), (12, 17), (13, 16), (14, 21), (15, 20),
    (26, 27),
    (28, 34), (29, 33), (30, 32), (35, 37),
    (38, 42), (39, 41),
    (46, 47), (48, 49), (50, 51),
]


def _rot_matrix_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def mirror_anatomical_frame(frame: RawHolisticFrame) -> RawHolisticFrame:
    """Reflects X around 0.5 and swaps left <-> right anatomical hands, pose, and face."""
    def _mirror_xyz(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if arr is None:
            return None
        out = arr.copy()
        out[:, 0] = 1.0 - out[:, 0]
        return out

    pose = _mirror_xyz(frame.pose)
    if pose is not None and len(pose) >= 33:
        for a, b in POSE_SWAP_PAIRS:
            tmp = pose[a].copy()
            pose[a] = pose[b]
            pose[b] = tmp

    face = _mirror_xyz(frame.face)
    if face is not None and len(face) == 52:
        for a, b in FACE52_SWAP_PAIRS:
            tmp = face[a].copy()
            face[a] = face[b]
            face[b] = tmp

    left_hand = _mirror_xyz(frame.right_hand)
    right_hand = _mirror_xyz(frame.left_hand)

    return RawHolisticFrame(
        timestamp_ms=frame.timestamp_ms,
        width=frame.width,
        height=frame.height,
        pose=pose,
        face=face,
        left_hand=left_hand,
        right_hand=right_hand,
    )


def augment_sequence(
    frames: Sequence[RawHolisticFrame],
    rng: np.random.Generator,
    allow_mirror: bool = True,
) -> List[RawHolisticFrame]:
    """Applies realistic imperfect-sign, geometric, temporal, and occlusion augmentations."""
    if not frames:
        return []

    seq = [copy.deepcopy(f) for f in frames]

    # 1. Anatomical mirroring (50% probability) -> left-handed / right-handed support
    if allow_mirror and rng.random() < 0.5:
        seq = [mirror_anatomical_frame(f) for f in seq]

    # 2. Random temporal start/end crop jitter (±12%) -> imperfect sign boundaries
    if len(seq) >= 16 and rng.random() < 0.7:
        max_trim = max(1, int(len(seq) * 0.12))
        trim_start = int(rng.integers(0, max_trim + 1))
        trim_end = int(rng.integers(0, max_trim + 1))
        if len(seq) - trim_start - trim_end >= 10:
            seq = seq[trim_start : len(seq) - trim_end if trim_end > 0 else len(seq)]

    # 3. Non-linear time warping + temporal stretch (0.7x–1.35x) + variable FPS (8–24 FPS)
    time_scale = float(rng.uniform(0.70, 1.35))
    target_fps = float(rng.uniform(10.0, 24.0))
    orig_dur = max((seq[-1].timestamp_ms - seq[0].timestamp_ms) / 1000.0, 0.35)
    new_dur = orig_dur * time_scale
    n_samples = max(10, int(round(new_dur * target_fps)))

    u = np.linspace(0.0, 1.0, n_samples)
    # Smooth monotonic warp simulating natural acceleration/hesitation
    warp_amp = float(rng.uniform(-0.18, 0.18))
    u_warped = np.clip(u + warp_amp * np.sin(math.pi * u), 0.0, 1.0)
    sample_idx = u_warped * (len(seq) - 1)

    resampled: List[RawHolisticFrame] = []
    for k, idx_f in enumerate(sample_idx):
        f = copy.deepcopy(seq[int(round(idx_f))])
        f.timestamp_ms = int(round(k * (1000.0 / target_fps)))
        resampled.append(f)
    seq = resampled

    # 4. 3D camera tilt rotation + scale + anatomical proportion jitter + translation
    rx = math.radians(float(rng.uniform(-12.0, 12.0)))
    ry = math.radians(float(rng.uniform(-16.0, 16.0)))
    rz = math.radians(float(rng.uniform(-12.0, 12.0)))
    rot = _rot_matrix_xyz(rx, ry, rz)

    scale = float(rng.uniform(0.85, 1.15))
    # Subtle body proportion jitter (wider/narrower shoulders & taller/shorter torso)
    prop_scale = np.array(
        [rng.uniform(0.92, 1.08), rng.uniform(0.92, 1.08), rng.uniform(0.92, 1.08)],
        dtype=np.float64,
    )
    shift = np.array(
        [rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08), rng.uniform(-0.03, 0.03)],
        dtype=np.float64,
    )
    center = np.array([0.5, 0.5, 0.0], dtype=np.float64)
    noise_std = float(rng.uniform(0.002, 0.008))

    # Smooth trajectory drift simulating imperfect hand execution
    hand_drift_amp = rng.normal(0.0, 0.012, size=3)
    hand_drift_phase = float(rng.uniform(0.0, math.pi))

    # Burst occlusion: drop 1–4 consecutive frames of one hand occasionally
    burst_start_l = int(rng.integers(0, len(seq))) if rng.random() < 0.25 else -10
    burst_len_l = int(rng.integers(1, 5))
    burst_start_r = int(rng.integers(0, len(seq))) if rng.random() < 0.25 else -10
    burst_len_r = int(rng.integers(1, 5))

    def _transform_pts(
        arr: Optional[np.ndarray],
        extra_drift: Optional[np.ndarray] = None,
        local_jitter: float = 0.0,
    ) -> Optional[np.ndarray]:
        if arr is None:
            return None
        out = arr.copy().astype(np.float64)
        xyz = (out[:, :3] - center) * prop_scale
        xyz = (xyz @ rot.T) * scale + center + shift
        if extra_drift is not None:
            xyz += extra_drift
        xyz += rng.normal(0.0, noise_std + local_jitter, size=xyz.shape)
        out[:, :3] = xyz
        return out

    # Simulate vertical smartphone framing (480x640 portrait + hips out of frame + close-up zoom)
    # on 55% of augmented clips so the TFLite model generalizes natively to close-up mobile cameras.
    simulate_mobile_portrait = rng.random() < 0.55
    simulate_closeup = simulate_mobile_portrait and (rng.random() < 0.50)
    simulate_shoulders_cropped = simulate_closeup and (rng.random() < 0.45)
    simulate_hand_only = simulate_closeup and (not simulate_shoulders_cropped) and (rng.random() < 0.25)
    closeup_zoom = float(rng.uniform(1.22, 1.58)) if simulate_closeup else 1.0
    closeup_y_shift = float(rng.uniform(0.06, 0.16)) if simulate_closeup else 0.0

    def _apply_closeup(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if arr is None or not simulate_closeup:
            return arr
        out = arr.copy()
        # Zoom around upper-center (head/chest) and compress Z slightly like close phone lens
        out[:, 0] = (out[:, 0] - 0.5) * closeup_zoom + 0.5
        out[:, 1] = (out[:, 1] - 0.35) * closeup_zoom + 0.35 + closeup_y_shift
        out[:, 2] = out[:, 2] * (closeup_zoom * 0.72)
        return out

    augmented: List[RawHolisticFrame] = []
    for t_idx, f in enumerate(seq):
        u_t = t_idx / max(len(seq) - 1, 1)
        drift = hand_drift_amp * math.sin(math.pi * u_t + hand_drift_phase)

        drop_l = (burst_start_l <= t_idx < burst_start_l + burst_len_l) or (rng.random() < 0.04)
        drop_r = (burst_start_r <= t_idx < burst_start_r + burst_len_r) or (rng.random() < 0.04)

        pose = None if simulate_hand_only else _apply_closeup(_transform_pts(f.pose))
        if simulate_mobile_portrait and pose is not None and len(pose) >= 25:
            # Hide hips (visibility -> 0.0) to match torso-up smartphone framing
            pose[23, 3] = 0.0
            pose[24, 3] = 0.0
            if simulate_closeup:
                # Simulate elbows/shoulders near or below bottom edge of selfie camera
                if pose[13, 1] > 0.92:
                    pose[13, 3] = float(rng.uniform(0.05, 0.25))
                if pose[14, 1] > 0.92:
                    pose[14, 3] = float(rng.uniform(0.05, 0.25))
                if simulate_shoulders_cropped:
                    pose[11, 3] = float(rng.uniform(0.10, 0.36))
                    pose[12, 3] = float(rng.uniform(0.10, 0.36))
        face = None if rng.random() < 0.05 else _apply_closeup(_transform_pts(f.face))
        lh = None if drop_l else _apply_closeup(_transform_pts(f.left_hand, extra_drift=drift, local_jitter=0.002))
        rh = None if drop_r else _apply_closeup(_transform_pts(f.right_hand, extra_drift=drift, local_jitter=0.002))

        augmented.append(
            RawHolisticFrame(
                timestamp_ms=f.timestamp_ms,
                width=480 if simulate_mobile_portrait else f.width,
                height=640 if simulate_mobile_portrait else f.height,
                pose=pose,
                face=face,
                left_hand=lh,
                right_hand=rh,
            )
        )
    return augmented
