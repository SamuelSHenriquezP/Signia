"""
Exact 509-dim 3D holistic feature extractor for Signia LSC.
Maintains numerical parity with `lib/features/holistic_feature_extractor.dart`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SEQUENCE_LENGTH = 48
FEATURE_DIM = 509
MAX_INTERPOLATION_GAP = 3
EPS = 1e-6

POSE_DIM = 39
HAND_DIM = 85
FACE_DIM = 166
RELATIONS_DIM = 22
KINEMATIC_STATE_DIM = 48
DYNAMICS_DIM = 99
MASKS_DIM = 13

POSE_OFFSET = 0
LEFT_HAND_OFFSET = POSE_OFFSET + POSE_DIM  # 39
RIGHT_HAND_OFFSET = LEFT_HAND_OFFSET + HAND_DIM  # 124
FACE_OFFSET = RIGHT_HAND_OFFSET + HAND_DIM  # 209
RELATIONS_OFFSET = FACE_OFFSET + FACE_DIM  # 375
DYNAMICS_OFFSET = RELATIONS_OFFSET + RELATIONS_DIM  # 397
MASKS_OFFSET = DYNAMICS_OFFSET + DYNAMICS_DIM  # 496

POSE_KEY_INDICES = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24]
POSE_VIS_JOINT_INDICES = [11, 12, 13, 14, 15, 16]

# Exact 52-point semantic RNM subset indices into MediaPipe Face Mesh (468 pts)
FACE_SUBSET_INDICES = [
    # Left eyebrow (0..4)
    70, 63, 105, 66, 107,
    # Right eyebrow (5..9)
    336, 296, 334, 293, 300,
    # Left eye (10..15)
    33, 160, 158, 133, 153, 144,
    # Right eye (16..21)
    362, 385, 387, 263, 373, 380,
    # Nose (22..27)
    168, 6, 197, 1, 98, 327,
    # Outer lips (28..37)
    61, 40, 37, 0, 267, 270, 291, 314, 17, 84,
    # Inner lips (38..43)
    78, 81, 13, 311, 308, 14,
    # Contour / forehead / chin / cheeks (44..51)
    10, 152, 234, 454, 172, 397, 50, 280,
]

FACE_IDX_LEFT_BROW_MID = 2
FACE_IDX_LEFT_BROW_INNER = 4
FACE_IDX_RIGHT_BROW_INNER = 5
FACE_IDX_RIGHT_BROW_MID = 7
FACE_IDX_LEFT_EYE_OUTER = 10
FACE_IDX_LEFT_EYE_UPPER1 = 11
FACE_IDX_LEFT_EYE_UPPER2 = 12
FACE_IDX_LEFT_EYE_INNER = 13
FACE_IDX_LEFT_EYE_LOWER2 = 14
FACE_IDX_LEFT_EYE_LOWER1 = 15
FACE_IDX_RIGHT_EYE_INNER = 16
FACE_IDX_RIGHT_EYE_UPPER1 = 17
FACE_IDX_RIGHT_EYE_UPPER2 = 18
FACE_IDX_RIGHT_EYE_OUTER = 19
FACE_IDX_RIGHT_EYE_LOWER2 = 20
FACE_IDX_RIGHT_EYE_LOWER1 = 21
FACE_IDX_NOSE_TIP = 25
FACE_IDX_LIP_LEFT_CORNER = 28
FACE_IDX_LIP_RIGHT_CORNER = 34
FACE_IDX_LIP_UPPER_INNER = 40
FACE_IDX_LIP_LOWER_INNER = 43
FACE_IDX_FOREHEAD = 44
FACE_IDX_CHIN = 45

FINGERTIP_INDICES = [4, 8, 12, 16, 20]
FINGER_ANGLE_TRIPLETS = [
    (1, 2, 3),
    (2, 3, 4),
    (5, 6, 7),
    (6, 7, 8),
    (9, 10, 11),
    (10, 11, 12),
    (13, 14, 15),
    (14, 15, 16),
    (17, 18, 19),
    (18, 19, 20),
]


@dataclass
class RawHolisticFrame:
    timestamp_ms: int
    width: int = 480
    height: int = 640
    # pose: (33, 5) [x, y, z, visibility, presence] or None
    pose: Optional[np.ndarray] = None
    # face: (52, 3) or (468, 3) or None
    face: Optional[np.ndarray] = None
    # left_hand / right_hand: (21, 3) or None
    left_hand: Optional[np.ndarray] = None
    right_hand: Optional[np.ndarray] = None


def _dist3(a: np.ndarray, b: np.ndarray) -> float:
    d = a - b
    return float(math.sqrt(float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])))


def _norm3(v: np.ndarray) -> float:
    return float(math.sqrt(float(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])))


def _angle_cosine(u: np.ndarray, v: np.ndarray) -> float:
    nu = _norm3(u)
    nv = _norm3(v)
    if nu < EPS or nv < EPS:
        return 0.0
    c = float(np.dot(u, v) / (nu * nv))
    return max(-1.0, min(1.0, c))


def _eye_aspect_ratio(
    outer: np.ndarray,
    inner: np.ndarray,
    up1: np.ndarray,
    up2: np.ndarray,
    lo1: np.ndarray,
    lo2: np.ndarray,
) -> float:
    horiz = max(_dist3(outer, inner), EPS)
    v1 = _dist3(up1, lo1)
    v2 = _dist3(up2, lo2)
    return max(0.0, min(1.5, (v1 + v2) / (2.0 * horiz)))


def _to_isotropic(pts: np.ndarray, aspect: float) -> np.ndarray:
    out = pts.astype(np.float64, copy=True)
    out[..., 0] *= aspect
    out[..., 2] *= aspect
    return out


class HolisticFeatureExtractor:
    """Stateful extractor matching `lib/features/holistic_feature_extractor.dart`."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._last_left: Optional[np.ndarray] = None
        self._missing_left = 0
        self._last_right: Optional[np.ndarray] = None
        self._missing_right = 0
        self._last_face: Optional[np.ndarray] = None
        self._missing_face = 0

        self._prev_kinematic: Optional[np.ndarray] = None
        self._prev_velocity: Optional[np.ndarray] = None
        self._prev_ts_ms: Optional[int] = None
        self._prev_has_left = False
        self._prev_has_right = False
        self._prev_has_face = False
        self._prev_has_pose = False
        self._prev_ref_mode = -1
        self._prev_left_depth: Optional[Tuple[float, Optional[float], int]] = None
        self._prev_right_depth: Optional[Tuple[float, Optional[float], int]] = None

    @staticmethod
    def _measure_hand_depth(
        hand_raw: Optional[np.ndarray],
        pose_raw: Optional[np.ndarray],
        face_raw: Optional[np.ndarray],
        aspect: float,
        is_left: bool,
    ) -> Optional[Tuple[float, Optional[float], int]]:
        if hand_raw is None or len(hand_raw) < 21:
            return None

        def _d(a: np.ndarray, b: np.ndarray) -> float:
            dx = (float(a[0]) - float(b[0])) * aspect
            dy = float(a[1]) - float(b[1])
            dz = (float(a[2]) - float(b[2])) * aspect
            return math.sqrt(dx * dx + dy * dy + dz * dz)

        palm = (
            _d(hand_raw[0], hand_raw[5])
            + _d(hand_raw[0], hand_raw[9])
            + _d(hand_raw[0], hand_raw[13])
            + _d(hand_raw[0], hand_raw[17])
            + _d(hand_raw[5], hand_raw[17])
        ) / 5.0
        if not math.isfinite(palm) or palm < 0.009:
            return None

        if pose_raw is not None and len(pose_raw) >= 33:
            a = pose_raw[11]
            b = pose_raw[12]
            width = _d(a[:3], b[:3])
            vis_a = float(a[3]) if len(a) > 3 else 1.0
            vis_b = float(b[3]) if len(b) > 3 else 1.0
            if vis_a > 0.45 and vis_b > 0.45 and 0.09 < width < 1.25:
                w = pose_raw[15 if is_left else 16]
                vis_w = float(w[3]) if len(w) > 3 else 1.0
                pres_w = float(w[4]) if len(w) > 4 else 1.0
                z = (float(w[2]) - 0.5 * (float(a[2]) + float(b[2]))) * aspect / width
                reliable = (
                    vis_w > 0.5
                    and pres_w > 0.5
                    and math.isfinite(z)
                    and abs(float(w[0]) - float(hand_raw[0, 0])) * aspect < 0.12
                    and abs(float(w[1]) - float(hand_raw[0, 1])) < 0.12
                )
                return (palm / (width * 0.23), max(-1.8, min(0.35, z)) if reliable else None, 2)

        if face_raw is not None and len(face_raw) >= 52:
            f_h = float(face_raw[FACE_IDX_CHIN, 1]) - float(face_raw[FACE_IDX_FOREHEAD, 1])
            if 0.055 < f_h < 1.5:
                return (palm / (f_h * 0.45), None, 1)

        return (palm / (aspect * 0.14), None, 0)

    @staticmethod
    def _depth_change(
        current: Optional[Tuple[float, Optional[float], int]],
        previous: Optional[Tuple[float, Optional[float], int]],
    ) -> float:
        if current is None or previous is None or current[2] != previous[2]:
            return 0.0
        by_size = -math.log(max(current[0], EPS) / max(previous[0], EPS))
        now_z, prev_z = current[1], previous[1]
        delta = (
            0.55 * (now_z - prev_z) + 0.45 * by_size
            if (now_z is not None and prev_z is not None)
            else by_size
        )
        return 0.0 if abs(delta) < 0.015 else max(-0.35, min(0.35, delta))

    def _resolve_gap(
        self,
        current: Optional[np.ndarray],
        last: Optional[np.ndarray],
        missing_count: int,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], int, bool, float]:
        if current is not None and len(current) > 0:
            return current, current, 0, False, 1.0
        if last is not None and missing_count < MAX_INTERPOLATION_GAP:
            nxt = missing_count + 1
            conf = max(0.2, min(1.0, 1.0 - nxt * 0.2))
            return last, last, nxt, True, conf
        return None, None, MAX_INTERPOLATION_GAP, False, 0.0

    def extract(self, frame: RawHolisticFrame) -> np.ndarray:
        aspect = frame.width / frame.height if frame.height > 0 else 0.75
        out = np.zeros(FEATURE_DIM, dtype=np.float32)

        pose_iso = None
        if frame.pose is not None and len(frame.pose) >= 33:
            pose_iso = frame.pose[:33].astype(np.float64, copy=True)
            pose_iso[:, 0] *= aspect
            pose_iso[:, 2] *= aspect

        raw_left = (
            _to_isotropic(frame.left_hand[:21, :3], aspect)
            if frame.left_hand is not None and len(frame.left_hand) >= 21
            else None
        )
        raw_right = (
            _to_isotropic(frame.right_hand[:21, :3], aspect)
            if frame.right_hand is not None and len(frame.right_hand) >= 21
            else None
        )

        raw_face = None
        if frame.face is not None:
            if len(frame.face) >= 468:
                raw_face = _to_isotropic(frame.face[FACE_SUBSET_INDICES, :3], aspect)
            elif len(frame.face) >= 52:
                raw_face = _to_isotropic(frame.face[:52, :3], aspect)

        left_iso, self._last_left, self._missing_left, interp_l, conf_l = self._resolve_gap(
            raw_left, self._last_left, self._missing_left
        )
        right_iso, self._last_right, self._missing_right, interp_r, conf_r = self._resolve_gap(
            raw_right, self._last_right, self._missing_right
        )
        face_iso, self._last_face, self._missing_face, interp_f, conf_f = self._resolve_gap(
            raw_face, self._last_face, self._missing_face
        )

        has_pose = pose_iso is not None
        has_left = left_iso is not None
        has_right = right_iso is not None
        has_face = face_iso is not None

        shoulder_mid = np.array([0.5 * aspect, 0.72, 0.0], dtype=np.float64)
        shoulder_width = 0.34 * aspect
        ref_mode = 3
        if has_pose:
            l_sh = pose_iso[11, :3]
            r_sh = pose_iso[12, :3]
            raw_l = frame.pose[11]
            raw_r = frame.pose[12]
            vis_l = float(raw_l[3]) if len(raw_l) > 3 else 1.0
            vis_r = float(raw_r[3]) if len(raw_r) > 3 else 1.0
            shoulders_reliable = (
                vis_l > 0.42
                and vis_r > 0.42
                and 0.01 < float(raw_l[0]) < 0.99
                and 0.01 < float(raw_r[0]) < 0.99
                and 0.05 < float(raw_l[1]) < 0.98
                and 0.05 < float(raw_r[1]) < 0.98
            )
            if shoulders_reliable:
                ref_mode = 0
                shoulder_mid = 0.5 * (l_sh + r_sh)
                shoulder_width = max(_dist3(l_sh, r_sh), 0.05)
            else:
                raw_nose = frame.pose[0]
                vis_nose = float(raw_nose[3]) if len(raw_nose) > 3 else 1.0
                if vis_nose > 0.35:
                    ref_mode = 1
                    nose = pose_iso[0, :3]
                    est_sw: Optional[float] = None
                    vis_le = float(frame.pose[7, 3]) if frame.pose.shape[1] > 3 else 1.0
                    vis_re = float(frame.pose[8, 3]) if frame.pose.shape[1] > 3 else 1.0
                    if vis_le > 0.35 and vis_re > 0.35:
                        ear_dist = math.hypot(
                            float(pose_iso[7, 0] - pose_iso[8, 0]),
                            float(pose_iso[7, 1] - pose_iso[8, 1]),
                        )
                        if ear_dist > 0.03:
                            est_sw = ear_dist * 3.05
                    if est_sw is None:
                        vis_ley = float(frame.pose[2, 3]) if frame.pose.shape[1] > 3 else 1.0
                        vis_rey = float(frame.pose[5, 3]) if frame.pose.shape[1] > 3 else 1.0
                        if vis_ley > 0.35 and vis_rey > 0.35:
                            eye_dist = math.hypot(
                                float(pose_iso[2, 0] - pose_iso[5, 0]),
                                float(pose_iso[2, 1] - pose_iso[5, 1]),
                            )
                            if eye_dist > 0.02:
                                est_sw = eye_dist * 5.2
                    sw = max(0.10, min(1.25, est_sw if est_sw is not None else max(_dist3(l_sh, r_sh), 0.28 * aspect)))
                    shoulder_width = sw
                    shoulder_mid = np.array(
                        [nose[0], nose[1] + sw * 0.56, nose[2] + sw * 0.12],
                        dtype=np.float64,
                    )
                else:
                    ref_mode = 2
                    shoulder_mid = 0.5 * (l_sh + r_sh)
                    shoulder_width = max(_dist3(l_sh, r_sh), 0.08)
        elif has_left or has_right:
            shoulder_width = 0.60 * aspect

        # Block A: Pose (39)
        if has_pose:
            ptr = POSE_OFFSET
            for idx in POSE_KEY_INDICES:
                norm = (pose_iso[idx, :3] - shoulder_mid) / shoulder_width
                out[ptr : ptr + 3] = norm
                ptr += 3

        # Block B1 & B2: Left & Right Hands (85 each)
        left_wrist_sh = np.zeros(3, dtype=np.float64)
        left_palm_sh = np.zeros(3, dtype=np.float64)
        left_tips_local = np.zeros((5, 3), dtype=np.float64)
        if has_left:
            left_wrist_sh, left_palm_sh, left_tips_local = self._write_hand_block(
                out, LEFT_HAND_OFFSET, left_iso, shoulder_mid, shoulder_width, True
            )

        right_wrist_sh = np.zeros(3, dtype=np.float64)
        right_palm_sh = np.zeros(3, dtype=np.float64)
        right_tips_local = np.zeros((5, 3), dtype=np.float64)
        if has_right:
            right_wrist_sh, right_palm_sh, right_tips_local = self._write_hand_block(
                out, RIGHT_HAND_OFFSET, right_iso, shoulder_mid, shoulder_width, False
            )

        # Block C: Face RNM (166)
        head_pitch = head_yaw = head_roll = 0.0
        if has_face:
            head_pitch, head_yaw, head_roll = self._write_face_block(out, FACE_OFFSET, face_iso)

        # Block D: Relations (22)
        self._write_relations_block(
            out,
            RELATIONS_OFFSET,
            has_pose,
            pose_iso,
            has_face,
            face_iso,
            has_left,
            left_iso,
            left_palm_sh,
            has_right,
            right_iso,
            right_palm_sh,
            shoulder_mid,
            shoulder_width,
        )

        # Block E: Dynamics (99)
        kinematic = np.zeros(KINEMATIC_STATE_DIM, dtype=np.float32)
        if has_left:
            kinematic[0:3] = left_wrist_sh
            kinematic[12:27] = left_tips_local.reshape(-1)
        if has_right:
            kinematic[3:6] = right_wrist_sh
            kinematic[27:42] = right_tips_local.reshape(-1)
        if has_pose:
            kinematic[6:9] = (pose_iso[13, :3] - shoulder_mid) / shoulder_width
            kinematic[9:12] = (pose_iso[14, :3] - shoulder_mid) / shoulder_width
            kinematic[42:45] = (pose_iso[0, :3] - shoulder_mid) / shoulder_width
        kinematic[45] = head_pitch
        kinematic[46] = head_yaw
        kinematic[47] = head_roll

        velocity = np.zeros(KINEMATIC_STATE_DIM, dtype=np.float32)
        accel = np.zeros(KINEMATIC_STATE_DIM, dtype=np.float32)
        raw_face_52 = (
            frame.face[FACE_SUBSET_INDICES, :3]
            if (frame.face is not None and len(frame.face) >= 468)
            else (frame.face[:52, :3] if (frame.face is not None and len(frame.face) >= 52) else None)
        )
        left_depth = self._measure_hand_depth(
            frame.left_hand, frame.pose, raw_face_52, aspect, True
        )
        right_depth = self._measure_hand_depth(
            frame.right_hand, frame.pose, raw_face_52, aspect, False
        )

        if self._prev_kinematic is not None and self._prev_ts_ms is not None:
            raw_dt = (frame.timestamp_ms - self._prev_ts_ms) / 1000.0
            dt = max(1.0 / 60.0, min(0.20, raw_dt))
            same_ref = self._prev_ref_mode == ref_mode
            valid_left = has_left and self._prev_has_left
            valid_right = has_right and self._prev_has_right
            valid_pose = has_pose and self._prev_has_pose and same_ref
            valid_mask = self._kinematic_valid_mask(
                valid_left,
                valid_right,
                has_face and self._prev_has_face,
                valid_pose,
            )
            if not same_ref:
                valid_mask[0:6] = False
            diff = (kinematic - self._prev_kinematic) / dt
            velocity = np.where(valid_mask, np.clip(diff, -15.0, 15.0), 0.0).astype(np.float32)
            continuous = 0.0 < raw_dt <= 0.35
            velocity[2] = (
                max(-15.0, min(15.0, self._depth_change(left_depth, self._prev_left_depth) / max(1.0 / 60.0, raw_dt)))
                if (continuous and valid_left and left_depth is not None)
                else 0.0
            )
            velocity[5] = (
                max(-15.0, min(15.0, self._depth_change(right_depth, self._prev_right_depth) / max(1.0 / 60.0, raw_dt)))
                if (continuous and valid_right and right_depth is not None)
                else 0.0
            )
            if self._prev_velocity is not None:
                vdiff = (velocity - self._prev_velocity) / dt
                accel = np.where(valid_mask, np.clip(vdiff, -40.0, 40.0), 0.0).astype(np.float32)

        out[DYNAMICS_OFFSET : DYNAMICS_OFFSET + 48] = velocity
        out[DYNAMICS_OFFSET + 48 : DYNAMICS_OFFSET + 96] = accel
        out[DYNAMICS_OFFSET + 96] = _norm3(velocity[0:3])
        out[DYNAMICS_OFFSET + 97] = _norm3(velocity[3:6])
        out[DYNAMICS_OFFSET + 98] = _norm3(velocity[45:48])

        self._prev_kinematic = kinematic
        self._prev_velocity = velocity
        self._prev_ts_ms = frame.timestamp_ms
        self._prev_has_left = has_left
        self._prev_has_right = has_right
        self._prev_has_face = has_face
        self._prev_has_pose = has_pose
        self._prev_ref_mode = ref_mode
        self._prev_left_depth = left_depth
        self._prev_right_depth = right_depth

        # Block F: Masks & Visibility (13)
        mptr = MASKS_OFFSET
        out[mptr] = conf_l if has_left else 0.0
        out[mptr + 1] = conf_r if has_right else 0.0
        out[mptr + 2] = conf_f if has_face else 0.0
        if has_pose:
            vis = np.clip(pose_iso[:, 3], 0.0, 1.0)
            out[mptr + 3] = float(np.mean(vis[POSE_KEY_INDICES]))
            for j, idx in enumerate(POSE_VIS_JOINT_INDICES):
                out[mptr + 4 + j] = float(vis[idx])
        out[mptr + 10] = 1.0 if interp_l else 0.0
        out[mptr + 11] = 1.0 if interp_r else 0.0
        out[mptr + 12] = 1.0 if interp_f else 0.0

        return out

    @staticmethod
    def _kinematic_valid_mask(
        has_left: bool, has_right: bool, has_face: bool, has_pose: bool
    ) -> np.ndarray:
        mask = np.zeros(KINEMATIC_STATE_DIM, dtype=bool)
        mask[0:3] = has_left
        mask[3:6] = has_right
        mask[6:12] = has_pose
        mask[12:27] = has_left
        mask[27:42] = has_right
        mask[42:45] = has_pose
        mask[45:48] = has_face
        return mask

    @staticmethod
    def _write_hand_block(
        out: np.ndarray,
        offset: int,
        hand_iso: np.ndarray,
        shoulder_mid: np.ndarray,
        shoulder_width: float,
        is_left: bool,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        wrist = hand_iso[0]
        middle_mcp = hand_iso[9]
        palm_size = max(_dist3(wrist, middle_mcp), 0.02)

        wrist_sh = (wrist - shoulder_mid) / shoulder_width
        palm_sh = (0.5 * (wrist + middle_mcp) - shoulder_mid) / shoulder_width

        ptr = offset
        out[ptr : ptr + 3] = wrist_sh
        ptr += 3

        local = (hand_iso - wrist) / palm_size
        out[ptr : ptr + 60] = local[1:21].reshape(-1)
        ptr += 60

        tips_local = local[FINGERTIP_INDICES]
        for i in range(5):
            out[ptr] = _norm3(tips_local[i])
            ptr += 1

        for a, b, c in FINGER_ANGLE_TRIPLETS:
            out[ptr] = _angle_cosine(local[a] - local[b], local[c] - local[b])
            ptr += 1

        for i in range(4):
            out[ptr] = _dist3(tips_local[i], tips_local[i + 1])
            ptr += 1

        v_index = local[5]
        v_pinky = local[17]
        cross = np.cross(v_pinky, v_index) if is_left else np.cross(v_index, v_pinky)
        nlen = max(_norm3(cross), EPS)
        out[ptr : ptr + 3] = cross / nlen
        return wrist_sh, palm_sh, tips_local

    @staticmethod
    def _write_face_block(
        out: np.ndarray, offset: int, face_iso: np.ndarray
    ) -> Tuple[float, float, float]:
        nose_tip = face_iso[FACE_IDX_NOSE_TIP]
        l_eye = face_iso[FACE_IDX_LEFT_EYE_OUTER]
        r_eye = face_iso[FACE_IDX_RIGHT_EYE_OUTER]
        interocular = max(_dist3(l_eye, r_eye), 0.02)

        local = (face_iso - nose_tip) / interocular
        ptr = offset
        out[ptr : ptr + 156] = local.reshape(-1)
        ptr += 156

        eye_vec = r_eye - l_eye
        roll = max(-1.0, min(1.0, math.atan2(eye_vec[1], eye_vec[0]) / math.pi))
        yaw = max(
            -1.0, min(1.0, math.atan2(-eye_vec[2], max(abs(eye_vec[0]), EPS)) / math.pi)
        )
        face_vert = face_iso[FACE_IDX_CHIN] - face_iso[FACE_IDX_FOREHEAD]
        pitch = max(
            -1.0, min(1.0, math.atan2(-face_vert[2], max(abs(face_vert[1]), EPS)) / math.pi)
        )
        out[ptr] = pitch
        out[ptr + 1] = yaw
        out[ptr + 2] = roll
        ptr += 3

        mouth_open = _dist3(local[FACE_IDX_LIP_UPPER_INNER], local[FACE_IDX_LIP_LOWER_INNER])
        mouth_width = _dist3(local[FACE_IDX_LIP_LEFT_CORNER], local[FACE_IDX_LIP_RIGHT_CORNER])
        l_brow_h = max(
            -1.5,
            min(1.5, float(local[FACE_IDX_LEFT_EYE_UPPER1, 1] - local[FACE_IDX_LEFT_BROW_MID, 1])),
        )
        r_brow_h = max(
            -1.5,
            min(1.5, float(local[FACE_IDX_RIGHT_EYE_UPPER1, 1] - local[FACE_IDX_RIGHT_BROW_MID, 1])),
        )
        brow_furrow = _dist3(local[FACE_IDX_LEFT_BROW_INNER], local[FACE_IDX_RIGHT_BROW_INNER])
        l_ear = _eye_aspect_ratio(
            local[FACE_IDX_LEFT_EYE_OUTER],
            local[FACE_IDX_LEFT_EYE_INNER],
            local[FACE_IDX_LEFT_EYE_UPPER1],
            local[FACE_IDX_LEFT_EYE_UPPER2],
            local[FACE_IDX_LEFT_EYE_LOWER1],
            local[FACE_IDX_LEFT_EYE_LOWER2],
        )
        r_ear = _eye_aspect_ratio(
            local[FACE_IDX_RIGHT_EYE_OUTER],
            local[FACE_IDX_RIGHT_EYE_INNER],
            local[FACE_IDX_RIGHT_EYE_UPPER1],
            local[FACE_IDX_RIGHT_EYE_UPPER2],
            local[FACE_IDX_RIGHT_EYE_LOWER1],
            local[FACE_IDX_RIGHT_EYE_LOWER2],
        )

        out[ptr : ptr + 7] = [
            mouth_open,
            mouth_width,
            l_brow_h,
            r_brow_h,
            brow_furrow,
            l_ear,
            r_ear,
        ]
        return pitch, yaw, roll

    @staticmethod
    def _write_relations_block(
        out: np.ndarray,
        offset: int,
        has_pose: bool,
        pose_iso: Optional[np.ndarray],
        has_face: bool,
        face_iso: Optional[np.ndarray],
        has_left: bool,
        left_iso: Optional[np.ndarray],
        left_palm_sh: np.ndarray,
        has_right: bool,
        right_iso: Optional[np.ndarray],
        right_palm_sh: np.ndarray,
        shoulder_mid: np.ndarray,
        shoulder_width: float,
    ) -> None:
        anchors = np.zeros((8, 3), dtype=np.float64)
        valid = np.zeros(8, dtype=bool)
        if has_pose and pose_iso is not None:
            nose = (pose_iso[0, :3] - shoulder_mid) / shoulder_width
            eyes_mid = (0.5 * (pose_iso[2, :3] + pose_iso[5, :3]) - shoulder_mid) / shoulder_width
            l_sh = (pose_iso[11, :3] - shoulder_mid) / shoulder_width
            r_sh = (pose_iso[12, :3] - shoulder_mid) / shoulder_width
            hips_visible = pose_iso[23, 3] > 0.35 and pose_iso[24, 3] > 0.35
            if hips_visible:
                hips_mid = (0.5 * (pose_iso[23, :3] + pose_iso[24, :3]) - shoulder_mid) / shoulder_width
            else:
                hips_mid = np.array([0.0, 1.35, 0.0], dtype=np.float64)
            anchors[0] = np.array([nose[0], nose[1] - 0.25, nose[2]])
            anchors[1] = eyes_mid
            anchors[2] = nose
            anchors[3] = np.array([nose[0], nose[1] + 0.22, nose[2]])
            anchors[4] = l_sh
            anchors[5] = r_sh
            anchors[6] = hips_mid * 0.35
            anchors[7] = hips_mid * 0.72
            valid[:] = True

        if has_face and face_iso is not None:
            anchors[0] = (face_iso[FACE_IDX_FOREHEAD] - shoulder_mid) / shoulder_width
            anchors[3] = (face_iso[FACE_IDX_CHIN] - shoulder_mid) / shoulder_width
            valid[0] = True
            valid[3] = True

        ptr = offset
        for z in range(8):
            out[ptr] = min(5.0, _dist3(left_palm_sh, anchors[z])) if (has_left and valid[z]) else 0.0
            ptr += 1
        for z in range(8):
            out[ptr] = min(5.0, _dist3(right_palm_sh, anchors[z])) if (has_right and valid[z]) else 0.0
            ptr += 1

        if has_left and has_right and left_iso is not None and right_iso is not None:
            palm_dist = min(5.0, _dist3(left_palm_sh, right_palm_sh))
            l_tips_sh = (left_iso[FINGERTIP_INDICES] - shoulder_mid) / shoulder_width
            r_tips_sh = (right_iso[FINGERTIP_INDICES] - shoulder_mid) / shoulder_width
            dists = np.linalg.norm(l_tips_sh[:, None, :] - r_tips_sh[None, :, :], axis=-1)
            min_tip = min(5.0, float(np.min(dists)))
            idx_dist = min(5.0, _dist3(l_tips_sh[1], r_tips_sh[1]))
            rel = np.clip(right_palm_sh - left_palm_sh, -5.0, 5.0)
            out[ptr : ptr + 6] = [palm_dist, min_tip, idx_dist, rel[0], rel[1], rel[2]]


def extract_sequence_features(
    frames: Sequence[RawHolisticFrame], target_length: int = SEQUENCE_LENGTH
) -> np.ndarray:
    """Extracts and resamples a sequence of RawHolisticFrame into shape (T, 509)."""
    extractor = HolisticFeatureExtractor()
    feats = [extractor.extract(f) for f in frames]
    return resample_sequence(feats, target_length=target_length)


def resample_sequence(
    frames: Sequence[np.ndarray], target_length: int = SEQUENCE_LENGTH
) -> np.ndarray:
    if len(frames) == 0:
        return np.zeros((target_length, FEATURE_DIM), dtype=np.float32)
    arr = np.asarray(frames, dtype=np.float32)
    if len(arr) == 1:
        return np.repeat(arr, target_length, axis=0)
    src_max = len(arr) - 1
    out = np.zeros((target_length, FEATURE_DIM), dtype=np.float32)
    for t in range(target_length):
        pos = (t * src_max) / (target_length - 1)
        lo = int(math.floor(pos))
        hi = min(lo + 1, src_max)
        alpha = pos - lo
        if alpha <= 1e-6:
            out[t] = arr[lo]
        else:
            out[t] = arr[lo] * (1.0 - alpha) + arr[hi] * alpha
    return out
