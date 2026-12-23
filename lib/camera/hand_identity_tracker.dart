import 'dart:math' as math;

import 'holistic_frame.dart';

/// Resolve identity once, in unmirrored camera coordinates. The overlay,
/// recognizer and avatar must all use the same anatomical assignment.
///
/// Prioritizes 3D finger anatomy (finger flexion + thumb opposition relative to
/// palm normal) over camera X location so crossed hands retain true identity.
class HandIdentityTracker {
  final _left = _WristTrack();
  final _right = _WristTrack();
  bool? _front;
  int _historyOverrideStreak = 0;

  /// Computes 3D anatomical chirality strictly from the 21 hand landmarks:
  /// - Negative => anatomical LEFT hand
  /// - Positive => anatomical RIGHT hand
  /// - Near 0 => flat/edge-on hand with ambiguous flexion
  /// Completely invariant to camera X/Y position and 3D hand rotation.
  static double fingerChiralityScore(List<Landmark3D> hand, double aspect) {
    if (hand.length < 21) return 0.0;
    Landmark3D iso(int i) =>
        Landmark3D(hand[i].x * aspect, hand[i].y, hand[i].z * aspect);

    final w = iso(0);
    final vi = iso(5) - w;
    final vk = iso(17) - w;
    var nx = vi.y * vk.z - vi.z * vk.y;
    var ny = vi.z * vk.x - vi.x * vk.z;
    var nz = vi.x * vk.y - vi.y * vk.x;
    final nLen = math.sqrt(nx * nx + ny * ny + nz * nz);
    if (nLen < 1e-5) return 0.0;
    nx /= nLen;
    ny /= nLen;
    nz /= nLen;

    double score = 0.0;
    double weightSum = 0.0;
    const fingers = [
      [5, 6, 7, 8],
      [9, 10, 11, 12],
      [13, 14, 15, 16],
      [17, 18, 19, 20],
    ];
    for (final f in fingers) {
      final p0 = iso(f[0]);
      final p1 = iso(f[1]);
      final p2 = iso(f[2]);
      final p3 = iso(f[3]);
      final u1 = p1 - p0;
      final u2 = p2 - p1;
      final u3 = p3 - p2;
      final l1 = math.sqrt(u1.x * u1.x + u1.y * u1.y + u1.z * u1.z);
      final l2 = math.sqrt(u2.x * u2.x + u2.y * u2.y + u2.z * u2.z);
      final l3 = math.sqrt(u3.x * u3.x + u3.y * u3.y + u3.z * u3.z);
      if (l1 > 1e-5 && l2 > 1e-5) {
        final bx = u2.x / l2 - u1.x / l1;
        final by = u2.y / l2 - u1.y / l1;
        final bz = u2.z / l2 - u1.z / l1;
        score += bx * nx + by * ny + bz * nz;
        weightSum += 1.0;
      }
      if (l2 > 1e-5 && l3 > 1e-5) {
        final bx = u3.x / l3 - u2.x / l2;
        final by = u3.y / l3 - u2.y / l2;
        final bz = u3.z / l3 - u2.z / l2;
        score += bx * nx + by * ny + bz * nz;
        weightSum += 1.0;
      }
    }
    final thumbToIdx = iso(4) - iso(5);
    final tLen = math.sqrt(
      thumbToIdx.x * thumbToIdx.x +
          thumbToIdx.y * thumbToIdx.y +
          thumbToIdx.z * thumbToIdx.z,
    );
    if (tLen > 1e-5) {
      score += 0.8 *
          ((thumbToIdx.x * nx + thumbToIdx.y * ny + thumbToIdx.z * nz) / tLen);
      weightSum += 0.8;
    }
    return weightSum > 0 ? score / weightSum : 0.0;
  }

  HolisticFrame update(HolisticFrame f) {
    final t = f.timestampMs;
    final aspect = f.aspectRatio;
    if (_front != f.isFrontCamera) {
      _left.clear();
      _right.clear();
      _historyOverrideStreak = 0;
      _front = f.isFrontCamera;
    }
    final pastL = _left.predict(t), pastR = _right.predict(t);
    if (!f.hasAnyHand) {
      _historyOverrideStreak = 0;
      return f;
    }

    double distance(Landmark3D a, Landmark3D b) {
      final dx = (a.x - b.x) * aspect, dy = a.y - b.y;
      return math.sqrt(dx * dx + dy * dy);
    }

    Landmark3D? joint(int i, {double minVis = 0.55}) {
      if (!f.hasPose) return null;
      final p = f.pose[i];
      return p.visibility > minVis && p.presence > 0.5 ? p : null;
    }

    final poseL = joint(15), poseR = joint(16);
    final elbowL = joint(13, minVis: 0.45), elbowR = joint(14, minVis: 0.45);

    var l = f.leftHand, r = f.rightHand;
    // A duplicate must agree at the wrist AND at least 2 of 3 palm knuckles
    // scaled to palm size. Touching wrists with diverging knuckles stay two hands.
    if (f.hasLeftHand && f.hasRightHand) {
      final size = (distance(l[0], l[9]) + distance(r[0], r[9])) / 2;
      final tolerance = (size * 0.42).clamp(0.016, 0.075);
      int knuckleMatches = 0;
      for (final i in const [5, 9, 17]) {
        if (distance(l[i], r[i]) < tolerance) knuckleMatches++;
      }
      if (distance(l[0], r[0]) < tolerance && knuckleMatches >= 2) {
        final chi = fingerChiralityScore(l, aspect);
        final a = pastL ?? poseL ?? elbowL;
        final b = pastR ?? poseR ?? elbowR;
        final keepLeft = chi.abs() >= 0.07
            ? chi < 0
            : (a != null || b != null
                ? (a == null ? 0.18 : distance(l.first, a)) <=
                    (b == null ? 0.18 : distance(r.first, b))
                : true);
        if (keepLeft) {
          r = const [];
        } else {
          l = const [];
        }
      }
    }

    final chiL = l.length >= 21 ? fingerChiralityScore(l, aspect) : 0.0;
    final chiR = r.length >= 21 ? fingerChiralityScore(r, aspect) : 0.0;

    // Penalize assigning a hand whose 3D finger anatomy contradicts the slot.
    double chiralityPenalty(double chi, bool isLeftSlot) {
      if (chi.abs() < 0.07) return 0.0;
      final wrongSlot = isLeftSlot ? (chi > 0) : (chi < 0);
      if (!wrongSlot) return 0.0;
      return 0.34 * (chi.abs() / 0.16).clamp(0.35, 1.0);
    }

    double cost(
      List<Landmark3D> h,
      double chi,
      bool isLeftSlot,
      Landmark3D? wristBody,
      Landmark3D? elbowBody,
      Landmark3D? predicted,
    ) {
      if (h.isEmpty) return 0;
      final d = wristBody != null
          ? math.min(0.22, distance(h.first, wristBody))
          : (elbowBody != null
              ? 0.08 + 0.35 * math.min(0.28, distance(h.first, elbowBody))
              : 0.14);
      final history = predicted == null
          ? 0.25
          : math.min(0.25, distance(h.first, predicted));
      return d + 0.85 * history + chiralityPenalty(chi, isLeftSlot);
    }

    final same = cost(l, chiL, true, poseL, elbowL, pastL) +
        cost(r, chiR, false, poseR, elbowR, pastR);
    final swap = cost(r, chiR, true, poseL, elbowL, pastL) +
        cost(l, chiL, false, poseR, elbowR, pastR);
    final poseOrFingerBackedSwap =
        (cost(r, chiR, true, poseL, elbowL, null) +
                cost(l, chiL, false, poseR, elbowR, null) +
                0.04 <
            cost(l, chiL, true, poseL, elbowL, null) +
                cost(r, chiR, false, poseR, elbowR, null));

    bool didSwap = false;
    if (swap + 0.055 < same) {
      // If overriding the detector purely from track history (no pose/finger
      // evidence), rescue 1..3-frame blips but self-correct after 4 consistent
      // frames so a noisy entry frame can NEVER lock the wrong hand forever!
      if (!poseOrFingerBackedSwap && l.isEmpty != r.isEmpty) {
        final lone = l.isNotEmpty ? l.first : r.first;
        final otherPast = l.isNotEmpty ? pastR : pastL;
        final nearOtherTrack =
            otherPast != null && distance(lone, otherPast) < 0.14;
        if (nearOtherTrack && _historyOverrideStreak < 3) {
          (l, r) = (r, l);
          didSwap = true;
          _historyOverrideStreak++;
        } else {
          _historyOverrideStreak = 0;
          if (l.isNotEmpty) {
            _right.clear();
          } else {
            _left.clear();
          }
        }
      } else {
        (l, r) = (r, l);
        didSwap = true;
        _historyOverrideStreak = 0;
      }
    } else {
      _historyOverrideStreak = 0;
    }

    if (l.isNotEmpty) _left.add(l.first, t);
    if (r.isNotEmpty) _right.add(r.first, t);
    if (!didSwap && identical(l, f.leftHand) && identical(r, f.rightHand)) {
      return f;
    }
    return HolisticFrame(
      timestampMs: t,
      frameWidth: f.frameWidth,
      frameHeight: f.frameHeight,
      isFrontCamera: f.isFrontCamera,
      pose: f.pose,
      face: f.face,
      faceFull: f.faceFull,
      faceOval: f.faceOval,
      leftHand: l,
      rightHand: r,
    );
  }
}

class _WristTrack {
  Landmark3D? last;
  Landmark3D velocity = Landmark3D.zero;
  int time = 0;

  void clear() {
    last = null;
    velocity = Landmark3D.zero;
  }

  Landmark3D? predict(int t) {
    final dt = t - time;
    if (dt > 260 || dt <= 0) clear();
    return last == null ? null : last! + velocity * math.min(dt, 85).toDouble();
  }

  void add(Landmark3D p, int t) {
    if (last != null && t > time) {
      final v = (p - last!) / (t - time).toDouble();
      velocity = Landmark3D(
        v.x.clamp(-0.0018, 0.0018),
        v.y.clamp(-0.0018, 0.0018),
        0,
      );
    }
    last = p;
    time = t;
  }
}
