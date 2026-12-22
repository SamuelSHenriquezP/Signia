import 'dart:math' as math;

import 'holistic_frame.dart';

/// Resolve identity once, in unmirrored camera coordinates. The overlay,
/// recognizer and avatar must all use the same anatomical assignment.
class HandIdentityTracker {
  final _left = _WristTrack();
  final _right = _WristTrack();
  bool? _front;
  int _historyOverrideStreak = 0;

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
    final outline = f.outline;
    final double bodyCenterX = (f.hasPose &&
            f.pose[11].visibility > 0.40 &&
            f.pose[12].visibility > 0.40)
        ? (f.pose[11].x + f.pose[12].x) * 0.5
        : (outline?.centerX ??
            (f.hasPose && f.pose[0].visibility > 0.40 ? f.pose[0].x : 0.5));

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
        final a = pastL ?? poseL ?? elbowL;
        final b = pastR ?? poseR ?? elbowR;
        final keepLeft = a != null || b != null
            ? (a == null ? 0.18 : distance(l.first, a)) <=
                (b == null ? 0.18 : distance(r.first, b))
            : l.first.x > bodyCenterX;
        if (keepLeft) {
          r = const [];
        } else {
          l = const [];
        }
      }
    }

    double cost(
      List<Landmark3D> h,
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
      // Only let history pull a lone hand if it is genuinely near the prior track.
      final history = predicted == null
          ? 0.25
          : math.min(0.25, distance(h.first, predicted));
      return d + 0.85 * history;
    }

    final same = cost(l, poseL, elbowL, pastL) + cost(r, poseR, elbowR, pastR);
    final swap = cost(r, poseL, elbowL, pastL) + cost(l, poseR, elbowR, pastR);
    final poseBackedSwap = (poseL != null || poseR != null) &&
        (cost(r, poseL, elbowL, null) + cost(l, poseR, elbowR, null) + 0.04 <
            cost(l, poseL, elbowL, null) + cost(r, poseR, elbowR, null));

    bool didSwap = false;
    if (swap + 0.055 < same) {
      // If overriding the detector purely from track history (no pose wrists),
      // rescue 1..3-frame blips but self-correct after 4 consistent frames so a
      // noisy entry frame can NEVER lock the wrong hand forever!
      if (!poseBackedSwap && l.isEmpty != r.isEmpty) {
        final lone = l.isNotEmpty ? l.first : r.first;
        final otherPast = l.isNotEmpty ? pastR : pastL;
        final nearOtherTrack =
            otherPast != null && distance(lone, otherPast) < 0.14;
        if (nearOtherTrack && _historyOverrideStreak < 3) {
          (l, r) = (r, l);
          didSwap = true;
          _historyOverrideStreak++;
        } else {
          // Detector consistently says opposite hand -> self-correct & drop stale track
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
