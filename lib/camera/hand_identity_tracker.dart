import 'dart:math' as math;

import 'holistic_frame.dart';

/// Resolve identity once, in unmirrored camera coordinates. The overlay,
/// recognizer and avatar must all use the same anatomical assignment.
class HandIdentityTracker {
  final _left = _WristTrack();
  final _right = _WristTrack();
  bool? _front;

  HolisticFrame update(HolisticFrame f) {
    final t = f.timestampMs;
    final aspect = f.aspectRatio;
    if (_front != f.isFrontCamera) {
      _left.clear();
      _right.clear();
      _front = f.isFrontCamera;
    }
    final pastL = _left.predict(t), pastR = _right.predict(t);
    if (!f.hasAnyHand) return f;

    double distance(Landmark3D a, Landmark3D b) {
      final dx = (a.x - b.x) * aspect, dy = a.y - b.y;
      return math.sqrt(dx * dx + dy * dy);
    }

    Landmark3D? wrist(int i) {
      if (!f.hasPose) return null;
      final p = f.pose[i];
      return p.visibility > 0.55 && p.presence > 0.5 ? p : null;
    }

    final poseL = wrist(15), poseR = wrist(16);
    var l = f.leftHand, r = f.rightHand;
    // A duplicate must agree across the palm, not just at the wrist.
    // Overlapping wrists with fingers pointing apart are two real hands.
    if (f.hasLeftHand && f.hasRightHand) {
      final size = (distance(l[0], l[9]) + distance(r[0], r[9])) / 2;
      final tolerance = (size * 0.34).clamp(0.012, 0.055);
      if (const [
        0,
        5,
        9,
        13,
        17,
      ].every((i) => distance(l[i], r[i]) < tolerance)) {
        final a = pastL ?? poseL, b = pastR ?? poseR;
        final keepLeft = a != null || b != null
            ? (a == null ? 0.18 : distance(l.first, a)) <=
                  (b == null ? 0.18 : distance(r.first, b))
            : l.first.x > 0.5;
        if (keepLeft) {
          r = const [];
        } else {
          l = const [];
        }
      }
    }

    double cost(List<Landmark3D> h, Landmark3D? body, Landmark3D? predicted) {
      if (h.isEmpty) return 0;
      final d = body == null ? 0.14 : math.min(0.22, distance(h.first, body));
      final history = predicted == null
          ? 0.25
          : math.min(0.25, distance(h.first, predicted));
      return d + 0.85 * history;
    }

    final same = cost(l, poseL, pastL) + cost(r, poseR, pastR);
    final swap = cost(r, poseL, pastL) + cost(l, poseR, pastR);
    // Prefer detector labels on ambiguous crossings. A lone detection
    // can also be rescued by its continuous track when pose is absent.
    if (swap + 0.055 < same) {
      (l, r) = (r, l);
    }
    if (l.isNotEmpty) _left.add(l.first, t);
    if (r.isNotEmpty) _right.add(r.first, t);
    if (identical(l, f.leftHand) && identical(r, f.rightHand)) return f;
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
