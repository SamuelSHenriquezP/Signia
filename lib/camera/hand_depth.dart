import 'dart:math' as math;

import 'holistic_frame.dart';

/// Relative depth in the camera frame. Negative Z points towards the lens,
/// including in selfie mode, where only X is mirrored for display.
class HandDepth {
  final double scale;
  final double? wristZ;
  final int reference;

  const HandDepth._(this.scale, this.wristZ, this.reference);

  static HandDepth? measure(HolisticFrame frame, {required bool left}) {
    final h = left ? frame.leftHand : frame.rightHand;
    if (h.length < 21) return null;
    final aspect = frame.aspectRatio;
    double distance(Landmark3D a, Landmark3D b) {
      final dx = (a.x - b.x) * aspect;
      final dy = a.y - b.y;
      final dz = (a.z - b.z) * aspect;
      return math.sqrt(dx * dx + dy * dy + dz * dz);
    }

    // Use rigid palm segments, independent of finger extension. Include
    // local Z so a palm turning edge-on doesn't look like a retreat.
    final palm =
        (distance(h[0], h[5]) +
            distance(h[0], h[9]) +
            distance(h[0], h[13]) +
            distance(h[0], h[17]) +
            distance(h[5], h[17])) /
        5;
    if (!palm.isFinite || palm < 0.009) return null;
    final pose = frame.pose;
    if (frame.hasPose) {
      final a = pose[11], b = pose[12];
      final width = distance(a, b);
      if (a.visibility > 0.45 &&
          b.visibility > 0.45 &&
          width > 0.09 &&
          width < 1.25) {
        final w = pose[left ? 15 : 16];
        final z = (w.z - (a.z + b.z) * 0.5) * aspect / width;
        final reliable =
            w.visibility > 0.5 &&
            w.presence > 0.5 &&
            z.isFinite &&
            (w.x - h[0].x).abs() * aspect < 0.12 &&
            (w.y - h[0].y).abs() < 0.12;
        return HandDepth._(
          palm / (width * 0.23),
          reliable ? z.clamp(-1.8, 0.35) : null,
          2,
        );
      }
    }
    final face = frame.outline;
    if (face != null) return HandDepth._(palm / (face.height * 0.45), null, 1);
    return HandDepth._(palm / (aspect * 0.14), null, 0);
  }

  /// Bounded reach for the rig. The hand-only fallback estimates relative
  /// distance from apparent size and never reports physical measurements.
  double get avatarZ {
    final ratio = scale * scale;
    final apparent = -0.14 - 1.25 * ratio / (ratio + 2.5);
    final pose = wristZ;
    if (pose == null) return apparent;
    return (0.65 * pose + 0.35 * apparent).clamp(-1.4, -0.14);
  }

  /// Compare only measurements with the same frame of reference. Camera
  /// zoom and leaning forward scale hands and shoulders/face together.
  double changeFrom(HandDepth? previous) {
    if (previous == null || reference != previous.reference) return 0;
    final bySize = -math.log(scale / previous.scale);
    final now = wristZ, before = previous.wristZ;
    final delta = now != null && before != null
        ? 0.55 * (now - before) + 0.45 * bySize
        : bySize;
    return delta.abs() < 0.015 ? 0 : delta.clamp(-0.35, 0.35);
  }
}
