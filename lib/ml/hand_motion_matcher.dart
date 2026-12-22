import 'dart:math' as math;
import 'dart:typed_data';

import '../camera/holistic_frame.dart';

/// A second source of evidence for partial framing. No shoulder or pose
/// landmarks enter this descriptor. Training and live capture share this code.
class HandMotion {
  static const steps = 6;
  static const width = 38;
  static const length = steps * width;
  final Float32List values;
  final int count;
  final double motion;
  final int durationMs;
  final int endMs;

  HandMotion._(
    this.values,
    this.count,
    this.motion,
    this.durationMs,
    this.endMs,
  );

  static HandMotion? extract(List<HolisticFrame> frames) {
    final left = <_Palm>[], right = <_Palm>[];
    for (final f in frames) {
      final l = _Palm.read(f, f.leftHand), r = _Palm.read(f, f.rightHand);
      if (l != null) left.add(l);
      if (r != null) right.add(r);
    }
    // Canonicalise the more active hand to a right hand, including its
    // horizontal path. Never concatenate two independent wrists.
    final aspect = frames.last.aspectRatio;
    final useLeft =
        left.length > right.length ||
        (left.length == right.length &&
            _activity(left, aspect) > _activity(right, aspect));
    final active = useLeft ? left : right, other = useLeft ? right : left;
    if (active.length < 4) return null;
    final highest = active.reduce((a, b) => a.h[9].y < b.h[9].y ? a : b);
    final cutoff = highest.h[9].y + highest.scale * 1.65;
    final start = active.indexWhere((p) => p.h[9].y <= cutoff);
    final end = active.lastIndexWhere((p) => p.h[9].y <= cutoff);
    final main = active.sublist(start, end + 1);
    if (main.length < 4) return null;
    final sign = useLeft ? -1.0 : 1.0;
    final center =
        main.fold(Landmark3D.zero, (sum, p) => sum + p.h[0]) /
        main.length.toDouble();
    final scale = main.fold(0.0, (sum, p) => sum + p.scale) / main.length;
    final values = Float32List(length);
    double movement = 0;
    for (int t = 0; t < steps; t++) {
      final i = (t * (main.length - 1) / (steps - 1)).round();
      final p = main[i];
      int j = t * width;
      final delta = (p.h[0] - center) / scale;
      values[j++] = (delta.x * aspect * sign * 0.7).clamp(-2.5, 2.5);
      values[j++] = delta.y.clamp(-2.5, 2.5) * 0.7;
      values[j++] = math.log(p.scale / scale).clamp(-0.6, 0.6) * 1.5;
      for (final k in const [4, 5, 8, 9, 12, 16, 17, 20]) {
        final d = (p.h[k] - p.h[0]) / p.scale;
        values[j++] = d.x * aspect * sign;
        values[j++] = d.y;
        values[j++] = d.z * aspect * 0.55;
      }
      for (final k in const [8, 12, 16, 20]) {
        final d = p.h[k] - p.h[k - 3];
        values[j++] = _norm(d, aspect) / p.scale;
      }
      for (final tip in const [8, 12, 16, 20]) {
        values[j++] = _norm(p.h[tip] - p.h[4], aspect) / p.scale;
      }
      values[j++] = _norm(p.h[8] - p.h[12], aspect) / p.scale;
      values[j++] = _norm(p.h[8] - p.h[20], aspect) / p.scale;
      values[j] = other.length >= active.length * 0.55 ? 2 : 0;
      for (int a = 0; a < t; a++) {
        double distance = 0;
        for (int k = 0; k < width - 1; k++) {
          final diff = values[t * width + k] - values[a * width + k];
          distance += diff * diff;
        }
        movement = math.max(movement, distance);
      }
    }
    return HandMotion._(
      values,
      main.length,
      movement,
      main.last.ms - main.first.ms,
      main.last.ms,
    );
  }

  static double _activity(List<_Palm> hand, double aspect) {
    double sum = 0;
    for (int i = 1; i < hand.length; i++) {
      sum += _norm(hand[i].h[9] - hand[i - 1].h[9], aspect) / hand[i].scale;
    }
    return sum;
  }
}

double _norm(Landmark3D d, double aspect) =>
    math.sqrt((d.x * d.x + d.z * d.z) * aspect * aspect + d.y * d.y);

class _Palm {
  final List<Landmark3D> h;
  final double scale;
  final int ms;
  _Palm(this.h, this.scale, this.ms);

  static _Palm? read(HolisticFrame f, List<Landmark3D> hand) {
    if (hand.length < 21) return null;
    final a = f.aspectRatio;
    final size =
        (_norm(hand[9] - hand[0], a) +
            _norm(hand[5] - hand[0], a) +
            _norm(hand[17] - hand[0], a)) /
        3;
    // Exclude the lowered hand and the approach from the resting position.
    if (!size.isFinite ||
        size < 0.009 ||
        hand[9].y - hand[0].y > 0.68 * size ||
        hand[9].y > 0.97) {
      return null;
    }
    return _Palm(hand, size, f.timestampMs);
  }
}

class HandMotionMatcher {
  final Float32List _rows;
  static const stride = HandMotion.length + 1;

  HandMotionMatcher(this._rows) {
    if (_rows.isEmpty || _rows.length % stride != 0) {
      throw const FormatException('Invalid hand motion template length');
    }
  }

  /// Only attempt a sign with actual hand travel or a change of hand shape.
  /// A loose match can surface as a suggestion, but cannot trigger speech.
  ({int index, double weight})? match(
    List<HolisticFrame> frames, {
    Set<int>? allowedIndices,
  }) {
    if (frames.isEmpty) return null;
    final now = frames.last.timestampMs;
    final motion = HandMotion.extract(
      frames.where((f) => now - f.timestampMs <= 2300).toList(),
    );
    if (motion == null ||
        motion.durationMs < 180 ||
        now - motion.endMs > 340 ||
        motion.motion < 0.8) {
      return null;
    }
    final best = nearest(motion, allowedIndices: allowedIndices);
    if (best.index < 0 || best.error > 4 || best.ratio > 0.78) return null;
    final strong = best.ratio <= 0.58 && best.error <= 3.5;
    return (index: best.index, weight: strong ? 0.86 : 0.38);
  }

  ({int index, double error, double ratio}) nearest(
    HandMotion motion, {
    Set<int>? allowedIndices,
  }) {
    double best = double.infinity, runner = double.infinity;
    int index = -1;
    final x = motion.values;
    final filter = allowedIndices != null && allowedIndices.isNotEmpty;
    for (int i = 0; i < _rows.length; i += stride) {
      final label = _rows[i].toInt();
      if (filter && !allowedIndices.contains(label)) continue;
      double sum = 0;
      final bound = label == index ? best : runner;
      for (int k = 0; k < x.length; k++) {
        final d = x[k] - _rows[i + 1 + k];
        sum += d * d;
        if (sum >= bound) break;
      }
      if (sum < best) {
        if (index != label) runner = best;
        best = sum;
        index = label;
      } else if (label != index && sum < runner) {
        runner = sum;
      }
    }
    return (
      index: index,
      error: best / HandMotion.steps,
      ratio: runner.isInfinite ? 0.5 : (runner > 0 ? best / runner : 1.0),
    );
  }
}
