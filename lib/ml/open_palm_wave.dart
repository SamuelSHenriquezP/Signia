import 'dart:math' as math;

import '../camera/holistic_frame.dart';

/// Detects the side-to-side greeting taught in the Hola guide when the
/// signer is too close for the full-body classifier. Uses live points only.
double openPalmWaveScore(List<HolisticFrame> frames) {
  if (frames.isEmpty) return 0;
  final end = frames.last.timestampMs;
  final anchored = frames.last.outline != null;
  for (final left in [false, true]) {
    int count = 0, last = end;
    double low = double.infinity, high = -double.infinity;
    double minY = double.infinity, maxY = -double.infinity;
    double? start;
    double rawLow = double.infinity, rawHigh = -double.infinity;
    double? rawStart;
    double? startGap;
    double palm = 0;
    int badFrames = 0;
    for (final f in frames.reversed) {
      if (end - f.timestampMs > 1500 || last - f.timestampMs > 280) break;
      final h = left ? f.leftHand : f.rightHand;
      if (h.length < 21) continue;
      final other = left ? f.rightHand : f.leftHand;
      final aspect = f.aspectRatio;
      final face = anchored ? f.outline : null;
      if (anchored && face == null) continue;
      final origin = face?.centerX ?? (f.hasPose ? f.pose[0].x : 0.5);
      final shouldersVisible = f.hasPose &&
          f.pose[11].visibility > 0.42 &&
          f.pose[12].visibility > 0.42 &&
          f.pose[11].y > 0.05 &&
          f.pose[11].y < 0.98 &&
          f.pose[12].y > 0.05 &&
          f.pose[12].y < 0.98;
      final shoulderY = shouldersVisible
          ? (f.pose[11].y + f.pose[12].y) / 2
          : (face != null
              ? (face.eyeY + face.height * 1.15).clamp(0.45, 0.92)
              : 0.70);
      final dx = (h[9].x - h[0].x) * aspect;
      final dy = h[0].y - h[9].y;
      final size = math.sqrt(dx * dx + dy * dy);
      // Upright, broad palm with four extended fingers above the knuckles.
      if (size < 0.025 ||
          dy < size * 0.55 ||
          (h[5].x - h[17].x).abs() * aspect < size * 0.42 ||
          h[9].y > shoulderY ||
          (other.length >= 21 && other[9].y < shoulderY) ||
          const [
                8,
                12,
                16,
                20,
              ].where((i) => h[i - 2].y - h[i].y > size * 0.12).length <
              (anchored ? 3 : 4)) {
        if (++badFrames > 1) break;
        continue;
      }
      final gap = face?.gap(h[9]);
      if (face != null &&
          (gap! < -0.16 ||
              gap > 1.65 ||
              (h[9].y - face.eyeY).abs() > 0.63 * face.height)) {
        if (++badFrames > 1) break;
        continue;
      }
      badFrames = 0;
      // Track the middle finger as well as the palm so a wrist rotation
      // counts even when the base of the hand barely translates.
      final unit = face == null ? 1.0 : face.width * aspect;
      final rawX = (h[9].x + h[12].x) / 2 * aspect;
      final x = (rawX - origin * aspect) / unit;
      final y = (h[9].y - (face?.eyeY ?? shoulderY)) / unit;
      rawStart ??= rawX;
      startGap ??= gap;
      start ??= x;
      last = f.timestampMs;
      count++;
      palm += size / unit;
      minY = math.min(minY, y);
      maxY = math.max(maxY, y);
      final scale = palm / count;
      // A real turn needs a stroke on each side of the same extremum.
      final excursion = math.max(
        math.min(start, x) - low,
        high - math.max(start, x),
      );
      // Require both a face-relative and a camera-space stroke so moving
      // only the head or moving the whole body does not become a greeting.
      final rawTurn = math.max(
        math.min(rawStart, rawX) - rawLow,
        rawHigh - math.max(rawStart, rawX),
      );
      final turn = math.min(excursion, rawTurn / unit);
      if (count >= (anchored ? 4 : 5) &&
          end - last >= (anchored ? 175 : 260) &&
          turn >= scale * (anchored ? 0.48 : 0.75) &&
          maxY - minY < turn &&
          (high + low).abs() > scale * 1.25) {
        return (turn / (scale * (anchored ? 0.70 : 1))).clamp(0.0, 1.0);
      }
      // A short outward salute can start at the temple without a return.
      if (gap != null &&
          gap.abs() < 0.18 &&
          startGap! > 0.48 &&
          count >= 4 &&
          end - last >= 180 &&
          end - last <= 900 &&
          (rawStart - rawX).abs() > 0.36 * unit &&
          start * x > 0 &&
          start.abs() - x.abs() > 0.44 &&
          maxY - minY < 0.32) {
        return (startGap - gap + 0.3).clamp(0.0, 0.92);
      }
      rawLow = math.min(rawLow, rawX);
      rawHigh = math.max(rawHigh, rawX);
      low = math.min(low, x);
      high = math.max(high, x);
    }
  }
  return 0;
}
