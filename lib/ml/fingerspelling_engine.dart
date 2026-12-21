import 'dart:math' as math;

import '../camera/holistic_frame.dart';
import 'avatar_pose_3d.dart';

/// Colombian Sign Language (LSC) Fingerspelling (Dactilología A–Z) engine:
/// 1. Generates articulated 21-point 3D handshape clips for every letter A–Z
///    so [HumanoidAvatar3D] can automatically spell names, cities, or any
///    out-of-vocabulary word smoothly.
/// 2. Classifies clear static handshapes (A, B, C, D, I, L, O, U, V, W, Y)
///    from live 21-point MediaPipe hands using geometric finger-extension ratios.
class FingerspellingEngine {
  FingerspellingEngine._();

  /// Finger extension specs `[thumb, index, middle, ring, pinky]` where
  /// `0.0` = fully extended and `1.0` = fully curled, plus spread factor.
  static const Map<String, ({List<double> curls, double spread, double tiltZ})>
      _letterSpecs = {
    'A': (curls: [0.15, 0.95, 0.95, 0.95, 0.95], spread: 0.15, tiltZ: 0.0),
    'B': (curls: [0.85, 0.05, 0.05, 0.05, 0.05], spread: 0.10, tiltZ: 0.0),
    'C': (curls: [0.45, 0.50, 0.50, 0.50, 0.50], spread: 0.25, tiltZ: 0.15),
    'D': (curls: [0.65, 0.05, 0.85, 0.85, 0.85], spread: 0.20, tiltZ: 0.0),
    'E': (curls: [0.85, 0.78, 0.78, 0.78, 0.78], spread: 0.12, tiltZ: 0.0),
    'F': (curls: [0.60, 0.65, 0.05, 0.05, 0.05], spread: 0.45, tiltZ: 0.0),
    'G': (curls: [0.20, 0.05, 0.95, 0.95, 0.95], spread: 0.25, tiltZ: 0.45),
    'H': (curls: [0.75, 0.05, 0.05, 0.95, 0.95], spread: 0.12, tiltZ: 0.45),
    'I': (curls: [0.85, 0.95, 0.95, 0.95, 0.05], spread: 0.20, tiltZ: 0.0),
    'J': (curls: [0.85, 0.95, 0.95, 0.95, 0.05], spread: 0.20, tiltZ: -0.35),
    'K': (curls: [0.30, 0.05, 0.18, 0.95, 0.95], spread: 0.55, tiltZ: 0.0),
    'L': (curls: [0.05, 0.05, 0.95, 0.95, 0.95], spread: 0.75, tiltZ: 0.0),
    'M': (curls: [0.85, 0.72, 0.72, 0.72, 0.95], spread: 0.10, tiltZ: 0.10),
    'N': (curls: [0.85, 0.72, 0.72, 0.95, 0.95], spread: 0.10, tiltZ: 0.10),
    'O': (curls: [0.55, 0.62, 0.62, 0.62, 0.62], spread: 0.15, tiltZ: 0.10),
    'P': (curls: [0.30, 0.05, 0.25, 0.95, 0.95], spread: 0.50, tiltZ: -0.45),
    'Q': (curls: [0.15, 0.05, 0.95, 0.95, 0.95], spread: 0.30, tiltZ: -0.50),
    'R': (curls: [0.85, 0.08, 0.12, 0.95, 0.95], spread: 0.02, tiltZ: 0.0),
    'S': (curls: [0.90, 0.95, 0.95, 0.95, 0.95], spread: 0.08, tiltZ: 0.0),
    'T': (curls: [0.50, 0.85, 0.95, 0.95, 0.95], spread: 0.10, tiltZ: 0.0),
    'U': (curls: [0.85, 0.05, 0.05, 0.95, 0.95], spread: 0.05, tiltZ: 0.0),
    'V': (curls: [0.85, 0.05, 0.05, 0.95, 0.95], spread: 0.75, tiltZ: 0.0),
    'W': (curls: [0.85, 0.05, 0.05, 0.05, 0.95], spread: 0.65, tiltZ: 0.0),
    'X': (curls: [0.85, 0.45, 0.95, 0.95, 0.95], spread: 0.15, tiltZ: 0.0),
    'Y': (curls: [0.05, 0.95, 0.95, 0.95, 0.05], spread: 0.85, tiltZ: 0.0),
    'Z': (curls: [0.85, 0.05, 0.95, 0.95, 0.95], spread: 0.20, tiltZ: 0.25),
  };

  /// Builds a 21-point 3D hand matching a specific letter A–Z around [wrist].
  static List<Landmark3D> buildLetterHand(
    String letter,
    Landmark3D wrist, {
    bool isLeft = false,
  }) {
    final upper = letter.toUpperCase();
    final spec = _letterSpecs[upper] ??
        (curls: [0.25, 0.25, 0.25, 0.25, 0.25], spread: 0.35, tiltZ: 0.0);

    final pts = List<Landmark3D>.filled(21, wrist);
    final signX = isLeft ? 1.0 : -1.0;
    const offsets = [-0.45, -0.22, 0.0, 0.22, 0.40];
    const lengths = [0.25, 0.36, 0.39, 0.35, 0.28];

    for (int f = 0; f < 5; f++) {
      final fCurl = spec.curls[f];
      final baseX = signX * offsets[f] * 0.25 * (0.7 + 0.65 * spec.spread);
      final fLen = lengths[f];
      for (int j = 0; j < 4; j++) {
        final idx = 1 + f * 4 + j;
        final frac = (j + 1) / 4.0;
        // Real anatomical finger flexion: MCP rises first, then PIP/DIP curl back toward palm
        final extension = (1.0 - fCurl);
        final reachY = j == 0
            ? fLen * 0.34
            : fLen * (0.34 + 0.66 * ((j) / 3.0) * (extension - 0.55 * fCurl));
        final curlZ = j == 0 ? 0.0 : -fLen * 0.32 * fCurl * math.sin(frac * math.pi);
        // When thumb curls (f == 0), tuck it inward across the palm
        final thumbTuckX = (f == 0 && j > 0) ? -baseX * 0.85 * fCurl : 0.0;
        pts[idx] = Landmark3D(
          wrist.x +
              baseX * (1.0 + 0.3 * spec.spread * frac) +
              thumbTuckX +
              spec.tiltZ * 0.18 * frac,
          wrist.y - math.max(0.04, reachY),
          wrist.z + curlZ,
        );
      }
    }
    return pts;
  }

  /// Generates a smooth multi-letter 3D Avatar clip spelling out [word]
  /// (e.g. "Samuel" -> S → A → M → U → E → L) with per-letter segment markers.
  static AvatarClip3D buildWordClip(
    String word, {
    int msPerLetter = 540,
  }) {
    final cleaned = word
        .toUpperCase()
        .replaceAll('Á', 'A')
        .replaceAll('É', 'E')
        .replaceAll('Í', 'I')
        .replaceAll('Ó', 'O')
        .replaceAll('Ú', 'U')
        .replaceAll('Ñ', 'N')
        .replaceAll(RegExp(r'[^A-Z]'), '');

    if (cleaned.isEmpty) {
      return AvatarClip3D.proceduralForSign(word);
    }

    final frames = <AvatarPose3D>[];
    final segments = <AvatarSegmentMarker>[];
    int cursorMs = 0;

    for (int i = 0; i < cleaned.length; i++) {
      final ch = cleaned[i];
      // Slight horizontal shift per letter for natural fingerspelling rhythm
      final shiftX = -0.34 + (i % 3) * 0.03;
      final rWrist = Landmark3D(shiftX, 0.08, -0.44);
      final lWrist = const Landmark3D(0.50, 0.96, -0.18);
      final rElbow = Landmark3D(-0.56, 0.56, -0.12);
      final lElbow = const Landmark3D(0.66, 0.62, -0.05);

      final hand = buildLetterHand(ch, rWrist, isLeft: false);
      final restHand = AvatarPose3D.buildProceduralHand(
        lWrist,
        isLeft: true,
        curl: 0.30,
      );

      final startMs = cursorMs;
      final holdMs = cursorMs + (msPerLetter * 0.72).round();
      final endMs = cursorMs + msPerLetter;

      frames.add(
        AvatarPose3D(
          timestampMs: startMs,
          nose: const Landmark3D(0.0, -0.58, -0.10),
          leftShoulder: const Landmark3D(0.50, 0.0, 0.0),
          rightShoulder: const Landmark3D(-0.50, 0.0, 0.0),
          leftElbow: lElbow,
          rightElbow: rElbow,
          leftWrist: lWrist,
          rightWrist: rWrist,
          leftHip: const Landmark3D(0.34, 1.32, 0.0),
          rightHip: const Landmark3D(-0.34, 1.32, 0.0),
          leftHand: restHand,
          rightHand: hand,
          smile: 0.25,
        ),
      );
      frames.add(
        AvatarPose3D(
          timestampMs: holdMs,
          nose: const Landmark3D(0.0, -0.58, -0.10),
          leftShoulder: const Landmark3D(0.50, 0.0, 0.0),
          rightShoulder: const Landmark3D(-0.50, 0.0, 0.0),
          leftElbow: lElbow,
          rightElbow: rElbow,
          leftWrist: lWrist,
          rightWrist: Landmark3D(rWrist.x, rWrist.y - 0.015, rWrist.z),
          leftHip: const Landmark3D(0.34, 1.32, 0.0),
          rightHip: const Landmark3D(-0.34, 1.32, 0.0),
          leftHand: restHand,
          rightHand: hand,
          smile: 0.25,
        ),
      );

      segments.add(
        AvatarSegmentMarker(
          label: '${word.trim()} ($ch)',
          startMs: startMs,
          endMs: endMs,
        ),
      );
      cursorMs = endMs;
    }

    return AvatarClip3D(
      label: 'Deletreo: ${word.trim()}',
      sourceTag: 'Dactilología 3D',
      frames: frames,
      segments: segments,
    );
  }

  /// Classifies clear static fingerspelling letters from a live 21-point hand.
  /// Returns null when the handshape is transitional or ambiguous.
  static String? classifyStaticHand(List<Landmark3D> hand) {
    if (hand.length < 21) return null;

    double dist(int a, int b) {
      final dx = hand[a].x - hand[b].x;
      final dy = hand[a].y - hand[b].y;
      final dz = hand[a].z - hand[b].z;
      return math.sqrt(dx * dx + dy * dy + dz * dz);
    }

    final palm = math.max(dist(0, 9), 1e-4);

    bool isExtended(int tip, int pip) => dist(0, tip) > dist(0, pip) * 1.15;

    final thumbOut = isExtended(4, 2) && dist(4, 5) / palm > 0.72;
    final indexUp = isExtended(8, 6);
    final middleUp = isExtended(12, 10);
    final ringUp = isExtended(16, 14);
    final pinkyUp = isExtended(20, 18);

    final indexMiddleGap = dist(8, 12) / palm;
    final thumbIndexGap = dist(4, 8) / palm;
    final indexReach = dist(0, 8) / palm;
    final middleReach = dist(0, 12) / palm;

    // Distinct, low-ambiguity geometric letter signatures.
    // Check rounded 'O' (curved fingers pinched against thumb away from palm base)
    // BEFORE closed-fist 'A'/'S' (where fingertips fold tightly near the wrist).
    if (!indexUp &&
        !middleUp &&
        !ringUp &&
        !pinkyUp &&
        !thumbOut &&
        thumbIndexGap < 0.35 &&
        indexReach > 0.82 &&
        middleReach > 0.82) {
      return 'O';
    }
    if (!indexUp && !middleUp && !ringUp && !pinkyUp) {
      return thumbOut ? 'A' : 'S';
    }
    if (indexUp && middleUp && ringUp && pinkyUp) {
      return thumbOut ? '5' : 'B';
    }
    if (indexUp && !middleUp && !ringUp && !pinkyUp) {
      return thumbOut ? 'L' : 'D';
    }
    if (!indexUp && !middleUp && !ringUp && pinkyUp) {
      return thumbOut ? 'Y' : 'I';
    }
    if (indexUp && middleUp && !ringUp && !pinkyUp) {
      // U = index+middle together (gap ~0.2–0.4 palm), V = clearly spread (>0.5)
      return indexMiddleGap > 0.48 ? 'V' : 'U';
    }
    if (indexUp && middleUp && ringUp && !pinkyUp) {
      return 'W';
    }
    if (!indexUp && middleUp && ringUp && pinkyUp && thumbIndexGap < 0.35) {
      return 'F';
    }
    return null;
  }
}
