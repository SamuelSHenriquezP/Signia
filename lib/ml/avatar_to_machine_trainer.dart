import 'dart:math' as math;
import 'dart:typed_data';

import '../features/holistic_constants.dart';
import '../features/holistic_feature_extractor.dart';
import 'avatar_pose_3d.dart';
import 'prototype_store.dart';

class AvatarTrainingReport {
  final String label;
  final int generatedVariants;
  final int totalActiveExemplars;
  final int clipDurationMs;
  final int computeMs;

  const AvatarTrainingReport({
    required this.label,
    required this.generatedVariants,
    required this.totalActiveExemplars,
    required this.clipDurationMs,
    required this.computeMs,
  });
}

class _SyntheticViewSpec {
  final double speedScale;
  final double yawDeg;
  final double pitchDeg;
  final double bodyScale;
  final bool mirror;

  const _SyntheticViewSpec({
    this.speedScale = 1.0,
    this.yawDeg = 0.0,
    this.pitchDeg = 0.0,
    this.bodyScale = 1.0,
    this.mirror = false,
  });
}

/// Bidirectional Avatar-to-Machine Trainer (100% offline, < 50 ms on phone).
///
/// Allows the 3D Humanoid Avatar to teach the on-device ML engine directly:
/// given any millisecond-accurate [AvatarClip3D] (either taught by the user to
/// the avatar or a 3D LSC reference), synthesizes realistic multi-angle,
/// multi-speed, and optional mirrored-hand trajectories through the exact
/// 509-dim [HolisticFeatureExtractor] and registers them in [PrototypeStore].
class AvatarToMachineTrainer {
  AvatarToMachineTrainer._();

  static const List<_SyntheticViewSpec> _baseSpecs = [
    _SyntheticViewSpec(speedScale: 1.00, yawDeg: 0.0, pitchDeg: 0.0, bodyScale: 1.00),
    _SyntheticViewSpec(speedScale: 0.85, yawDeg: 5.0, pitchDeg: 0.0, bodyScale: 0.96),
    _SyntheticViewSpec(speedScale: 1.18, yawDeg: -5.0, pitchDeg: 0.0, bodyScale: 1.04),
    _SyntheticViewSpec(speedScale: 1.00, yawDeg: 11.0, pitchDeg: 4.0, bodyScale: 0.93),
    _SyntheticViewSpec(speedScale: 1.00, yawDeg: -11.0, pitchDeg: -4.0, bodyScale: 1.07),
    _SyntheticViewSpec(speedScale: 0.95, yawDeg: 0.0, pitchDeg: 8.0, bodyScale: 1.00),
  ];

  static const List<_SyntheticViewSpec> _mirroredSpecs = [
    _SyntheticViewSpec(speedScale: 1.00, yawDeg: 0.0, pitchDeg: 0.0, bodyScale: 1.00, mirror: true),
    _SyntheticViewSpec(speedScale: 0.92, yawDeg: 8.0, pitchDeg: 0.0, bodyScale: 0.98, mirror: true),
  ];

  /// Trains [prototypeStore] directly from the 3D Avatar's [clip].
  static Future<AvatarTrainingReport> trainFromAvatarClip({
    required AvatarClip3D clip,
    required PrototypeStore prototypeStore,
    bool useFaceFeatures = false,
    bool includeMirroredHand = true,
    int targetLength = HolisticConstants.sequenceLength,
  }) async {
    final sw = Stopwatch()..start();
    final specs = <_SyntheticViewSpec>[
      ..._baseSpecs,
      if (includeMirroredHand) ..._mirroredSpecs,
    ];

    final extractor = HolisticFeatureExtractor(useFaceFeatures: useFaceFeatures);
    int generated = 0;

    if (clip.frames.isNotEmpty) {
      for (final spec in specs) {
        extractor.reset();
        final yawRad = spec.yawDeg * math.pi / 180.0;
        final pitchRad = spec.pitchDeg * math.pi / 180.0;

        // Sample the 3D clip at exact millisecond intervals (every ~33 ms)
        final totalMs = clip.durationMs.toDouble();
        final nSteps = math.max(12, math.min(64, (totalMs / 33.0).round()));
        final feats = <Float32List>[];
        for (int i = 0; i < nSteps; i++) {
          final frac = nSteps == 1 ? 0.0 : i / (nSteps - 1);
          final elapsedMs = frac * totalMs;
          final pose3d = clip.sampleAtTimeMs(elapsedMs);
          final syntheticTs = (elapsedMs * spec.speedScale).round();
          final frame = pose3d.toHolisticFrame(
            overrideTimestampMs: syntheticTs,
            yawRad: yawRad,
            pitchRad: pitchRad,
            scale: spec.bodyScale,
            mirrorLeftRight: spec.mirror,
          );
          feats.add(extractor.extract(frame));
        }

        final resampled = HolisticFeatureExtractor.resampleSequence(
          feats,
          targetLength: targetLength,
        );
        final emb = PrototypeStore.computeEmbedding(resampled);
        prototypeStore.addExample(clip.label, emb);
        generated++;
      }
      await prototypeStore.saveToDisk();
    }

    sw.stop();
    final totalExemplars =
        prototypeStore.getByLabel(clip.label)?.samples.length ?? 0;

    return AvatarTrainingReport(
      label: clip.label,
      generatedVariants: generated,
      totalActiveExemplars: totalExemplars,
      clipDurationMs: clip.durationMs,
      computeMs: sw.elapsedMilliseconds,
    );
  }
}
