import 'dart:math' as math;

import 'package:flutter_test/flutter_test.dart';
import 'package:signia/camera/holistic_frame.dart';
import 'package:signia/features/holistic_constants.dart';
import 'package:signia/features/holistic_feature_extractor.dart';

HolisticFrame buildSyntheticFrame({
  int timestampMs = 0,
  double scale = 1.0,
  double tx = 0.0,
  double ty = 0.0,
  double tz = 0.0,
  double rightWristOffsetX = 0.0,
  bool includeLeftHand = true,
  bool includeRightHand = true,
  bool includeFace = true,
  int width = 480,
  int height = 640,
}) {
  Landmark3D tr(double x, double y, double z) =>
      Landmark3D(0.5 + x * scale + tx, 0.5 + y * scale + ty, z * scale + tz);

  final pose = List<PoseLandmark>.generate(33, (i) {
    final p = tr(0.0, 0.0, 0.0);
    return PoseLandmark(p.x, p.y, p.z, visibility: 0.95, presence: 0.95);
  });

  void setPose(int idx, double x, double y, double z) {
    final p = tr(x, y, z);
    pose[idx] = PoseLandmark(p.x, p.y, p.z, visibility: 0.95, presence: 0.95);
  }

  setPose(0, 0.0, -0.18, -0.02); // nose
  setPose(2, -0.03, -0.20, -0.02); // left eye
  setPose(5, 0.03, -0.20, -0.02); // right eye
  setPose(7, -0.06, -0.19, 0.01); // left ear
  setPose(8, 0.06, -0.19, 0.01); // right ear
  setPose(11, -0.14, 0.0, 0.0); // left shoulder
  setPose(12, 0.14, 0.0, 0.0); // right shoulder
  setPose(13, -0.20, 0.18, 0.0); // left elbow
  setPose(14, 0.20, 0.18, 0.0); // right elbow
  setPose(15, -0.16, 0.28, -0.04); // left wrist
  setPose(16, 0.16 + rightWristOffsetX, 0.28, -0.04); // right wrist
  setPose(23, -0.10, 0.36, 0.0); // left hip
  setPose(24, 0.10, 0.36, 0.0); // right hip

  List<Landmark3D> makeHand(double wx, double wy, double wz, double signX) {
    return List<Landmark3D>.generate(21, (i) {
      if (i == 0) return tr(wx, wy, wz);
      final finger = (i - 1) ~/ 4;
      final joint = ((i - 1) % 4) + 1;
      final fx = signX * (finger - 2) * 0.018;
      final fy = -joint * 0.025;
      final fz = -joint * 0.004;
      return tr(wx + fx, wy + fy, wz + fz);
    });
  }

  final leftHand = includeLeftHand
      ? makeHand(-0.16, 0.28, -0.04, -1.0)
      : const <Landmark3D>[];
  final rightHand = includeRightHand
      ? makeHand(0.16 + rightWristOffsetX, 0.28, -0.04, 1.0)
      : const <Landmark3D>[];

  final face = includeFace
      ? List<Landmark3D>.generate(52, (i) {
          final ang = (i / 52.0) * 2.0 * math.pi;
          if (i == HolisticConstants.faceIdxNoseTip) return tr(0.0, -0.18, -0.02);
          if (i == HolisticConstants.faceIdxLeftEyeOuter) {
            return tr(-0.04, -0.20, -0.02);
          }
          if (i == HolisticConstants.faceIdxRightEyeOuter) {
            return tr(0.04, -0.20, -0.02);
          }
          if (i == HolisticConstants.faceIdxForehead) {
            return tr(0.0, -0.25, -0.01);
          }
          if (i == HolisticConstants.faceIdxChin) {
            return tr(0.0, -0.11, -0.01);
          }
          return tr(
            0.03 * math.cos(ang),
            -0.18 + 0.04 * math.sin(ang),
            -0.015,
          );
        })
      : const <Landmark3D>[];

  return HolisticFrame(
    timestampMs: timestampMs,
    frameWidth: width,
    frameHeight: height,
    isFrontCamera: true,
    pose: pose,
    face: face,
    leftHand: leftHand,
    rightHand: rightHand,
  );
}

void main() {
  group('HolisticFeatureExtractor', () {
    test('produces exact 509-dim vector with finite values', () {
      final extractor = HolisticFeatureExtractor();
      final feat = extractor.extract(buildSyntheticFrame(timestampMs: 0));
      expect(feat.length, HolisticConstants.featureDim);
      expect(feat.every((v) => v.isFinite), isTrue);

      // Explicit tracking masks should all be 1.0
      expect(feat[HolisticConstants.masksOffset], closeTo(1.0, 1e-5));
      expect(feat[HolisticConstants.masksOffset + 1], closeTo(1.0, 1e-5));
      expect(feat[HolisticConstants.masksOffset + 2], closeTo(1.0, 1e-5));
    });

    test('is invariant to uniform scale and 3D translation', () {
      final exA = HolisticFeatureExtractor();
      final exB = HolisticFeatureExtractor();

      final fA = exA.extract(
        buildSyntheticFrame(scale: 1.0, tx: 0.0, ty: 0.0, tz: 0.0),
      );
      final fB = exB.extract(
        buildSyntheticFrame(scale: 1.35, tx: 0.12, ty: -0.08, tz: 0.05),
      );

      // Compare spatial blocks (Pose + LeftHand + RightHand + Face + Relations)
      for (int i = 0; i < HolisticConstants.dynamicsOffset; i++) {
        expect(
          fB[i],
          closeTo(fA[i], 1e-3),
          reason: 'Feature dim $i differed under scale/translation',
        );
      }
    });

    test('computes velocity and acceleration across moving frames', () {
      final extractor = HolisticFeatureExtractor();
      // Right wrist accelerates along X: x = 0.0, 0.02, 0.07 at dt = 0.05s
      final f0 = extractor.extract(
        buildSyntheticFrame(timestampMs: 0, rightWristOffsetX: 0.00),
      );
      final f1 = extractor.extract(
        buildSyntheticFrame(timestampMs: 50, rightWristOffsetX: 0.02),
      );
      final f2 = extractor.extract(
        buildSyntheticFrame(timestampMs: 100, rightWristOffsetX: 0.07),
      );

      // Frame 0 has zero velocity/acceleration
      expect(f0[HolisticConstants.dynamicsOffset + 3], closeTo(0.0, 1e-6));

      // Frame 1 has positive right-wrist X velocity (index 3 in kinematic state)
      final v1x = f1[HolisticConstants.dynamicsOffset + 3];
      expect(v1x, greaterThan(0.5));

      // Frame 2 has higher velocity and positive acceleration
      final v2x = f2[HolisticConstants.dynamicsOffset + 3];
      final a2x = f2[HolisticConstants.dynamicsOffset + 48 + 3];
      expect(v2x, greaterThan(v1x));
      expect(a2x, greaterThan(1.0));
    });

    test('bridges 1-3 frame tracking losses and zeroes cleanly after gap > 3', () {
      final extractor = HolisticFeatureExtractor();
      // Frame 0: right hand present
      final f0 = extractor.extract(
        buildSyntheticFrame(timestampMs: 0, includeRightHand: true),
      );
      expect(f0[HolisticConstants.masksOffset + 1], closeTo(1.0, 1e-5));
      expect(f0[HolisticConstants.masksOffset + 11], closeTo(0.0, 1e-5));

      // Missing frames 1, 2, 3 -> bridged with isInterpolatedRight = 1.0
      for (int k = 1; k <= 3; k++) {
        final fk = extractor.extract(
          buildSyntheticFrame(timestampMs: k * 40, includeRightHand: false),
        );
        expect(fk[HolisticConstants.masksOffset + 1], greaterThan(0.0));
        expect(fk[HolisticConstants.masksOffset + 11], closeTo(1.0, 1e-5));
      }

      // Missing frame 4 (> maxInterpolationGap) -> mask drops to 0.0 and hand block is zeroed
      final f4 = extractor.extract(
        buildSyntheticFrame(timestampMs: 160, includeRightHand: false),
      );
      expect(f4[HolisticConstants.masksOffset + 1], closeTo(0.0, 1e-6));
      expect(f4[HolisticConstants.masksOffset + 11], closeTo(0.0, 1e-6));
      for (int i = HolisticConstants.rightHandOffset;
          i < HolisticConstants.rightHandOffset + HolisticConstants.handDim;
          i++) {
        expect(f4[i], closeTo(0.0, 1e-6));
      }
    });

    test('resamples variable-length sequences to exact [48 * 509] tensor', () {
      final extractor = HolisticFeatureExtractor();
      final frames = List.generate(
        20,
        (i) => extractor.extract(
          buildSyntheticFrame(timestampMs: i * 40, rightWristOffsetX: i * 0.005),
        ),
      );
      final flat = HolisticFeatureExtractor.resampleSequence(frames);
      expect(
        flat.length,
        HolisticConstants.sequenceLength * HolisticConstants.featureDim,
      );
    });
  });
}
