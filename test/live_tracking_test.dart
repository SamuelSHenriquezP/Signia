import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:signia/camera/hand_depth.dart';
import 'package:signia/camera/holistic_frame.dart';
import 'package:signia/features/holistic_constants.dart';
import 'package:signia/features/holistic_feature_extractor.dart';
import 'package:signia/ml/avatar_pose_3d.dart';
import 'package:signia/ml/open_palm_wave.dart';
import 'package:signia/ml/hand_motion_matcher.dart';
import 'package:signia/ml/prototype_store.dart';
import 'package:signia/ml/realtime_sign_recognizer.dart';
import 'package:signia/ml/sign_vocabulary.dart';
import 'package:signia/ml/tflite_backend.dart';

class _Background implements SignInferenceBackend {
  int calls = 0;
  @override
  bool get isLoaded => true;

  @override
  Future<void> load({String assetPath = ''}) async {}

  @override
  Future<void> close() async {}

  @override
  Future<InferenceResult> predict(
    Float32List flatInput, {
    required int seqLen,
    required int featDim,
  }) async {
    calls++;
    expect(flatInput.length, 48 * 509);
    expect(flatInput.every((v) => v.isFinite), isTrue);
    return const InferenceResult(probabilities: [0.99, 0.01], latencyMs: 2);
  }
}

HolisticFrame handFrame(
  int t,
  double x, {
  bool left = false,
  double y = 0.44,
  double curl = 0.05,
}) {
  final hand = AvatarPose3D.buildProceduralHand(
    Landmark3D(x, y, 0),
    isLeft: left,
    curl: curl,
  );
  return HolisticFrame(
    timestampMs: t,
    frameWidth: 480,
    frameHeight: 640,
    isFrontCamera: true,
    pose: const [],
    face: const [],
    leftHand: left ? hand : const [],
    rightHand: left ? const [] : hand,
  );
}

HolisticFrame nearFace(
  int t,
  double x, {
  double center = 0.5,
  double y = 0.44,
}) {
  final hand = handFrame(t, x, y: y);
  final points = List.generate(36, (i) {
    final a = i * math.pi / 18;
    return Landmark3D(
      center + 0.12 * math.sin(a),
      0.32 - 0.14 * math.cos(a),
      0,
    );
  });
  return HolisticFrame(
    timestampMs: t,
    frameWidth: 480,
    frameHeight: 640,
    isFrontCamera: true,
    pose: const [],
    face: List.filled(52, Landmark3D(center, 0.31, 0)),
    faceOval: points,
    leftHand: const [],
    rightHand: hand.rightHand,
  );
}

HolisticFrame depthFrame(
  int ms,
  double scale, {
  double zoom = 1,
  bool front = true,
  bool visible = true,
  bool withFace = true,
}) {
  final f = nearFace(ms, 0.33);
  final wrist = f.rightHand.first;
  const origin = Landmark3D(0.5, 0.32, 0);
  Landmark3D zoomPoint(Landmark3D p) => origin + (p - origin) * zoom;
  List<Landmark3D> hand(double size, bool left) => f.rightHand.map((p) {
    final q = zoomPoint(wrist + (p - wrist) * size);
    return left ? Landmark3D(1 - q.x, q.y, q.z) : q;
  }).toList();
  return HolisticFrame(
    timestampMs: ms,
    frameWidth: 480,
    frameHeight: 640,
    isFrontCamera: front,
    pose: const [],
    face: withFace ? f.face.map(zoomPoint).toList() : const [],
    faceOval: withFace ? f.faceOval.map(zoomPoint).toList() : const [],
    leftHand: visible ? hand(2 - scale, true) : const [],
    rightHand: visible ? hand(scale, false) : const [],
  );
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  const path = [0.3, 0.2, 0.1, 0.14, 0.23, 0.32, 0.24, 0.12];
  const vocab = SignVocabulary(
    version: 1,
    sequenceLength: 48,
    featureDim: 509,
    noneIndex: 0,
    defaultThreshold: 0.5,
    minMargin: 0.12,
    entries: [
      SignLabelEntry(index: 0, name: 'NINGUNA', threshold: 0.5),
      SignLabelEntry(index: 1, name: 'Hola', threshold: 0.52),
    ],
  );

  test(
    'native inference cannot silently return an empty or invalid result',
    () async {
      const channel = MethodChannel('com.signia/tflite');
      final messenger =
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
      final backend = AndroidTfliteBackend();
      var response = <double>[];
      messenger.setMockMethodCallHandler(channel, (call) async {
        if (call.method == 'loadModel') {
          return {'loaded': true, 'numClasses': 2};
        }
        return {'probabilities': response};
      });
      addTearDown(() => messenger.setMockMethodCallHandler(channel, null));
      await backend.load();
      Future<InferenceResult> predict() =>
          backend.predict(Float32List(48 * 509), seqLen: 48, featDim: 509);
      await expectLater(predict(), throwsStateError);
      response = [0.5, double.nan];
      await expectLater(predict(), throwsStateError);
      response = [0.1, 0.9];
      expect((await predict()).probabilities, response);
    },
  );

  test('short greeting next to the temple works in four frames', () async {
    for (final xs in [
      [0.34, 0.23, 0.25, 0.35],
      [0.38, 0.34, 0.28, 0.21],
    ]) {
      final rec = RealtimeSignRecognizer(
        backend: _Background(),
        vocabulary: vocab,
      );
      final words = <String?>[];
      for (final (i, x) in xs.indexed) {
        words.add(
          (await rec.processFrame(nearFace(i * 80, x))).newlyRecognizedSign,
        );
      }
      expect(words, [null, null, null, 'Hola']);
    }
  });

  test(
    'face contour distinguishes overlap, head motion and chest movement',
    () {
      final frame = nearFace(0, 0.34);
      expect(frame.outline!.gap(const Landmark3D(0.5, 0.32, 0)), lessThan(0));
      expect(
        frame.outline!.gap(const Landmark3D(0.32, 0.32, 0)),
        greaterThan(0),
      );
      for (final mode in ['head', 'body', 'chest', 'eyes']) {
        final frames = List.generate(path.length, (i) {
          final x = path[i];
          return nearFace(
            i * 80,
            switch (mode) {
              'head' => 0.26,
              'eyes' => 0.46 + x * 0.25,
              _ => x,
            },
            center: ['head', 'body'].contains(mode) ? x + 0.26 : 0.5,
            y: mode == 'chest' ? 0.7 : 0.44,
          );
        });
        expect(openPalmWaveScore(frames), 0, reason: mode);
      }
    },
  );

  test('avatar follows eye line when shoulders are missing', () {
    final a = AvatarPose3D.fromHolisticFrame(nearFace(0, 0.32));
    final b = AvatarPose3D.fromHolisticFrame(nearFace(60, 0.42, center: 0.6));
    expect(a.rightHand[9].y, closeTo(-0.78, 0.04));
    expect(a.rightHand[9].x, closeTo(b.rightHand[9].x, 0.001));
  });

  test('a long stream uses at most one model call per update', () async {
    final backend = _Background();
    final rec = RealtimeSignRecognizer(backend: backend, vocabulary: vocab);
    for (int i = 0; i < 48; i++) {
      await rec.processFrame(nearFace(i * 60, 0.32));
    }
    expect(backend.calls, 22);
  });

  test('a calibrated movement can overcome a background prediction', () async {
    final frames = List.generate(6, (i) => handFrame(i * 85, 0.2 + i * 0.02));
    final ex = HolisticFeatureExtractor(useFaceFeatures: false);
    final tensor = HolisticFeatureExtractor.resampleSequence(
      frames.map(ex.extract).toList(),
    );
    final store = PrototypeStore()
      ..addExample('Hola', PrototypeStore.computeEmbedding(tensor));
    final rec = RealtimeSignRecognizer(
      backend: _Background(),
      vocabulary: vocab,
      prototypeStore: store,
    );
    for (final f in frames.take(5)) {
      await rec.processFrame(f);
    }
    expect((await rec.processFrame(frames.last)).newlyRecognizedSign, 'Hola');
  });

  test(
    'front and rear cameras preserve the Z direction of both hands',
    () async {
      for (final front in [true, false]) {
        for (final withFace in [true, false]) {
          final rec = RealtimeSignRecognizer(
            backend: _Background(),
            vocabulary: vocab,
          );
          final ex = HolisticFeatureExtractor(useFaceFeatures: false);
          final a = depthFrame(0, 1, front: front, withFace: withFace);
          final b = depthFrame(100, 1.35, front: front, withFace: withFace);
          final c = depthFrame(200, 0.9, front: front, withFace: withFace);
          ex.extract(a);
          final approach = ex.extract(b);
          final retreat = ex.extract(c);
          const dyn = HolisticConstants.dynamicsOffset;
          expect(approach[dyn + 5], lessThan(0));
          expect(approach[dyn + 2], greaterThan(0));
          expect(retreat[dyn + 5], greaterThan(0));
          final poseA = AvatarPose3D.fromHolisticFrame(a);
          final poseB = AvatarPose3D.fromHolisticFrame(b);
          expect(poseB.rightWrist.z, lessThan(poseA.rightWrist.z));
          expect(poseB.leftWrist.z, greaterThan(poseA.leftWrist.z));
          await rec.processFrame(a);
          final snap = await rec.processFrame(b);
          expect(snap.rightReach, lessThan(-0.14));
          expect(snap.leftReach, greaterThan(0.14));
          expect((await rec.processFrame(c)).rightReach, greaterThan(0.14));
        }
      }
    },
  );

  test('zoom, lost tracking and a reference switch cause no Z impulse', () {
    final ex = HolisticFeatureExtractor(useFaceFeatures: false);
    for (final frame in [
      depthFrame(0, 1),
      depthFrame(70, 1, zoom: 1.3),
      depthFrame(140, 1, visible: false),
      depthFrame(210, 1.3),
      depthFrame(280, 1.1, withFace: false),
      depthFrame(350, 0.9, withFace: false, front: false),
    ]) {
      final f = ex.extract(frame);
      expect(f[HolisticConstants.dynamicsOffset + 5], 0);
      expect(f[HolisticConstants.dynamicsOffset + 2], 0);
    }
  });

  test('body wrist depth counts even with constant palm size', () {
    HandDepth sample(double z) {
      final f = depthFrame(0, 1);
      final pose = List.filled(33, const PoseLandmark(0.5, 0.5, 0));
      pose[11] = const PoseLandmark(0.75, 0.5, 0);
      pose[12] = const PoseLandmark(0.25, 0.5, 0);
      pose[16] = PoseLandmark(0.33, 0.44, z);
      return HandDepth.measure(
        HolisticFrame(
          timestampMs: 0,
          frameWidth: 480,
          frameHeight: 640,
          isFrontCamera: true,
          pose: pose,
          face: const [],
          leftHand: const [],
          rightHand: f.rightHand,
        ),
        left: false,
      )!;
    }

    expect(sample(-0.35).changeFrom(sample(-0.1)), lessThan(0));
    expect(sample(-0.1).changeFrom(sample(-0.35)), greaterThan(0));
  });

  test('hand-only tracking retains vertical motion in features and avatar', () {
    final ex = HolisticFeatureExtractor(useFaceFeatures: false);
    final a = handFrame(0, 0.2, y: 0.62);
    final b = handFrame(80, 0.2);
    ex.extract(a);
    expect(
      ex.extract(b)[HolisticConstants.dynamicsOffset + 97],
      greaterThan(0),
    );
    final first = AvatarPose3D.fromHolisticFrame(a);
    final next = AvatarPose3D.fromHolisticFrame(b);
    expect(next.rightWrist.y, lessThan(first.rightWrist.y));
    expect(next.rightHand.first, next.rightWrist);
    expect(next.leftHand, isEmpty);
  });

  test(
    'a single lateral wave works on either side and respects context',
    () async {
      for (final left in [true, false]) {
        for (final enabled in [true, false]) {
          final rec = RealtimeSignRecognizer(
            backend: _Background(),
            vocabulary: vocab,
          );
          rec.setActiveLabels(enabled ? null : {'Gracias'});
          final words = <String>[];
          for (int i = 0; i < path.length; i++) {
            final snap = await rec.processFrame(
              handFrame(i * 85, left ? 1 - path[i] : path[i], left: left),
            );
            if (snap.newlyRecognizedSign != null) {
              words.add(snap.newlyRecognizedSign!);
            }
          }
          expect(words, enabled ? ['Hola'] : isEmpty);
        }
      }
    },
  );

  test('hands alone recover a sign rejected by the body model', () async {
    final frames = List.generate(
      6,
      (i) => handFrame(i * 95, 0.2, y: 0.67 - i * 0.047, curl: 0.4),
    );
    final motion = HandMotion.extract(frames)!;
    final matcher = HandMotionMatcher(
      Float32List.fromList([
        1,
        ...motion.values,
        2,
        ...motion.values.map((v) => v + 1),
      ]),
    );
    final rec = RealtimeSignRecognizer(
      backend: _Background(),
      vocabulary: SignVocabulary(
        version: 1,
        sequenceLength: 48,
        featureDim: 509,
        noneIndex: 0,
        defaultThreshold: 0.5,
        minMargin: 0.12,
        handMotion: matcher,
        entries: const [
          SignLabelEntry(index: 0, name: 'NINGUNA', threshold: 0.5),
          SignLabelEntry(index: 1, name: 'Prueba', threshold: 0.5),
        ],
      ),
    );
    for (final f in frames.take(5)) {
      expect((await rec.processFrame(f)).newlyRecognizedSign, isNull);
    }
    expect((await rec.processFrame(frames.last)).newlyRecognizedSign, 'Prueba');
    expect(matcher.match(frames.take(3).toList()), isNull);
    final still = List.generate(8, (i) => handFrame(i * 95, 0.2, curl: 0.4));
    expect(matcher.match(still), isNull);
    final ambiguous = HandMotionMatcher(
      Float32List.fromList([1, ...motion.values, 2, ...motion.values]),
    );
    expect(ambiguous.match(frames), isNull);
  });

  test(
    'bundled hand references ignore idle hands, jitter and closed fists',
    () async {
      final matcher = (await SignVocabulary.loadFromAssets()).handMotion!;
      for (final mode in ['hold', 'jitter', 'fist', 'pass']) {
        final frames = <HolisticFrame>[];
        for (int i = 0; i < 14; i++) {
          frames.add(
            handFrame(
              85 * i,
              mode == 'hold'
                  ? 0.2
                  : mode == 'jitter'
                  ? 0.2 + (i % 2) * 0.01
                  : mode == 'pass'
                  ? 0.1 + i * 0.04
                  : 0.1 + (i % 5) * 0.05,
              curl: mode == 'fist' ? 0.9 : 0.05,
            ),
          );
          expect(
            matcher.match(frames)?.weight ?? 0,
            lessThan(0.5),
            reason: mode,
          );
        }
      }
    },
  );

  test('no wave for a hold, a single pass, a fist, or a discontinuity', () {
    for (final mode in ['hold', 'pass', 'fist', 'gap']) {
      final frames = List.generate(
        6,
        (i) => handFrame(
          85 * i + (mode == 'gap' && i > 2 ? 800 : 0),
          mode == 'hold'
              ? 0.2
              : mode == 'pass'
              ? 0.1 + 0.05 * i
              : path[i],
          curl: mode == 'fist' ? 0.9 : 0.05,
        ),
      );
      expect(openPalmWaveScore(frames), 0, reason: mode);
    }
  });

  test('FP16 softmax rounding slightly above 1.0 or below 0.0 is clamped cleanly', () async {
    const channel = MethodChannel('com.signia/tflite');
    final messenger =
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
    final backend = AndroidTfliteBackend();
    messenger.setMockMethodCallHandler(channel, (call) async {
      if (call.method == 'loadModel') {
        return {'loaded': true, 'numClasses': 2};
      }
      return {'probabilities': [-1e-6, 1.0000001], 'latencyMs': 3.5};
    });
    addTearDown(() => messenger.setMockMethodCallHandler(channel, null));
    await backend.load();
    final res = await backend.predict(
      Float32List(48 * 509),
      seqLen: 48,
      featDim: 509,
    );
    expect(res.probabilities, [0.0, 1.0]);
  });

  test('pose reappearance causes no artificial elbow/nose velocity spike and depth velocity stays clamped', () {
    final ex = HolisticFeatureExtractor(useFaceFeatures: false);
    // Frame 0: hand only (no pose)
    ex.extract(handFrame(0, 0.3));
    // Frame 1: pose suddenly appears + extreme scale jump
    final pose = List.filled(33, const PoseLandmark(0.5, 0.5, 0));
    pose[0] = const PoseLandmark(0.5, 0.2, 0);
    pose[11] = const PoseLandmark(0.7, 0.5, 0);
    pose[12] = const PoseLandmark(0.3, 0.5, 0);
    pose[13] = const PoseLandmark(0.8, 0.7, 0);
    pose[14] = const PoseLandmark(0.2, 0.7, 0);
    final withPose = HolisticFrame(
      timestampMs: 40,
      frameWidth: 480,
      frameHeight: 640,
      isFrontCamera: true,
      pose: pose,
      face: const [],
      leftHand: const [],
      rightHand: handFrame(40, 0.3).rightHand,
    );
    final feat = ex.extract(withPose);
    const dyn = HolisticConstants.dynamicsOffset;
    // Elbow & nose velocities (6..11, 42..44) must stay 0 on pose reappearance
    for (int i = 6; i < 12; i++) {
      expect(feat[dyn + i], 0.0);
    }
    for (int i = 42; i < 45; i++) {
      expect(feat[dyn + i], 0.0);
    }
    expect(feat[dyn + 2].abs(), lessThanOrEqualTo(15.0));
    expect(feat[dyn + 5].abs(), lessThanOrEqualTo(15.0));
  });

  test('hand motion matcher filters candidates by allowedIndices', () {
    final frames = List.generate(
      6,
      (i) => handFrame(i * 95, 0.2, y: 0.67 - i * 0.047, curl: 0.4),
    );
    final motion = HandMotion.extract(frames)!;
    // Class 1 is an exact match, Class 2 is slightly further, Class 3 is far.
    final matcher = HandMotionMatcher(
      Float32List.fromList([
        1,
        ...motion.values,
        2,
        ...motion.values.map((v) => v + 0.05),
        3,
        ...motion.values.map((v) => v + 1.0),
      ]),
    );
    // Restricting context to {2, 3} must return class 2 cleanly instead of letting
    // inactive class 1 win and get discarded!
    final filtered = matcher.match(frames, allowedIndices: const {2, 3});
    expect(filtered, isNotNull);
    expect(filtered!.index, 2);
  });
}
