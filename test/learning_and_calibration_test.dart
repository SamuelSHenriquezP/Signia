import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:signia/features/holistic_feature_extractor.dart';
import 'package:signia/learning/learning_progress_store.dart';
import 'package:signia/ml/prototype_store.dart';
import 'package:signia/ml/realtime_sign_recognizer.dart';
import 'package:signia/ml/sign_guides_catalog.dart';
import 'package:signia/ml/sign_vocabulary.dart';
import 'package:signia/ml/tflite_backend.dart';

import 'holistic_feature_extractor_test.dart';

class _StubBackend implements SignInferenceBackend {
  final List<double> probs;
  _StubBackend(this.probs);

  @override
  bool get isLoaded => true;

  @override
  Future<void> load({String assetPath = ''}) async {}

  @override
  Future<InferenceResult> predict(
    Float32List flatInput, {
    required int seqLen,
    required int featDim,
  }) async {
    return InferenceResult(probabilities: probs, latencyMs: 3.0);
  }

  @override
  Future<void> close() async {}
}

void main() {
  group('SignGuidesCatalog', () {
    test('provides real guides for every sign across all 6 learning modules', () {
      final moduleSigns = SignGuidesCatalog.modules
          .expand((m) => m.signs)
          .toList(growable: false);
      expect(moduleSigns.length, 53);

      for (final sign in moduleSigns) {
        expect(
          SignGuidesCatalog.guides.containsKey(sign),
          isTrue,
          reason: 'Missing dedicated guide for $sign',
        );
        final info = SignVocabulary.guideFor(sign);
        expect(info.description.length, greaterThan(20));
        expect(info.nonManualCue.isNotEmpty, isTrue);
        expect(info.tip.isNotEmpty, isTrue);
      }
    });
  });

  group('LearningProgressStore', () {
    test('tracks attempts, mastery after 2 successes, and daily streak', () {
      final store = LearningProgressStore();
      final day1 = DateTime(2026, 5, 10);
      final day2 = DateTime(2026, 5, 11);

      expect(store.isMastered('Hola'), isFalse);
      expect(store.streakDays, 0);

      store.recordAttempt('Hola', succeeded: true, confidence: 0.72, now: day1);
      expect(store.isMastered('Hola'), isFalse);
      expect(store.streakDays, 1);

      store.recordAttempt('Hola', succeeded: true, confidence: 0.88, now: day2);
      expect(store.isMastered('Hola'), isTrue);
      expect(store.streakDays, 2);
      expect(store.recordFor('Hola').bestConfidence, closeTo(0.88, 1e-6));

      final recs = store.recommendedSigns(['Hola', 'Gracias', 'Café'], count: 2);
      expect(recs, ['Gracias', 'Café']);
    });
  });

  group('PrototypeStore multi-exemplar k-NN', () {
    test('retains individual exemplars and computes per-label similarity', () {
      final ex = HolisticFeatureExtractor(useFaceFeatures: false);
      List<double> makeEmb(double offsetStep) {
        final frames = List.generate(
          16,
          (i) => ex.extract(
            buildSyntheticFrame(
              timestampMs: i * 40,
              rightWristOffsetX: i * offsetStep,
            ),
          ),
        );
        return PrototypeStore.computeEmbedding(
          HolisticFeatureExtractor.resampleSequence(frames),
        );
      }

      final e1 = makeEmb(0.010);
      final e2 = makeEmb(0.018);

      final store = PrototypeStore();
      store.addExample('Agua', e1);
      store.addExample('Agua', e2);

      final proto = store.getByLabel('Agua');
      expect(proto, isNotNull);
      expect(proto!.samples.length, 2);
      expect(store.similarityFor('Agua', e2), greaterThan(0.95));
    });
  });

  group('RealtimeSignRecognizer practice target', () {
    test('reports continuous targetConfidence for the active practice sign', () async {
      // Index 3 = Gracias in fallbackDefault
      final backend = _StubBackend(const [0.20, 0.05, 0.05, 0.62, 0.04, 0.04]);
      final recognizer = RealtimeSignRecognizer(
        backend: backend,
        vocabulary: SignVocabulary.fallbackDefault,
        minFramesToInfer: 8,
        inferStride: 2,
      );
      recognizer.setPracticeTarget('Gracias');

      double maxTargetConf = 0.0;
      for (int i = 0; i < 12; i++) {
        final snap = await recognizer.processFrame(
          buildSyntheticFrame(timestampMs: i * 40),
        );
        if (snap.targetConfidence > maxTargetConf) {
          maxTargetConf = snap.targetConfidence;
        }
      }
      expect(maxTargetConf, closeTo(0.62, 1e-3));
    });
  });
}
