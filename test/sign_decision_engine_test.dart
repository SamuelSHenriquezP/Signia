import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:signia/features/holistic_constants.dart';
import 'package:signia/features/holistic_feature_extractor.dart';
import 'package:signia/ml/prototype_store.dart';
import 'package:signia/ml/realtime_sign_recognizer.dart';
import 'package:signia/ml/sign_decision_engine.dart';
import 'package:signia/ml/sign_vocabulary.dart';
import 'package:signia/ml/tflite_backend.dart';
import 'package:signia/speech/lsc_spanish_normalizer.dart';

import 'holistic_feature_extractor_test.dart';

class _MockBackend implements SignInferenceBackend {
  final List<double> nextProbs;

  _MockBackend(this.nextProbs);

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
    return InferenceResult(probabilities: nextProbs, latencyMs: 4.2);
  }

  @override
  Future<void> close() async {}
}

void main() {
  group('SignDecisionEngine', () {
    test('rejects NINGUNA background class even at 99% probability', () {
      final engine = SignDecisionEngine(
        vocabulary: SignVocabulary.fallbackDefault,
      );

      for (int i = 0; i < 6; i++) {
        final out = engine.update(
          const [0.99, 0.002, 0.002, 0.002, 0.002, 0.002],
          timestampMs: i * 100,
          hasActiveHands: true,
        );
        expect(out.emittedLabel, isNull);
        expect(out.phase, RecognizerPhase.waiting);
      }
    });

    test('rejects ambiguous predictions with insufficient margin over 2nd class', () {
      final engine = SignDecisionEngine(
        vocabulary: SignVocabulary.fallbackDefault,
      );

      // Best is 0.55, second is 0.42 -> margin 0.13 < 0.18 and below threshold 0.68
      final out = engine.update(
        const [0.01, 0.55, 0.42, 0.01, 0.005, 0.005],
        timestampMs: 500,
        hasActiveHands: true,
      );
      expect(out.emittedLabel, isNull);
    });

    test('supports consecutive repetition of the same sign after short cooldown without duplicates', () {
      final engine = SignDecisionEngine(
        vocabulary: SignVocabulary.fallbackDefault,
        smoothingWindowK: 2,
        cooldownMs: 700,
        sameSignRepeatCooldownMs: 1100,
      );

      const graciasProbs = [0.02, 0.01, 0.02, 0.92, 0.02, 0.01];
      const neutralProbs = [0.88, 0.02, 0.02, 0.04, 0.02, 0.02];

      // 1st emission at t = 1000 ms
      final first = engine.update(
        graciasProbs,
        timestampMs: 1000,
        hasActiveHands: true,
      );
      expect(first.emittedLabel, 'Gracias');
      expect(first.phase, RecognizerPhase.recognized);

      // Immediate duplicate during cooldown (t = 1300 ms) must NOT emit
      final dup = engine.update(
        graciasProbs,
        timestampMs: 1300,
        hasActiveHands: true,
      );
      expect(dup.emittedLabel, isNull);

      // Genuine neutral dip (4 frames at t = 1500..1650 ms)
      for (int k = 0; k < 4; k++) {
        engine.update(neutralProbs, timestampMs: 1500 + k * 50, hasActiveHands: true);
      }

      // Consecutive repetition of 'Gracias' after cooldown (t = 2200..2250 ms)
      final r1 = engine.update(graciasProbs, timestampMs: 2200, hasActiveHands: true);
      final r2 = engine.update(graciasProbs, timestampMs: 2250, hasActiveHands: true);
      final emittedLabels = [r1.emittedLabel, r2.emittedLabel]
          .whereType<String>()
          .toList();
      expect(emittedLabels, ['Gracias']);
    });

    test('isolates EMA and streaks across temporal scales and chains distinct signs rapidly', () {
      const vocab = SignVocabulary(
        version: 1,
        sequenceLength: 48,
        featureDim: 509,
        noneIndex: 0,
        defaultThreshold: 0.50,
        minMargin: 0.12,
        entries: [
          SignLabelEntry(index: 0, name: 'NINGUNA', threshold: 0.50),
          SignLabelEntry(index: 1, name: 'Hola', threshold: 0.50),
          SignLabelEntry(index: 2, name: 'Gracias', threshold: 0.50),
        ],
      );
      final engine = SignDecisionEngine(vocabulary: vocab);

      // Scale 1 sees Hola at 0.53 (needs 2-frame streak since < 0.56).
      final s1a = engine.update(
        const [0.35, 0.53, 0.12],
        timestampMs: 1000,
        hasActiveHands: true,
        scaleKey: 1,
      );
      expect(s1a.emittedLabel, isNull);

      // Alternating Scale 0 (long idle window) outputs NINGUNA — must NOT wipe Scale 1's streak!
      final s0 = engine.update(
        const [0.95, 0.03, 0.02],
        timestampMs: 1060,
        hasActiveHands: true,
        scaleKey: 0,
      );
      expect(s0.emittedLabel, isNull);

      // Second Scale 1 hit completes streak and emits Hola!
      final s1b = engine.update(
        const [0.35, 0.53, 0.12],
        timestampMs: 1120,
        hasActiveHands: true,
        scaleKey: 1,
      );
      expect(s1b.emittedLabel, 'Hola');

      // Different sign ('Gracias') 600 ms later must emit cleanly (no 1100 ms drop!)
      final nextSign = engine.update(
        const [0.10, 0.05, 0.85],
        timestampMs: 1720,
        hasActiveHands: true,
        scaleKey: 0,
      );
      expect(nextSign.emittedLabel, 'Gracias');
    });
  });

  group('RealtimeSignRecognizer', () {
    test('processes sliding window and emits sign cleanly', () async {
      final backend = _MockBackend(
        const [0.02, 0.01, 0.91, 0.02, 0.02, 0.02], // index 2 = Buenos días
      );
      final recognizer = RealtimeSignRecognizer(
        backend: backend,
        vocabulary: SignVocabulary.fallbackDefault,
        minFramesToInfer: 8,
        inferStride: 2,
      );

      String? detected;
      for (int i = 0; i < 12; i++) {
        final snap = await recognizer.processFrame(
          buildSyntheticFrame(timestampMs: i * 40),
        );
        if (snap.newlyRecognizedSign != null) {
          detected = snap.newlyRecognizedSign;
        }
      }
      expect(detected, 'Buenos días');
    });
  });

  group('LscSpanishNormalizer', () {
    test('normalizes common LSC glosses into natural Spanish', () {
      expect(
        LscSpanishNormalizer.normalize(['Yo', 'Hambre', 'Mucho']),
        'Tengo mucha hambre',
      );
      expect(
        LscSpanishNormalizer.normalize(['Buenos días', '¿Cómo estás?']),
        'Buenos días, ¿cómo estás?',
      );
      expect(
        LscSpanishNormalizer.normalize(['Gracias', 'Familia']),
        'Gracias Familia',
      );
    });
  });

  group('Nivel 2 enhancements', () {
    test('HolisticFeatureExtractor zeroes face block when useFaceFeatures=false', () {
      final ex = HolisticFeatureExtractor(useFaceFeatures: false);
      final feat = ex.extract(buildSyntheticFrame(includeFace: true));
      expect(feat[HolisticConstants.masksOffset + 2], closeTo(0.0, 1e-6));
      for (int i = HolisticConstants.faceOffset;
          i < HolisticConstants.faceOffset + HolisticConstants.faceDim;
          i++) {
        expect(feat[i], closeTo(0.0, 1e-6));
      }
    });

    test('SignDecisionEngine filters by active context and exposes Top-2 suggestions', () {
      final engine = SignDecisionEngine(
        vocabulary: SignVocabulary.fallbackDefault,
      );
      // Medium confidence (below 0.68 threshold) -> yields Top-2 suggestions
      final mid = engine.update(
        const [0.10, 0.45, 0.35, 0.05, 0.03, 0.02],
        timestampMs: 500,
        hasActiveHands: true,
      );
      expect(mid.emittedLabel, isNull);
      expect(mid.suggestions.length, 2);
      expect(mid.suggestions.first.label, 'Ayuda');

      // Context mask restricting active labels to {'Gracias'} boosts Gracias cleanly
      engine.setActiveLabels(const {'Gracias'});
      final masked = engine.update(
        const [0.05, 0.40, 0.20, 0.30, 0.03, 0.02],
        timestampMs: 1200,
        hasActiveHands: true,
      );
      expect(masked.emittedLabel, 'Gracias');
    });

    test('PrototypeStore computes 3-phase embedding and matches custom sign offline', () {
      final ex = HolisticFeatureExtractor(useFaceFeatures: false);
      final frames = List.generate(
        16,
        (i) => ex.extract(
          buildSyntheticFrame(timestampMs: i * 40, rightWristOffsetX: i * 0.01),
        ),
      );
      final seq = HolisticFeatureExtractor.resampleSequence(frames);
      final emb = PrototypeStore.computeEmbedding(seq);

      final store = PrototypeStore();
      store.addExample('Agua', emb);
      final match = store.match(emb);
      expect(match, isNotNull);
      expect(match!.label, 'Agua');
      expect(match.similarity, closeTo(1.0, 1e-4));
    });
  });
}
