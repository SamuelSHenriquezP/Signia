import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:signia/camera/holistic_frame.dart';
import 'package:signia/features/holistic_feature_extractor.dart';
import 'package:signia/ml/avatar_pose_3d.dart';
import 'package:signia/ml/avatar_to_machine_trainer.dart';
import 'package:signia/ml/fingerspelling_engine.dart';
import 'package:signia/ml/prototype_store.dart';
import 'package:signia/ml/realtime_sign_recognizer.dart';
import 'package:signia/ml/rnm_grammar_detector.dart';
import 'package:signia/ml/self_learning_engine.dart';
import 'package:signia/ml/sign_vocabulary.dart';
import 'package:signia/ml/tflite_backend.dart';
import 'package:signia/speech/lsc_spanish_normalizer.dart';
import 'package:signia/speech/spanish_to_lsc_translator.dart';
import 'package:signia/ui/humanoid_avatar_3d.dart';

import 'holistic_feature_extractor_test.dart';

class _ConstBackend implements SignInferenceBackend {
  final List<double> probs;
  _ConstBackend(this.probs);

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
    return InferenceResult(probabilities: probs, latencyMs: 2.5);
  }

  @override
  Future<void> close() async {}
}

void main() {
  group('AvatarPose3D & AvatarClip3D', () {
    test('extracts 3D clip from HolisticFrames and interpolates smoothly', () {
      final raw = List.generate(
        10,
        (i) => buildSyntheticFrame(
          timestampMs: i * 40,
          rightWristOffsetX: i * 0.01,
        ),
      );
      final clip = AvatarClip3D.fromHolisticFrames('Gracias', raw);
      expect(clip.frames.length, 10);

      final mid = clip.sampleAt(0.5);
      expect(mid.rightHand.length, 21);
      expect(mid.nose.y.isFinite, isTrue);

      final roundTrip = AvatarClip3D.fromJson(clip.toJson());
      expect(roundTrip.label, 'Gracias');
      expect(roundTrip.frames.length, clip.frames.length);
    });

    test('generates procedural 3D reference clips for LSC signs', () {
      final hola = AvatarClip3D.proceduralForSign('Hola');
      final pregunta = AvatarClip3D.proceduralForSign('¿Cómo estás?');
      expect(hola.frames.length, 24);
      expect(hola.durationMs, greaterThan(1000));
      expect(pregunta.frames.first.browRaise, lessThan(0.0));
      expect(hola.frames.first.smile, greaterThan(0.5));
    });

    test('preserves exact non-uniform millisecond timestamps during playback', () {
      final raw = [
        buildSyntheticFrame(timestampMs: 1000, rightWristOffsetX: 0.00),
        buildSyntheticFrame(timestampMs: 1100, rightWristOffsetX: 0.02),
        buildSyntheticFrame(timestampMs: 1600, rightWristOffsetX: 0.12),
      ];
      final clip = AvatarClip3D.fromHolisticFrames('Test', raw);
      expect(clip.durationMs, 600);
      expect(clip.frames[1].timestampMs, 100);
      expect(clip.frames[2].timestampMs, 600);

      // At 50 ms (halfway between 0 ms and 100 ms), interpolated timestamp is 50 ms
      final at50 = clip.sampleAtTimeMs(50);
      expect(at50.timestampMs, closeTo(50, 2));
    });

    test('AvatarToMachineTrainer synthesizes 8 multi-angle/speed/mirror variants offline', () async {
      final clip = AvatarClip3D.proceduralForSign('Gracias');
      final store = PrototypeStore();
      final report = await AvatarToMachineTrainer.trainFromAvatarClip(
        clip: clip,
        prototypeStore: store,
        includeMirroredHand: true,
      );

      expect(report.label, 'Gracias');
      expect(report.generatedVariants, 8);
      expect(report.totalActiveExemplars, 8);
      expect(store.getByLabel('Gracias'), isNotNull);
    });
  });

  group('SelfLearningEngine & Continuous LSC Composer', () {
    test('learns variants, reference clips, confusion priors, and custom phrases', () async {
      final protoStore = PrototypeStore();
      final engine = SelfLearningEngine(prototypeStore: protoStore);
      final ex = HolisticFeatureExtractor(useFaceFeatures: false);

      List<double> makeEmb(double step) {
        final feats = List.generate(
          16,
          (i) => ex.extract(
            buildSyntheticFrame(timestampMs: i * 40, rightWristOffsetX: i * step),
          ),
        );
        return PrototypeStore.computeEmbedding(
          HolisticFeatureExtractor.resampleSequence(feats),
        );
      }

      final clip = AvatarClip3D.proceduralForSign('Gracias');
      final res1 = await engine.confirmOrCorrectSign(
        confirmedLabel: 'Gracias',
        predictedLabel: 'Ayuda',
        embedding: makeEmb(0.01),
        capturedClip: clip,
      );
      expect(res1.correctedFromMismatch, isTrue);
      expect(res1.totalVariants, 1);

      // Multi-reference clips now include standard + user variant
      expect(engine.referenceClipsFor('Gracias').length, 2);

      // Second correction activates confusion prior (Ayuda -> Gracias)
      await engine.confirmOrCorrectSign(
        confirmedLabel: 'Gracias',
        predictedLabel: 'Ayuda',
        embedding: makeEmb(0.025),
      );
      final probs = [0.05, 0.55, 0.05, 0.30, 0.03, 0.02]; // idx 1=Ayuda, idx 3=Gracias
      final beforeGracias = probs[3];
      engine.applyConfusionPriors(probs, SignVocabulary.fallbackDefault);
      expect(probs[3], greaterThan(beforeGracias));

      // Multi-sign learned phrase overrides default normalization
      await engine.learnPhrase(['Hola', 'Café', 'Por favor'], 'Hola, me regalas un café');
      final composed = LscSpanishNormalizer.normalize(
        ['Hola', 'Café', 'Por favor'],
        learnedPhrases: engine.learnedPhrases,
      );
      expect(composed, 'Hola, me regalas un café');

      // Built-in rich multi-sign composition
      expect(
        LscSpanishNormalizer.normalize(['Yo', 'Sentir', 'Feliz']),
        'Me siento feliz',
      );
      expect(
        LscSpanishNormalizer.normalize(['¿Dónde?', 'Trabajar', 'Tú']),
        '¿Dónde trabajas?',
      );

      // Export confirmed 3D variants to JSONL compatible with training/dataset.py
      final jsonl = engine.buildJsonlExport(participantId: 'P_TEST');
      final lines = jsonl.trim().split('\n');
      expect(lines.length, 1);
      final parsed = jsonDecode(lines.first) as Map<String, dynamic>;
      expect(parsed['participant_id'], 'P_TEST');
      expect(parsed['label'], 'Gracias');
      expect((parsed['frames'] as List).length, 24);
    });

    test('SpanishToLscTranslator translates Spanish sentences & concatenates 3D clips', () {
      final res = SpanishToLscTranslator.translate(
        'Hola, tengo mucha hambre, quiero un café por favor',
        vocabulary: SignVocabulary.fallbackDefault,
        customLabels: const ['Hola', 'Café', 'Mucho'],
      );
      expect(
        res.glosses,
        ['Hola', 'Yo', 'Hambre', 'Mucho', 'Yo', 'Café', 'Por favor'],
      );

      final sentenceClip = AvatarClip3D.concatenate([
        AvatarClip3D.proceduralForSign('Hola'),
        AvatarClip3D.proceduralForSign('Gracias'),
      ]);
      expect(sentenceClip.segments.length, 2);
      expect(sentenceClip.activeLabelAt(100), 'Hola');
      expect(
        sentenceClip.activeLabelAt(sentenceClip.durationMs - 100.0),
        'Gracias',
      );
    });

    test('FingerspellingEngine spells names in 3D and classifies static handshapes including O', () {
      final clip = FingerspellingEngine.buildWordClip('Samuel');
      expect(clip.segments.length, 6);
      expect(clip.segments.first.label, 'Samuel (S)');
      expect(clip.segments.last.label, 'Samuel (L)');
      expect(clip.frames.first.rightHand.length, 21);

      const zero = Landmark3D(0, 0, 0);
      for (final expected in ['A', 'D', 'F', 'I', 'L', 'O', 'S', 'U', 'V', 'W', 'Y']) {
        final hand = FingerspellingEngine.buildLetterHand(expected, zero);
        expect(
          FingerspellingEngine.classifyStaticHand(hand),
          expected,
          reason: 'Expected static handshape $expected to classify accurately',
        );
      }

      // Consecutive fingerspelled single letters collapse into a proper word
      expect(
        LscSpanishNormalizer.normalize(['Hola', 'A', 'N', 'A']),
        'Hola Ana',
      );
    });

    test('RnmGrammarDetector detects negation & questions without false-firing on joyful greetings', () {
      final rnm = RnmGrammarDetector();
      // Simulate head-shake (yaw oscillation) -> negation
      final yaws = [0.0, 0.14, 0.02, -0.14, 0.04, 0.15, -0.08];
      RnmCue last = RnmCue.neutral;
      for (final y in yaws) {
        last = rnm.updateFromAngles(headYaw: y, headPitch: 0.0, browRaise: 0.0);
      }
      expect(last, RnmCue.negation);
      expect(
        LscSpanishNormalizer.normalize(['Yo', 'Hambre'], rnmCue: last),
        'No tengo hambre',
      );

      // Simulate sustained furrowed brows -> WH question
      rnm.reset();
      for (int i = 0; i < 8; i++) {
        last = rnm.updateFromAngles(headYaw: 0.0, headPitch: 0.0, browRaise: -0.6);
      }
      expect(last, RnmCue.question);
      expect(
        LscSpanishNormalizer.normalize(['Tú', 'Bien'], rnmCue: last),
        '¿Estás bien?',
      );

      // Joyful greeting (mild brow raise + broad smile) must stay neutral
      rnm.reset();
      for (int i = 0; i < 8; i++) {
        last = rnm.updateFromAngles(
          headYaw: 0.0,
          headPitch: 0.0,
          browRaise: 0.35,
          smile: 0.75,
        );
      }
      expect(last, RnmCue.neutral);
    });

    test('SelfLearningEngine exports and imports shareable .signia.json regional packs', () async {
      final srcProto = PrototypeStore();
      final srcEngine = SelfLearningEngine(prototypeStore: srcProto);
      await AvatarToMachineTrainer.trainFromAvatarClip(
        clip: AvatarClip3D.proceduralForSign('Café'),
        prototypeStore: srcProto,
        includeMirroredHand: false,
      );
      await srcEngine.confirmOrCorrectSign(
        confirmedLabel: 'Café',
        capturedClip: AvatarClip3D.proceduralForSign('Café'),
      );
      await srcEngine.learnPhrase(['Hola', 'Café'], 'Hola, quiero un tinto');

      final packJson = srcEngine.exportRegionalPackJson(
        packName: 'LSC Paisa',
        region: 'Antioquia',
      );

      // Import into a brand-new device store
      final dstProto = PrototypeStore();
      final dstEngine = SelfLearningEngine(prototypeStore: dstProto);
      final imported = await dstEngine.importRegionalPackJson(packJson);

      expect(imported.packName, 'LSC Paisa');
      expect(imported.signsMerged, 1);
      expect(imported.clipsMerged, 1);
      expect(imported.phrasesMerged, 1);
      expect(dstProto.getByLabel('Café'), isNotNull);
      expect(
        LscSpanishNormalizer.normalize(
          ['Hola', 'Café'],
          learnedPhrases: dstEngine.learnedPhrases,
        ),
        'Hola, quiero un tinto',
      );
    });

    test('SelfLearningEngine queues pending variants without mutating prototypes until approved later', () async {
      final protoStore = PrototypeStore();
      final engine = SelfLearningEngine(prototypeStore: protoStore);
      final ex = HolisticFeatureExtractor(useFaceFeatures: false);
      final feats = List.generate(
        16,
        (i) => ex.extract(buildSyntheticFrame(timestampMs: i * 40)),
      );
      final emb = PrototypeStore.computeEmbedding(
        HolisticFeatureExtractor.resampleSequence(feats),
      );

      // Queuing during live translation must NOT train PrototypeStore yet
      await engine.queuePendingVariant(
        label: 'Gracias',
        predictedLabel: 'Bien',
        embedding: emb,
        capturedClip: AvatarClip3D.proceduralForSign('Gracias'),
      );
      expect(engine.pendingCount, 1);
      expect(protoStore.getByLabel('Gracias'), isNull);

      // Approving later in Calibrar trains it cleanly and clears the queue
      final item = engine.pendingQueue.first;
      await engine.approvePendingItem(item.id);
      expect(engine.pendingCount, 0);
      expect(protoStore.getByLabel('Gracias'), isNotNull);
    });

    test('SpanishToLscTranslator preserves exact word order when mixing signs and fingerspelling', () {
      final res = SpanishToLscTranslator.translate(
        'Hola Samuel gracias',
        vocabulary: SignVocabulary.fallbackDefault,
        customLabels: const ['Hola'],
      );
      expect(res.tokens.length, 3);
      expect(res.tokens[0].text, 'Hola');
      expect(res.tokens[0].isFingerspelled, isFalse);
      expect(res.tokens[1].text, 'samuel');
      expect(res.tokens[1].isFingerspelled, isTrue);
      expect(res.tokens[2].text, 'Gracias');
      expect(res.tokens[2].isFingerspelled, isFalse);
    });

    test('AvatarPose3D.toHolisticFrame keeps eyes/ears anatomically aligned and reconstructs 52-pt RNM face', () {
      final pose = AvatarPose3D.neutral(browRaise: -0.65, smile: 0.6, mouthOpen: 0.45);
      final frame = pose.toHolisticFrame();
      expect(frame.pose.length, 33);
      expect(frame.face.length, 52);
      expect(frame.hasFace, isTrue);

      final roundTrip = AvatarPose3D.fromHolisticFrame(frame);
      expect(roundTrip.browRaise, lessThan(-0.4));
      expect(roundTrip.mouthOpen, greaterThan(0.25));

      final mirrored = pose.toHolisticFrame(mirrorLeftRight: true);
      // Left eye (2) and left shoulder (11) must be on the same side relative to nose (0)
      final noseX = mirrored.pose[0].x;
      final leftEyeDelta = mirrored.pose[2].x - noseX;
      final leftShoulderDelta = mirrored.pose[11].x - noseX;
      expect(leftEyeDelta * leftShoulderDelta, greaterThan(0.0));
    });

    test('PrototypeStore case-insensitivity, custom signs under context presets, and removeSignCompletely', () async {
      final store = PrototypeStore();
      final engine = SelfLearningEngine(prototypeStore: store);
      final ex = HolisticFeatureExtractor(useFaceFeatures: false);
      final feats = List.generate(
        16,
        (i) => ex.extract(buildSyntheticFrame(timestampMs: i * 40)),
      );
      final emb = PrototypeStore.computeEmbedding(
        HolisticFeatureExtractor.resampleSequence(feats),
      );

      await engine.confirmOrCorrectSign(
        confirmedLabel: 'Agua',
        predictedLabel: 'Café',
        embedding: emb,
        capturedClip: AvatarClip3D.proceduralForSign('Agua'),
      );
      await engine.queuePendingVariant(
        label: 'agua',
        embedding: emb,
      );

      // Case-insensitive lookup and custom sign survival under thematic context preset
      expect(store.getByLabel('AGUA'), isNotNull);
      final match = store.match(
        emb,
        allowedLabels: const {'Café', 'Hambre'},
        baseVocabularyLabels: const {'café', 'hambre', 'gracias'},
      );
      expect(match, isNotNull);
      expect(match!.label, 'Agua');
      expect(match.secondSimilarity, closeTo(0.79, 1e-6));
      expect(match.margin, greaterThan(0.15));

      // removeSignCompletely purges prototype, 3D reference clips, and pending queue
      await engine.removeSignCompletely('AGUA');
      expect(store.getByLabel('Agua'), isNull);
      expect(engine.pendingCount, 0);
      expect(engine.referenceClipsFor('Agua').length, 1); // only procedural base left
    });
  });

  group('RealtimeSignRecognizer continuous pause & clip capture', () {
    test('captures 3D clip on recognition and signals phrase pause when hands drop', () async {
      final protoStore = PrototypeStore();
      final engine = SelfLearningEngine(prototypeStore: protoStore);
      // Index 3 = Gracias in fallbackDefault
      final backend = _ConstBackend(const [0.02, 0.01, 0.02, 0.92, 0.02, 0.01]);
      final rec = RealtimeSignRecognizer(
        backend: backend,
        vocabulary: SignVocabulary.fallbackDefault,
        prototypeStore: protoStore,
        selfLearningEngine: engine,
        minFramesToInfer: 8,
        inferStride: 2,
      );

      String? emitted;
      for (int i = 0; i < 12; i++) {
        final snap = await rec.processFrame(
          buildSyntheticFrame(timestampMs: i * 40),
        );
        if (snap.newlyRecognizedSign != null) emitted = snap.newlyRecognizedSign;
      }
      expect(emitted, 'Gracias');
      expect(rec.lastCapturedClip, isNotNull);
      expect(rec.lastCapturedEmbedding, isNotNull);

      // Lower hands -> should trigger phrasePauseDetected cleanly
      bool paused = false;
      for (int i = 0; i < 12; i++) {
        final snap = await rec.processFrame(
          buildSyntheticFrame(
            timestampMs: 600 + i * 50,
            includeLeftHand: false,
            includeRightHand: false,
          ),
        );
        if (snap.phrasePauseDetected) paused = true;
      }
      expect(paused, isTrue);
    });

    test('preserves 1-3 frame GapFill tracking drops mid-sign without losing recognition', () async {
      final backend = _ConstBackend(const [0.02, 0.01, 0.02, 0.90, 0.03, 0.02]);
      final rec = RealtimeSignRecognizer(
        backend: backend,
        vocabulary: SignVocabulary.fallbackDefault,
        minFramesToInfer: 8,
        inferStride: 2,
      );

      String? emitted;
      for (int i = 0; i < 11; i++) {
        // Drop hand detection on frames 4 and 5 (2-frame motion blur blink)
        final dropHands = (i == 4 || i == 5);
        final snap = await rec.processFrame(
          buildSyntheticFrame(
            timestampMs: i * 35,
            includeLeftHand: !dropHands,
            includeRightHand: !dropHands,
          ),
        );
        if (snap.newlyRecognizedSign != null) emitted = snap.newlyRecognizedSign;
      }
      expect(emitted, 'Gracias');
    });
  });

  group('HumanoidAvatar3D widget', () {
    testWidgets('renders 3D humanoid and switches angle presets cleanly', (tester) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: HumanoidAvatar3D(
              clips: [
                AvatarClip3D.proceduralForSign('Hola'),
                AvatarClip3D.proceduralForSign('Gracias'),
              ],
            ),
          ),
        ),
      );
      await tester.pump(const Duration(milliseconds: 100));

      expect(find.text('Frente'), findsOneWidget);
      expect(find.text('Perfil'), findsOneWidget);
      expect(find.text('Ref 1/2 ↻'), findsOneWidget);

      await tester.tap(find.text('Perfil'));
      await tester.pump();
      await tester.tap(find.text('Ref 1/2 ↻'));
      await tester.pump();
      expect(find.text('Ref 2/2 ↻'), findsOneWidget);
    });

    testWidgets('renders in real-time 3D Live Mirror mode cleanly', (tester) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: HumanoidAvatar3D(
              clips: const [],
              livePose: AvatarPose3D.neutral(),
            ),
          ),
        ),
      );
      await tester.pump();
      expect(find.text('Espejo 3D en vivo'), findsOneWidget);
    });
  });
}
