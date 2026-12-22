import 'dart:async';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:signia/camera/camera_service.dart';
import 'package:signia/camera/holistic_frame.dart';
import 'package:signia/ml/avatar_pose_3d.dart';
import 'package:signia/ml/prototype_store.dart';
import 'package:signia/ml/self_learning_engine.dart';
import 'package:signia/ml/tflite_backend.dart';
import 'package:signia/ui/humanoid_avatar_3d.dart';
import 'package:signia/ui/translator_screen.dart';

import 'holistic_feature_extractor_test.dart' show buildSyntheticFrame;

class _Camera extends CameraService {
  final frames = StreamController<HolisticFrame>.broadcast();
  @override
  Stream<HolisticFrame> get holisticFrames => frames.stream;
}

class _Model extends AndroidTfliteBackend {
  List<double> output = [0, 1, 0, 0, 0, 0];
  @override
  bool get isLoaded => true;
  @override
  Future<InferenceResult> predict(
    Float32List flatInput, {
    required int seqLen,
    required int featDim,
  }) async => InferenceResult(probabilities: output, latencyMs: 1);
}

class _Learning extends SelfLearningEngine {
  final bool persistPrototype;
  _Learning({this.persistPrototype = false})
      : super(prototypeStore: PrototypeStore()) {
    autoLearnEnabled = false;
  }
  String? correctedClip;
  final List<String> confirmedLabels = [];
  int savedRawFrameCount = 0;
  @override
  Future<LearningFeedbackResult> confirmOrCorrectSign({
    required String confirmedLabel,
    String? predictedLabel,
    List<double>? embedding,
    AvatarClip3D? capturedClip,
    List<HolisticFrame>? rawFrames,
    String? feedbackType,
  }) async {
    correctedClip = capturedClip?.label;
    confirmedLabels.add(confirmedLabel);
    if (rawFrames != null) savedRawFrameCount += rawFrames.length;
    if (persistPrototype &&
        embedding != null &&
        embedding.length == PrototypeStore.embeddingDim) {
      prototypeStore.addExample(confirmedLabel, embedding);
    }
    return LearningFeedbackResult(
      label: confirmedLabel,
      addedNewVariant: true,
      totalVariants: variantCountFor(confirmedLabel),
      totalSamples: repetitionCountFor(confirmedLabel) == 0
          ? 1
          : repetitionCountFor(confirmedLabel),
      correctedFromMismatch:
          predictedLabel != null && predictedLabel != confirmedLabel,
    );
  }
}

void main() {
  testWidgets(
    'Correction keeps earlier clauses and uses the accepted gesture',
    (tester) async {
      tester.view.physicalSize = const Size(320, 680);
      tester.view.devicePixelRatio = 1;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);
      final camera = _Camera();
      final model = _Model();
      final learning = _Learning();
      addTearDown(camera.frames.close);
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: TranslatorScreen(
              themeMode: ThemeMode.light,
              onToggleTheme: () {},
              cameraService: camera,
              cameraPermissionGranted: true,
              modelReady: true,
              tfliteBackend: model,
              selfLearningEngine: learning,
              prototypeStore: learning.prototypeStore,
            ),
          ),
        ),
      );
      int time = 0;
      Future<void> send(int count, {bool hand = true}) async {
        for (var i = 0; i < count; i++) {
          time += 110;
          camera.frames.add(
            buildSyntheticFrame(
              timestampMs: time,
              includeFace: false,
              includeLeftHand: false,
              includeRightHand: hand,
            ),
          );
          await tester.pump(const Duration(milliseconds: 110));
        }
        await tester.pump();
      }

      await send(1, hand: false);
      expect(find.text('Levanta una mano para empezar'), findsOneWidget);
      expect(find.byType(HumanoidAvatar3D), findsNothing);
      await send(6);
      await send(11, hand: false);
      expect(find.textContaining('Ayuda'), findsOneWidget);
      model.output = [0, 0, 0, 1, 0, 0];
      await send(6);
      await send(11, hand: false);
      expect(find.textContaining('Gracias'), findsOneWidget);
      model.output = [0.4, 0, 0, 0, 0.6, 0];
      await send(6);
      await send(11, hand: false);
      expect(find.text('¿Hambre?'), findsOneWidget);
      await tester.tap(find.text('Corregir'));
      await tester.pumpAndSettle();
      expect(find.text('Corregir seña'), findsOneWidget);
      expect(find.byType(HumanoidAvatar3D), findsNothing);
      model.output = [0, 0, 0, 0, 1, 0];
      await send(8);
      await tester.enterText(find.byType(TextField), 'Hola');
      await tester.pump();
      await tester.tap(find.text('Guardar'));
      await tester.pumpAndSettle();
      expect(learning.correctedClip, 'Gracias');
      expect(find.textContaining(RegExp('Ayuda.*Hola')), findsOneWidget);
      expect(find.textContaining('Gracias'), findsNothing);
      expect(find.text('¿Hambre?'), findsNothing);
      await tester.tap(find.byTooltip('Limpiar'));
      await tester.pump();
      expect(find.text('Corregir'), findsNothing);
      await send(6);
      expect(find.text('Hambre'), findsOneWidget);
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'Active learning asks on recognition, learns on Sí, and asks to teach unknown gestures',
    (tester) async {
      tester.view.physicalSize = const Size(320, 680);
      tester.view.devicePixelRatio = 1;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);
      final camera = _Camera();
      final model = _Model();
      final learning = _Learning(persistPrototype: true);
      addTearDown(camera.frames.close);
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: TranslatorScreen(
              themeMode: ThemeMode.light,
              onToggleTheme: () {},
              cameraService: camera,
              cameraPermissionGranted: true,
              modelReady: true,
              tfliteBackend: model,
              selfLearningEngine: learning,
              prototypeStore: learning.prototypeStore,
            ),
          ),
        ),
      );
      int time = 0;
      Future<void> send(
        int count, {
        bool leftHand = false,
        bool rightHand = true,
        double moveStep = 0.0,
      }) async {
        for (var i = 0; i < count; i++) {
          time += 70;
          camera.frames.add(
            buildSyntheticFrame(
              timestampMs: time,
              rightWristOffsetX: moveStep * i,
              tx: leftHand ? moveStep * i : 0.0,
              includeFace: false,
              includeLeftHand: leftHand,
              includeRightHand: rightHand,
            ),
          );
          await tester.pump(const Duration(milliseconds: 70));
        }
        await tester.pump();
      }

      // 1. Recognition triggers interactive question "¿Es correcto?" -> tap Sí -> learns immediately
      await send(6);
      expect(find.text('¿Es correcto?'), findsOneWidget);
      await tester.tap(find.text('Sí'));
      await tester.pump();
      expect(learning.confirmedLabels, ['Ayuda']);
      expect(find.textContaining('IA aprendió «Ayuda»'), findsOneWidget);
      expect(find.text('¿Es correcto?'), findsNothing);

      // Clear hands to reset gesture state
      await send(10, rightHand: false);

      // 2. Unrecognized clear moving two-hand gesture triggers "¿Qué seña hiciste?" -> Enseñar
      model.output = [0.99, 0.002, 0.002, 0.002, 0.002, 0.002];
      await send(12, leftHand: true, rightHand: true, moveStep: 0.03);
      await send(8, leftHand: false, rightHand: false);
      expect(find.text('¿Qué seña hiciste?'), findsOneWidget);
      await tester.tap(find.text('Enseñar'));
      await tester.pumpAndSettle();
      expect(find.text('Enseñar seña a la IA'), findsOneWidget);
      await tester.enterText(find.byType(TextField), 'Café');
      await tester.pump();
      await tester.tap(find.text('Guardar'));
      await tester.pumpAndSettle();
      expect(learning.confirmedLabels, ['Ayuda', 'Café']);
      expect(learning.savedRawFrameCount, greaterThan(0));
      expect(find.textContaining('Café'), findsWidgets);

      await tester.pumpWidget(const SizedBox.shrink());
    },
  );
}
