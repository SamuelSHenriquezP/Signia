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
  _Learning() : super(prototypeStore: PrototypeStore()) {
    autoLearnEnabled = false;
  }
  String? correctedClip;
  @override
  Future<LearningFeedbackResult> confirmOrCorrectSign({
    required String confirmedLabel,
    String? predictedLabel,
    List<double>? embedding,
    AvatarClip3D? capturedClip,
  }) async {
    correctedClip = capturedClip?.label;
    return LearningFeedbackResult(
      label: confirmedLabel,
      addedNewVariant: true,
      totalVariants: 1,
      correctedFromMismatch: true,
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
}
