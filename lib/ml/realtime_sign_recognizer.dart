import 'dart:collection';
import 'dart:math' as math;
import 'dart:typed_data';

import '../camera/holistic_frame.dart';
import '../features/holistic_constants.dart';
import '../features/holistic_feature_extractor.dart';
import 'prototype_store.dart';
import 'sign_decision_engine.dart';
import 'sign_vocabulary.dart';
import 'tflite_backend.dart';

class RecognitionSnapshot {
  final RecognizerPhase phase;
  final String? newlyRecognizedSign;
  final double confidence;
  final List<ClassScore> top3;
  final List<ClassScore> suggestions;
  final double fps;
  final double inferenceLatencyMs;
  final bool hasPose;
  final bool hasFace;
  final bool hasLeftHand;
  final bool hasRightHand;
  final double motionEnergy;

  const RecognitionSnapshot({
    required this.phase,
    required this.newlyRecognizedSign,
    required this.confidence,
    required this.top3,
    this.suggestions = const [],
    required this.fps,
    required this.inferenceLatencyMs,
    required this.hasPose,
    required this.hasFace,
    required this.hasLeftHand,
    required this.hasRightHand,
    this.motionEnergy = 0.0,
  });
}

/// Real-time multi-window orchestrator with:
/// - Automatic `useFaceFeatures` gating matching the trained model
/// - Dual-window inference (24-frame fast + 48-frame full)
/// - Peak-sensitive EMA decision engine + active context masking
/// - Seamless fusion with on-device Few-Shot [PrototypeStore] for personal
///   adaptation and brand-new custom signs.
class RealtimeSignRecognizer {
  final SignInferenceBackend backend;
  final SignVocabulary vocabulary;
  final PrototypeStore prototypeStore;
  late final HolisticFeatureExtractor _extractor;
  late final SignDecisionEngine _decisionEngine;

  final int windowSize;
  final int shortWindowSize;
  final int minFramesToInfer;
  final int inferStride;

  final ListQueue<Float32List> _window = ListQueue<Float32List>();
  final ListQueue<int> _frameTimestamps = ListQueue<int>();

  int _framesSinceLastInfer = 0;
  bool _inferInFlight = false;
  double _lastLatencyMs = 0.0;
  double _lastMotionEnergy = 0.0;
  int _lastCustomEmitMs = -100000;
  DecisionOutcome _lastOutcome = const DecisionOutcome(
    phase: RecognizerPhase.waiting,
    emittedLabel: null,
    confidence: 0.0,
    top3: [],
  );

  RealtimeSignRecognizer({
    required this.backend,
    required this.vocabulary,
    PrototypeStore? prototypeStore,
    this.windowSize = HolisticConstants.sequenceLength,
    this.shortWindowSize = 24,
    this.minFramesToInfer = 12,
    this.inferStride = 2,
  }) : prototypeStore = prototypeStore ?? PrototypeStore() {
    _extractor = HolisticFeatureExtractor(
      useFaceFeatures: vocabulary.useFaceFeatures,
    );
    _decisionEngine = SignDecisionEngine(vocabulary: vocabulary);
  }

  void setActiveLabels(Set<String>? labels) {
    _decisionEngine.setActiveLabels(labels);
  }

  void reset() {
    _extractor.reset();
    _decisionEngine.reset();
    _window.clear();
    _frameTimestamps.clear();
    _framesSinceLastInfer = 0;
    _lastMotionEnergy = 0.0;
    _lastOutcome = const DecisionOutcome(
      phase: RecognizerPhase.waiting,
      emittedLabel: null,
      confidence: 0.0,
      top3: [],
    );
  }

  Future<RecognitionSnapshot> processFrame(HolisticFrame frame) async {
    _trackFps(frame.timestampMs);

    final feat = _extractor.extract(frame);
    _window.addLast(feat);
    while (_window.length > windowSize) {
      _window.removeFirst();
    }

    final lSpeed = feat[HolisticConstants.dynamicsOffset + 96];
    final rSpeed = feat[HolisticConstants.dynamicsOffset + 97];
    _lastMotionEnergy = math.max(lSpeed, rSpeed);

    String? emitted;
    _framesSinceLastInfer++;

    if (!frame.hasAnyHand) {
      _lastOutcome = _decisionEngine.update(
        const [],
        timestampMs: frame.timestampMs,
        hasActiveHands: false,
      );
    } else if (backend.isLoaded &&
        !_inferInFlight &&
        _window.length >= minFramesToInfer &&
        _framesSinceLastInfer >= inferStride) {
      _framesSinceLastInfer = 0;
      _inferInFlight = true;
      try {
        final fullList = _window.toList(growable: false);
        final fullTensor = HolisticFeatureExtractor.resampleSequence(
          fullList,
          targetLength: vocabulary.sequenceLength,
        );
        final fullRes = await backend.predict(
          fullTensor,
          seqLen: vocabulary.sequenceLength,
          featDim: vocabulary.featureDim,
        );

        var chosenProbs = List<double>.from(fullRes.probabilities);
        var chosenTensor = fullTensor;
        var totalLatency = fullRes.latencyMs;

        if (fullList.length >= shortWindowSize + 6) {
          final shortList = fullList.sublist(fullList.length - shortWindowSize);
          final shortTensor = HolisticFeatureExtractor.resampleSequence(
            shortList,
            targetLength: vocabulary.sequenceLength,
          );
          final shortRes = await backend.predict(
            shortTensor,
            seqLen: vocabulary.sequenceLength,
            featDim: vocabulary.featureDim,
          );
          totalLatency += shortRes.latencyMs;
          if (_preferShortWindow(fullRes.probabilities, shortRes.probabilities)) {
            chosenProbs = List<double>.from(shortRes.probabilities);
            chosenTensor = shortTensor;
          }
        }

        // Fuse on-device Few-Shot user prototypes (if any)
        String? customLabelEmitted;
        double customSim = 0.0;
        if (!prototypeStore.isEmpty) {
          final liveEmb = PrototypeStore.computeEmbedding(chosenTensor);
          final match = prototypeStore.match(liveEmb);
          if (match != null && match.similarity >= 0.78) {
            final idx = _indexOfLabel(match.label);
            if (idx > 0 && idx < chosenProbs.length) {
              // Boost matching LSC50 class using personal prototype similarity
              chosenProbs[idx] =
                  (0.60 * chosenProbs[idx] + 0.40 * match.similarity)
                      .clamp(0.0, 1.0);
              _renormalize(chosenProbs);
            } else if (idx < 0 &&
                match.similarity >= 0.85 &&
                match.margin >= 0.06 &&
                frame.timestampMs - _lastCustomEmitMs >= 950) {
              // Brand-new custom sign not in LSC50!
              customLabelEmitted = match.label;
              customSim = match.similarity;
              _lastCustomEmitMs = frame.timestampMs;
            }
          }
        }

        _lastLatencyMs = totalLatency;
        if (customLabelEmitted != null) {
          emitted = customLabelEmitted;
          _lastOutcome = DecisionOutcome(
            phase: RecognizerPhase.recognized,
            emittedLabel: customLabelEmitted,
            confidence: customSim,
            top3: [
              ClassScore(
                index: -1,
                label: customLabelEmitted,
                probability: customSim,
              ),
            ],
          );
        } else {
          _lastOutcome = _decisionEngine.update(
            chosenProbs,
            timestampMs: frame.timestampMs,
            hasActiveHands: frame.hasAnyHand,
          );
          emitted = _lastOutcome.emittedLabel;
        }
      } finally {
        _inferInFlight = false;
      }
    }

    return RecognitionSnapshot(
      phase: _lastOutcome.phase,
      newlyRecognizedSign: emitted,
      confidence: _lastOutcome.confidence,
      top3: _lastOutcome.top3,
      suggestions: _lastOutcome.suggestions,
      fps: _computeFps(),
      inferenceLatencyMs: _lastLatencyMs,
      hasPose: frame.hasPose,
      hasFace: frame.hasFace,
      hasLeftHand: frame.hasLeftHand,
      hasRightHand: frame.hasRightHand,
      motionEnergy: _lastMotionEnergy,
    );
  }

  int _indexOfLabel(String label) {
    final lower = label.toLowerCase();
    for (final entry in vocabulary.entries) {
      if (entry.name.toLowerCase() == lower) return entry.index;
    }
    return -1;
  }

  void _renormalize(List<double> probs) {
    double s = 0.0;
    for (final v in probs) {
      s += v;
    }
    if (s <= 1e-8) return;
    for (int i = 0; i < probs.length; i++) {
      probs[i] /= s;
    }
  }

  bool _preferShortWindow(List<double> fullProbs, List<double> shortProbs) {
    if (shortProbs.isEmpty || fullProbs.isEmpty) return false;
    double bestSign(List<double> p) {
      double b = 0.0;
      for (int i = 0; i < p.length; i++) {
        if (i == vocabulary.noneIndex) continue;
        if (p[i] > b) b = p[i];
      }
      return b;
    }
    return bestSign(shortProbs) > bestSign(fullProbs) + 0.05;
  }

  void _trackFps(int tsMs) {
    _frameTimestamps.addLast(tsMs);
    while (_frameTimestamps.length > 20) {
      _frameTimestamps.removeFirst();
    }
  }

  double _computeFps() {
    if (_frameTimestamps.length < 2) return 0.0;
    final spanMs = _frameTimestamps.last - _frameTimestamps.first;
    if (spanMs <= 0) return 0.0;
    return ((_frameTimestamps.length - 1) * 1000.0) / spanMs;
  }
}
