import 'dart:collection';
import 'dart:math' as math;
import 'dart:typed_data';

import '../camera/holistic_frame.dart';
import '../features/holistic_constants.dart';
import '../features/holistic_feature_extractor.dart';
import 'avatar_pose_3d.dart';
import 'fingerspelling_engine.dart';
import 'prototype_store.dart';
import 'self_learning_engine.dart';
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

  /// Direct confidence score for [RealtimeSignRecognizer.practiceTargetLabel]
  /// when running in interactive Practice Mode (0.0 otherwise).
  final double targetConfidence;

  /// True once after a natural signing pause following one or more recognized
  /// signs, allowing the translator to auto-speak the complete composed phrase.
  final bool phrasePauseDetected;

  /// True if the engine passively auto-learned a new variant on this frame.
  final bool autoLearnedVariant;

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
    this.targetConfidence = 0.0,
    this.phrasePauseDetected = false,
    this.autoLearnedVariant = false,
  });
}

/// Real-time continuous multi-sign recognizer with:
/// - Active-hand leading-margin trimming & multi-scale temporal windows (16/28/48)
/// - Post-emission buffer flush for clean consecutive multi-sign chaining
/// - Natural phrase-pause detector for automatic full-sentence reading
/// - On-device [SelfLearningEngine] integration (multi-variant k-NN, confusion
///   priors, safe passive auto-adaptation, and 3D Avatar clip capture for confirmation)
class RealtimeSignRecognizer {
  final SignInferenceBackend backend;
  final SignVocabulary vocabulary;
  final PrototypeStore prototypeStore;
  final SelfLearningEngine? selfLearningEngine;
  late final HolisticFeatureExtractor _extractor;
  late final SignDecisionEngine _decisionEngine;

  final int windowSize;
  final int fastWindowSize;
  final int mediumWindowSize;
  final int minFramesToInfer;
  final int inferStride;
  final int phrasePauseMs;

  final ListQueue<Float32List> _window = ListQueue<Float32List>();
  final ListQueue<HolisticFrame> _rawWindow = ListQueue<HolisticFrame>();
  final ListQueue<int> _frameTimestamps = ListQueue<int>();

  Set<String>? _activeLabels;
  Set<String>? _activeLabelsLower;
  late final Set<String> _baseVocabularyLower;
  String? _practiceTargetLabel;
  bool enableFingerspelling;
  int _framesSinceLastInfer = 0;
  int _idleFramesWithoutHands = 0;
  bool _inferInFlight = false;
  double _lastLatencyMs = 0.0;
  double _lastMotionEnergy = 0.0;
  double _lastTargetConfidence = 0.0;
  int _lastCustomEmitMs = -100000;
  int _lastAnyEmitMs = -100000;
  bool _hasUnspokenPhrase = false;
  String? _steadyLetter;
  int _steadyLetterFrames = 0;
  String? _lastEmittedLetter;
  int _lastLetterEmitMs = -100000;

  /// Most recent captured 3D clip & embedding for instant 3D Avatar confirmation/learning.
  AvatarClip3D? lastCapturedClip;
  List<double>? lastCapturedEmbedding;
  String? lastCapturedPredictedLabel;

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
    this.selfLearningEngine,
    this.windowSize = HolisticConstants.sequenceLength,
    this.fastWindowSize = 16,
    this.mediumWindowSize = 28,
    this.minFramesToInfer = 10,
    this.inferStride = 2,
    this.phrasePauseMs = 1550,
    this.enableFingerspelling = false,
  }) : prototypeStore = prototypeStore ?? PrototypeStore() {
    _baseVocabularyLower = vocabulary.signEntries
        .map((e) => e.name.trim().toLowerCase())
        .toSet();
    _extractor = HolisticFeatureExtractor(
      useFaceFeatures: vocabulary.useFaceFeatures,
    );
    _decisionEngine = SignDecisionEngine(vocabulary: vocabulary);
  }

  String? get practiceTargetLabel => _practiceTargetLabel;

  void setActiveLabels(Set<String>? labels) {
    _activeLabels = labels;
    _activeLabelsLower = labels
        ?.map((e) => e.trim().toLowerCase())
        .where((e) => e.isNotEmpty)
        .toSet();
    _decisionEngine.setActiveLabels(labels);
  }

  void setPracticeTarget(String? label) {
    _practiceTargetLabel = label;
    _lastTargetConfidence = 0.0;
  }

  void markPhraseHandled() {
    _hasUnspokenPhrase = false;
  }

  void reset() {
    _extractor.reset();
    _decisionEngine.reset();
    _window.clear();
    _rawWindow.clear();
    _frameTimestamps.clear();
    _framesSinceLastInfer = 0;
    _idleFramesWithoutHands = 0;
    _lastMotionEnergy = 0.0;
    _lastTargetConfidence = 0.0;
    _hasUnspokenPhrase = false;
    _steadyLetter = null;
    _steadyLetterFrames = 0;
    _lastEmittedLetter = null;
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
    bool phrasePauseDetected = false;
    bool autoLearnedVariant = false;

    // Honor 1..3-frame GapFill bridges from HolisticFeatureExtractor so brief
    // motion-blur tracking drops never reset the temporal window or EMA state.
    final hasInterpolatedOrLiveHands = frame.hasAnyHand ||
        feat[HolisticConstants.masksOffset] > 0.1 ||
        feat[HolisticConstants.masksOffset + 1] > 0.1;

    if (!hasInterpolatedOrLiveHands) {
      _idleFramesWithoutHands++;
      _steadyLetter = null;
      _steadyLetterFrames = 0;
      _lastEmittedLetter = null;
      // 3 gap-fill frames + 5 post-gap frames = 8 total raw no-hand frames
      if (_idleFramesWithoutHands >= 5 && _window.isNotEmpty) {
        _window.clear();
        _rawWindow.clear();
      }
      // 3 gap-fill frames + 7 post-gap frames = 10 total raw no-hand frames
      if (_hasUnspokenPhrase &&
          (_idleFramesWithoutHands >= 7 ||
              frame.timestampMs - _lastAnyEmitMs >= phrasePauseMs)) {
        phrasePauseDetected = true;
        _hasUnspokenPhrase = false;
      }
      _lastMotionEnergy = 0.0;
      _lastTargetConfidence = 0.0;
      _lastOutcome = _decisionEngine.update(
        const [],
        timestampMs: frame.timestampMs,
        hasActiveHands: false,
      );
      return _buildSnapshot(
        frame,
        emitted: null,
        phrasePauseDetected: phrasePauseDetected,
      );
    }

    _idleFramesWithoutHands = 0;
    _window.addLast(feat);
    _rawWindow.addLast(frame);
    while (_window.length > windowSize) {
      _window.removeFirst();
    }
    while (_rawWindow.length > windowSize) {
      _rawWindow.removeFirst();
    }

    final lSpeed = feat[HolisticConstants.dynamicsOffset + 96];
    final rSpeed = feat[HolisticConstants.dynamicsOffset + 97];
    _lastMotionEnergy = math.max(lSpeed, rSpeed);

    // Also detect phrase pause if user holds hands still after finishing signs
    if (_hasUnspokenPhrase &&
        _lastMotionEnergy < 0.25 &&
        frame.timestampMs - _lastAnyEmitMs >= phrasePauseMs) {
      phrasePauseDetected = true;
      _hasUnspokenPhrase = false;
    }

    String? emitted;
    _framesSinceLastInfer++;

    if (backend.isLoaded &&
        !_inferInFlight &&
        _window.length >= minFramesToInfer &&
        _framesSinceLastInfer >= inferStride) {
      _framesSinceLastInfer = 0;
      _inferInFlight = true;
      try {
        final rawList = _window.toList(growable: false);
        final activeList = _trimInactiveLeading(rawList);

        // Motion-energy damping: if hands are completely motionless in frame,
        // dampen probabilities so idle hands never spam high-prior signs like "Hola",
        // while still allowing unmistakable high-confidence static signs (>=0.85).
        double peakWindowMotion = 0.0;
        for (final f in activeList) {
          final sp = math.max(
            f[HolisticConstants.dynamicsOffset + 96],
            f[HolisticConstants.dynamicsOffset + 97],
          );
          if (sp > peakWindowMotion) peakWindowMotion = sp;
        }
        final isLowMotion = peakWindowMotion < 0.018 && _practiceTargetLabel == null;

        final fullTensor = HolisticFeatureExtractor.resampleSequence(
          activeList,
          targetLength: vocabulary.sequenceLength,
        );
        final fullRes = await backend.predict(
          fullTensor,
          seqLen: vocabulary.sequenceLength,
          featDim: vocabulary.featureDim,
        );

        var chosenProbs = List<double>.from(fullRes.probabilities);
        var chosenTensor = fullTensor;
        var chosenSliceLen = activeList.length;
        var totalLatency = fullRes.latencyMs;

        if (activeList.length >= mediumWindowSize + 6) {
          final medList = activeList.sublist(activeList.length - mediumWindowSize);
          final medTensor = HolisticFeatureExtractor.resampleSequence(
            medList,
            targetLength: vocabulary.sequenceLength,
          );
          final medRes = await backend.predict(
            medTensor,
            seqLen: vocabulary.sequenceLength,
            featDim: vocabulary.featureDim,
          );
          totalLatency += medRes.latencyMs;
          if (_preferCandidateWindow(chosenProbs, medRes.probabilities)) {
            chosenProbs = List<double>.from(medRes.probabilities);
            chosenTensor = medTensor;
            chosenSliceLen = medList.length;
          }
        }
        if (activeList.length >= fastWindowSize + 4) {
          final fastList = activeList.sublist(activeList.length - fastWindowSize);
          final fastTensor = HolisticFeatureExtractor.resampleSequence(
            fastList,
            targetLength: vocabulary.sequenceLength,
          );
          final fastRes = await backend.predict(
            fastTensor,
            seqLen: vocabulary.sequenceLength,
            featDim: vocabulary.featureDim,
          );
          totalLatency += fastRes.latencyMs;
          if (_preferCandidateWindow(chosenProbs, fastRes.probabilities)) {
            chosenProbs = List<double>.from(fastRes.probabilities);
            chosenTensor = fastTensor;
            chosenSliceLen = fastList.length;
          }
        }

        // Apply user-learned confusion priors (A -> B corrections)
        selfLearningEngine?.applyConfusionPriors(chosenProbs, vocabulary);

        // Dampen non-NINGUNA probabilities when hands are completely still so
        // idle frames cannot spam medium-confidence signs like "Hola".
        if (isLowMotion && chosenProbs.length > vocabulary.noneIndex) {
          for (int i = 0; i < chosenProbs.length; i++) {
            if (i != vocabulary.noneIndex) {
              chosenProbs[i] *= 0.90;
            }
          }
        }

        // Fuse on-device Few-Shot user prototypes (k-NN + centroid)
        String? customLabelEmitted;
        double customSim = 0.0;
        List<double>? liveEmb;
        if (!prototypeStore.isEmpty) {
          liveEmb = PrototypeStore.computeEmbedding(chosenTensor);
          final match = prototypeStore.match(
            liveEmb,
            allowedLabels: _activeLabels,
            baseVocabularyLabels: _baseVocabularyLower,
          );
          if (match != null && match.similarity >= 0.72) {
            final idx = _indexOfLabel(match.label);
            if (idx > 0 && idx < chosenProbs.length) {
              final weight = match.similarity >= 0.80 ? 0.55 : 0.35;
              chosenProbs[idx] =
                  ((1.0 - weight) * chosenProbs[idx] + weight * match.similarity)
                      .clamp(0.0, 1.0);
              _renormalize(chosenProbs);
            } else if (idx < 0 &&
                match.similarity >= 0.82 &&
                match.margin >= 0.05 &&
                frame.timestampMs - _lastCustomEmitMs >= 950) {
              customLabelEmitted = match.label;
              customSim = match.similarity;
              _lastCustomEmitMs = frame.timestampMs;
            }
          }
        }

        if (_practiceTargetLabel != null) {
          final targetIdx = _indexOfLabel(_practiceTargetLabel!);
          double modelTarget = 0.0;
          if (targetIdx > 0 && targetIdx < chosenProbs.length) {
            modelTarget = chosenProbs[targetIdx];
          }
          double protoTarget = 0.0;
          if (!prototypeStore.isEmpty) {
            liveEmb ??= PrototypeStore.computeEmbedding(chosenTensor);
            protoTarget = prototypeStore.similarityFor(_practiceTargetLabel!, liveEmb);
          }
          _lastTargetConfidence = math.max(modelTarget, protoTarget);
        } else {
          _lastTargetConfidence = 0.0;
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
            hasActiveHands: hasInterpolatedOrLiveHands,
          );
          emitted = _lastOutcome.emittedLabel;
        }

        // Snapshot 3D Avatar clip & embedding on emission OR medium-confidence suggestion
        if (emitted != null || _lastOutcome.suggestions.isNotEmpty) {
          liveEmb ??= PrototypeStore.computeEmbedding(chosenTensor);
          final labelForClip = emitted ?? _lastOutcome.suggestions.first.label;
          final rawFrames = _rawWindow.toList(growable: false);
          final sliceStart = math.max(0, rawFrames.length - chosenSliceLen);
          final clip = AvatarClip3D.fromHolisticFrames(
            labelForClip,
            rawFrames.sublist(sliceStart),
            sourceTag: 'Gesto capturado',
          );
          lastCapturedClip = clip;
          lastCapturedEmbedding = liveEmb;
          lastCapturedPredictedLabel = labelForClip;

          // Safe passive auto-learning on very high-confidence detections
          if (emitted != null && selfLearningEngine != null) {
            final top3 = _lastOutcome.top3;
            final secondP = top3.length > 1 ? top3[1].probability : 0.0;
            final margin = _lastOutcome.confidence - secondP;
            autoLearnedVariant = await selfLearningEngine!.maybeAutoLearn(
              label: emitted,
              confidence: _lastOutcome.confidence,
              margin: margin,
              timestampMs: frame.timestampMs,
              embedding: liveEmb,
              capturedClip: clip,
            );
          }
        }

        if (emitted != null) {
          _lastAnyEmitMs = frame.timestampMs;
          _hasUnspokenPhrase = true;
          _flushWindowAfterEmit();
        }
      } finally {
        _inferInFlight = false;
      }
    }

    if (emitted == null && enableFingerspelling) {
      emitted = _detectSteadyFingerspelling(frame);
      if (emitted != null) {
        _lastAnyEmitMs = frame.timestampMs;
        _hasUnspokenPhrase = true;
      }
    }

    return _buildSnapshot(
      frame,
      emitted: emitted,
      phrasePauseDetected: phrasePauseDetected,
      autoLearnedVariant: autoLearnedVariant,
    );
  }

  String? _detectSteadyFingerspelling(HolisticFrame frame) {
    // Live fingerspelling applies to steady single-hand letter holds
    if (frame.hasLeftHand == frame.hasRightHand) {
      _steadyLetter = null;
      _steadyLetterFrames = 0;
      return null;
    }
    if (_lastMotionEnergy > 0.35) {
      _steadyLetterFrames = 0;
      return null;
    }
    final activeHand = frame.hasRightHand ? frame.rightHand : frame.leftHand;
    final letter = FingerspellingEngine.classifyStaticHand(activeHand);
    if (letter == null || letter == '5') {
      _steadyLetter = null;
      _steadyLetterFrames = 0;
      _lastEmittedLetter = null;
      return null;
    }
    if (letter == _steadyLetter) {
      _steadyLetterFrames++;
    } else {
      _steadyLetter = letter;
      _steadyLetterFrames = 1;
    }
    if (_steadyLetterFrames >= 7) {
      final isRepeat = letter == _lastEmittedLetter;
      final minCooldown = isRepeat ? 1200 : 520;
      if (frame.timestampMs - _lastLetterEmitMs >= minCooldown) {
        _lastEmittedLetter = letter;
        _lastLetterEmitMs = frame.timestampMs;
        _steadyLetterFrames = 0;
        return letter;
      }
    }
    return null;
  }

  RecognitionSnapshot _buildSnapshot(
    HolisticFrame frame, {
    required String? emitted,
    bool phrasePauseDetected = false,
    bool autoLearnedVariant = false,
  }) {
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
      targetConfidence: _lastTargetConfidence,
      phrasePauseDetected: phrasePauseDetected,
      autoLearnedVariant: autoLearnedVariant,
    );
  }

  void _flushWindowAfterEmit() {
    // Clear window completely after emitting so the tail of the exact same
    // gesture can NEVER re-trigger a rapid duplicate recognition.
    _window.clear();
    _rawWindow.clear();
  }

  List<Float32List> _trimInactiveLeading(List<Float32List> frames) {
    if (frames.length <= minFramesToInfer) return frames;
    int firstActive = 0;
    for (int i = 0; i < frames.length; i++) {
      final f = frames[i];
      final hasHand = f[HolisticConstants.masksOffset] > 0.1 ||
          f[HolisticConstants.masksOffset + 1] > 0.1;
      if (hasHand) {
        firstActive = math.max(0, i - 1);
        break;
      }
    }
    if (frames.length - firstActive < minFramesToInfer) return frames;
    return frames.sublist(firstActive);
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

  bool _preferCandidateWindow(List<double> currentProbs, List<double> candidateProbs) {
    if (candidateProbs.isEmpty || currentProbs.isEmpty) return false;
    double bestSign(List<double> p) {
      double b = 0.0;
      for (int i = 0; i < p.length; i++) {
        if (i == vocabulary.noneIndex) continue;
        if (_activeLabelsLower != null &&
            _activeLabelsLower!.isNotEmpty &&
            !_activeLabelsLower!.contains(
              vocabulary.labelAt(i).trim().toLowerCase(),
            )) {
          continue;
        }
        if (p[i] > b) b = p[i];
      }
      return b;
    }

    return bestSign(candidateProbs) > bestSign(currentProbs) + 0.04;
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
