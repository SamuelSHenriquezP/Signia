import 'dart:collection';
import 'dart:math' as math;
import 'dart:typed_data';

import '../camera/holistic_frame.dart';
import '../features/holistic_constants.dart';
import '../features/holistic_feature_extractor.dart';
import 'avatar_pose_3d.dart';
import 'fingerspelling_engine.dart';
import 'open_palm_wave.dart';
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
  /// Recent relative displacement. Negative means toward the camera.
  final double leftReach;
  final double rightReach;

  /// Direct confidence score for [RealtimeSignRecognizer.practiceTargetLabel]
  /// when running in interactive Practice Mode (0.0 otherwise).
  final double targetConfidence;

  /// True once after a natural signing pause following one or more recognized
  /// signs, allowing the translator to auto-speak the complete composed phrase.
  final bool phrasePauseDetected;

  /// True if the engine passively auto-learned a new variant on this frame.
  final bool autoLearnedVariant;

  /// True once when a clear moving gesture ended without recognition so the UI
  /// can ask the user what sign it was and learn it immediately.
  final bool unrecognizedGestureDetected;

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
    this.leftReach = 0.0,
    this.rightReach = 0.0,
    this.targetConfidence = 0.0,
    this.phrasePauseDetected = false,
    this.autoLearnedVariant = false,
    this.unrecognizedGestureDetected = false,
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
  int _windowPass = 0;
  int _idleFramesWithoutHands = 0;
  bool _inferInFlight = false;
  double _lastLatencyMs = 0.0;
  double _lastMotionEnergy = 0.0;
  double _leftReach = 0, _rightReach = 0;
  double _lastTargetConfidence = 0.0;
  int _lastCustomEmitMs = -100000;
  int _lastAnyEmitMs = -100000;
  bool _hasUnspokenPhrase = false;
  String? _steadyLetter;
  int _steadyLetterFrames = 0;
  String? _lastEmittedLetter;
  int _lastLetterEmitMs = -100000;

  /// Most recent captured 3D clip, raw camera frames & embedding for instant confirmation/learning.
  AvatarClip3D? lastCapturedClip;
  List<HolisticFrame>? lastCapturedRawFrames;
  List<double>? lastCapturedEmbedding;
  String? lastCapturedPredictedLabel;

  /// Most recent unrecognized moving gesture so the AI can ask the user what it meant.
  AvatarClip3D? lastUnrecognizedClip;
  List<HolisticFrame>? lastUnrecognizedRawFrames;
  List<double>? lastUnrecognizedEmbedding;
  double _peakGestureMotion = 0.0;
  bool _emittedDuringCurrentGesture = false;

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
    this.fastWindowSize = 14,
    this.mediumWindowSize = 26,
    this.minFramesToInfer = 6,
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
    _windowPass = 0;
    _idleFramesWithoutHands = 0;
    _lastIngested = null;
    _lastMotionEnergy = 0.0;
    _peakGestureMotion = 0.0;
    _emittedDuringCurrentGesture = false;
    _leftReach = _rightReach = 0;
    _lastTargetConfidence = 0.0;
    _hasUnspokenPhrase = false;
    _lastAnyEmitMs = _lastCustomEmitMs = _lastLetterEmitMs = -100000;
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

  /// Synchronously ingests a camera frame into the feature extractor and sliding
  /// window without running neural inference (used while an async TFLite call is
  /// already in flight so zero trajectory frames are ever dropped).
  void ingestFrame(HolisticFrame frame) {
    _lastIngested = _ingestOnly(frame);
  }

  ({
    Float32List feat,
    bool hasHands,
    bool phrasePauseDetected,
    bool unrecognizedGestureDetected,
  })? _lastIngested;

  ({
    Float32List feat,
    bool hasHands,
    bool phrasePauseDetected,
    bool unrecognizedGestureDetected,
  }) _ingestOnly(
    HolisticFrame frame,
  ) {
    if (_frameTimestamps.isNotEmpty &&
        frame.timestampMs - _frameTimestamps.last > 650) {
      _window.clear();
      _rawWindow.clear();
      _extractor.reset();
      _decisionEngine.update(
        const [],
        timestampMs: frame.timestampMs,
        hasActiveHands: false,
      );
    }
    final elapsed = _frameTimestamps.isEmpty
        ? 0.0
        : (frame.timestampMs - _frameTimestamps.last) / 1000;
    _trackFps(frame.timestampMs);

    final feat = _extractor.extract(frame);
    // Short leaky integral avoids flickering on single-frame depth noise.
    double reach(double previous, bool visible, int offset) {
      if (!visible || elapsed <= 0 || elapsed > 0.35) return 0;
      final step = feat[HolisticConstants.dynamicsOffset + offset] * elapsed;
      return (previous * math.exp(-elapsed / 0.22) + step).clamp(-0.45, 0.45);
    }
    _leftReach = reach(_leftReach, frame.hasLeftHand, 2);
    _rightReach = reach(_rightReach, frame.hasRightHand, 5);
    bool phrasePauseDetected = false;
    bool unrecognizedGestureDetected = false;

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
      // Right before clearing the window, capture a clear unrecognized gesture
      // so the AI can ask the user "¿Qué seña hiciste?" and learn it live.
      if (_idleFramesWithoutHands == 4 &&
          !_emittedDuringCurrentGesture &&
          _window.length >= 10 &&
          _peakGestureMotion >= 0.45 &&
          _lastOutcome.suggestions.isEmpty) {
        final tensor = HolisticFeatureExtractor.resampleSequence(
          _window.toList(growable: false),
          targetLength: vocabulary.sequenceLength,
        );
        final rawCopy = _rawWindow.toList(growable: false);
        lastUnrecognizedRawFrames = rawCopy;
        lastUnrecognizedEmbedding = PrototypeStore.computeEmbedding(tensor);
        lastUnrecognizedClip = AvatarClip3D.fromHolisticFrames(
          'Seña nueva',
          rawCopy,
          sourceTag: 'Gesto sin reconocer',
        );
        unrecognizedGestureDetected = true;
      }
      // 3 gap-fill frames + 5 post-gap frames = 8 total raw no-hand frames
      if (_idleFramesWithoutHands >= 5) {
        if (_window.isNotEmpty) {
          _window.clear();
          _rawWindow.clear();
        }
        _peakGestureMotion = 0.0;
        _emittedDuringCurrentGesture = false;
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
      return (
        feat: feat,
        hasHands: false,
        phrasePauseDetected: phrasePauseDetected,
        unrecognizedGestureDetected: unrecognizedGestureDetected,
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
    if (_lastMotionEnergy > _peakGestureMotion) {
      _peakGestureMotion = _lastMotionEnergy;
    }

    // Also detect phrase pause if user holds hands still after finishing signs
    if (_hasUnspokenPhrase &&
        _lastMotionEnergy < 0.25 &&
        frame.timestampMs - _lastAnyEmitMs >= phrasePauseMs) {
      phrasePauseDetected = true;
      _hasUnspokenPhrase = false;
    }

    _framesSinceLastInfer++;
    return (
      feat: feat,
      hasHands: true,
      phrasePauseDetected: phrasePauseDetected,
      unrecognizedGestureDetected: false,
    );
  }

  Future<RecognitionSnapshot> processFrame(
    HolisticFrame frame, {
    bool alreadyIngested = false,
  }) async {
    final ingested = alreadyIngested && _lastIngested != null
        ? _lastIngested!
        : _ingestOnly(frame);
    _lastIngested = null;
    bool phrasePauseDetected = ingested.phrasePauseDetected;
    bool unrecognizedGestureDetected = ingested.unrecognizedGestureDetected;
    bool autoLearnedVariant = false;
    if (!ingested.hasHands) {
      return _buildSnapshot(
        frame,
        emitted: null,
        phrasePauseDetected: phrasePauseDetected,
        unrecognizedGestureDetected: unrecognizedGestureDetected,
      );
    }

    final hasInterpolatedOrLiveHands = true;
    String? emitted;

    final hola = _indexOfLabel('Hola');
    final canCheckWave = hola >= 0 && frame.hasAnyHand &&
        (_activeLabelsLower?.isNotEmpty != true ||
            _activeLabelsLower!.contains('hola'));
    final earlyWave = canCheckWave && _window.length >= 4 &&
        _window.length < minFramesToInfer && frame.outline != null
        ? openPalmWaveScore(_rawWindow.toList(growable: false))
        : 0.0;
    final modelClasses =
        backend is AndroidTfliteBackend ? (backend as AndroidTfliteBackend).numClasses : null;
    final classesMatch = modelClasses == null ||
        modelClasses == vocabulary.entries.length;
    if (backend.isLoaded &&
        classesMatch &&
        !_inferInFlight &&
        (_window.length >= minFramesToInfer || earlyWave > 0) &&
        _framesSinceLastInfer >= inferStride) {
      _framesSinceLastInfer = 0;
      _inferInFlight = true;
      try {
        // Rotate window lengths across updates while keeping each scale's EMA
        // and streak isolated inside SignDecisionEngine (so short/medium/long
        // windows never corrupt one another).
        final activeList = _window.toList(growable: false);
        final length = activeList.length;
        int chosenSliceLen = length;
        int scaleKey = 0;
        if (length >= fastWindowSize + 4) {
          final pass = _windowPass++ % 3;
          if (pass == 1) {
            chosenSliceLen = fastWindowSize;
            scaleKey = 1;
          } else if (pass == 2 && length >= mediumWindowSize + 6) {
            chosenSliceLen = mediumWindowSize;
            scaleKey = 2;
          }
        }
        final chosenTensor = HolisticFeatureExtractor.resampleSequence(
          activeList.sublist(length - chosenSliceLen),
          targetLength: vocabulary.sequenceLength,
        );
        late final List<double> chosenProbs;
        double totalLatency = _lastLatencyMs;
        if (earlyWave > 0 && length < minFramesToInfer) {
          // Do not let a noisy 4-frame stretched TFLite call override a clean
          // temple-anchored close-up wave before minFramesToInfer is reached.
          chosenProbs = List<double>.filled(vocabulary.entries.length, 0.0);
          chosenProbs[vocabulary.noneIndex] = 1.0;
        } else {
          final result = await backend.predict(
            chosenTensor,
            seqLen: vocabulary.sequenceLength,
            featDim: vocabulary.featureDim,
          );
          chosenProbs = List<double>.from(result.probabilities);
          totalLatency = result.latencyMs;
        }

        // Apply user-learned confusion priors (A -> B corrections)
        selfLearningEngine?.applyConfusionPriors(chosenProbs, vocabulary);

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
              // Proportional fusion so user-taught repetitions immediately
              // improve recognition on the very next attempt (not only at >=0.93).
              final activeMotion = _lastMotionEnergy > 0.20 || _peakGestureMotion > 0.25;
              final double weight;
              if (match.similarity >= 0.90 && match.margin >= 0.05 && activeMotion) {
                weight = 0.72;
              } else if (match.similarity >= 0.84 && match.margin >= 0.04 && activeMotion) {
                weight = 0.58;
              } else if (match.similarity >= 0.76 && match.margin >= 0.03) {
                weight = 0.36;
              } else {
                weight = 0.22;
              }
              for (int i = 0; i < chosenProbs.length; i++) {
                chosenProbs[i] *= 1 - weight;
              }
              chosenProbs[idx] += weight * match.similarity;
              _renormalize(chosenProbs);
            } else if (idx < 0 &&
                match.similarity >= 0.80 &&
                match.margin >= 0.04 &&
                frame.timestampMs - _lastCustomEmitMs >= 950) {
              customLabelEmitted = match.label;
              customSim = match.similarity;
              _lastCustomEmitMs = frame.timestampMs;
            }
          }
        }

        // Full-body training clips often include a resting second hand.
        // Only back up a rejected window, never override another confident
        // sign or feed a rule-based match to passive learning.
        final rejected = customLabelEmitted == null &&
            (chosenProbs[vocabulary.noneIndex] >= 0.5 ||
                !chosenProbs.any((p) => p >= 0.45));
        final checkWave = rejected && canCheckWave && hola < chosenProbs.length;
        final waveScore = !checkWave
            ? 0.0
            : earlyWave > 0
                ? earlyWave
                : openPalmWaveScore(_rawWindow.toList(growable: false));
        final hasReliableShoulders = frame.hasPose &&
            frame.pose[11].visibility >= 0.42 &&
            frame.pose[12].visibility >= 0.42 &&
            frame.pose[11].x > 0.01 &&
            frame.pose[11].x < 0.99 &&
            frame.pose[12].x > 0.01 &&
            frame.pose[12].x < 0.99 &&
            frame.pose[11].y > 0.05 &&
            frame.pose[11].y < 0.98 &&
            frame.pose[12].y > 0.05 &&
            frame.pose[12].y < 0.98;
        final partialView = !hasReliableShoulders;
        final activeIndices = (_activeLabelsLower != null &&
                _activeLabelsLower!.isNotEmpty)
            ? vocabulary.entries
                .where((e) =>
                    e.index != vocabulary.noneIndex &&
                    _activeLabelsLower!.contains(e.name.trim().toLowerCase()))
                .map((e) => e.index)
                .toSet()
            : null;
        final hands = rejected && waveScore == 0 && partialView
            ? vocabulary.handMotion?.match(
                _rawWindow.toList(growable: false),
                allowedIndices: activeIndices,
              )
            : null;
        final candidate = hands?.index ?? hola;
        final evidence = hands?.weight ?? waveScore;
        ClassScore? handSuggestion;
        if (evidence > 0 && candidate >= 0 && candidate < chosenProbs.length &&
            (_activeLabelsLower?.isNotEmpty != true ||
                _activeLabelsLower!.contains(vocabulary.labelAt(candidate).toLowerCase()))) {
          if (hands != null && evidence < 0.5) {
            // Keep uncertain matches out of the probability smoother and TTS.
            handSuggestion = ClassScore(
              index: candidate,
              label: vocabulary.labelAt(candidate),
              probability: evidence,
            );
          } else {
            // Guarantee a verified fallback clears both class threshold and
            // minMargin against NINGUNA without getting stuck in a dead-zone.
            final effective = evidence >= 0.50
                ? evidence.clamp(0.60, 0.92)
                : evidence;
            for (int i = 0; i < chosenProbs.length; i++) {
              chosenProbs[i] *= 1 - effective;
            }
            chosenProbs[candidate] += effective;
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
            scaleKey: scaleKey,
          );
          emitted = _lastOutcome.emittedLabel;
          if (emitted == null && handSuggestion != null &&
              _lastOutcome.suggestions.isEmpty) {
            _lastOutcome = DecisionOutcome(
              phase: RecognizerPhase.reading,
              emittedLabel: null,
              confidence: 0,
              top3: _lastOutcome.top3,
              suggestions: [handSuggestion],
            );
          }
        }

        // Snapshot 3D Avatar clip & embedding on emission OR medium-confidence suggestion
        if (emitted != null || _lastOutcome.suggestions.isNotEmpty) {
          liveEmb ??= PrototypeStore.computeEmbedding(chosenTensor);
          final labelForClip = emitted ?? _lastOutcome.suggestions.first.label;
          final rawFrames = _rawWindow.toList(growable: false);
          final sliceStart = math.max(0, rawFrames.length - chosenSliceLen);
          final slicedRaw = rawFrames.sublist(sliceStart);
          final clip = AvatarClip3D.fromHolisticFrames(
            labelForClip,
            slicedRaw,
            sourceTag: 'Gesto capturado',
          );
          lastCapturedClip = clip;
          lastCapturedRawFrames = slicedRaw;
          lastCapturedEmbedding = liveEmb;
          lastCapturedPredictedLabel = labelForClip;

          // Safe passive auto-learning on very high-confidence detections
          if (emitted != null && !rejected && selfLearningEngine != null) {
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
          _emittedDuringCurrentGesture = true;
          markPhrasePending(frame.timestampMs);
          _flushWindowAfterEmit();
        }
      } finally {
        _inferInFlight = false;
      }
    }

    if (emitted == null && enableFingerspelling) {
      emitted = _detectSteadyFingerspelling(frame);
      if (emitted != null) {
        lastCapturedClip = null;
        lastCapturedEmbedding = null;
        lastCapturedPredictedLabel = null;
        markPhrasePending(frame.timestampMs);
      }
    }

    return _buildSnapshot(
      frame,
      emitted: emitted,
      phrasePauseDetected: phrasePauseDetected,
      autoLearnedVariant: autoLearnedVariant,
      unrecognizedGestureDetected: unrecognizedGestureDetected,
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
    bool unrecognizedGestureDetected = false,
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
      leftReach: _leftReach,
      rightReach: _rightReach,
      targetConfidence: _lastTargetConfidence,
      phrasePauseDetected: phrasePauseDetected,
      autoLearnedVariant: autoLearnedVariant,
      unrecognizedGestureDetected: unrecognizedGestureDetected,
    );
  }

  /// Manual selections and corrections also need the next natural pause.
  void markPhrasePending(int timestampMs) {
    _lastAnyEmitMs = timestampMs;
    _hasUnspokenPhrase = true;
  }

  void _flushWindowAfterEmit() {
    // Clear window completely after emitting so the tail of the exact same
    // gesture can NEVER re-trigger a rapid duplicate recognition.
    _window.clear();
    _rawWindow.clear();
    _peakGestureMotion = 0.0;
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
