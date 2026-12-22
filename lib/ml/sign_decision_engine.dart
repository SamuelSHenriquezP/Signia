import 'dart:math' as math;

import 'sign_vocabulary.dart';

enum RecognizerPhase {
  waiting,
  reading,
  recognized,
}

class ClassScore {
  final int index;
  final String label;
  final double probability;

  const ClassScore({
    required this.index,
    required this.label,
    required this.probability,
  });
}

class DecisionOutcome {
  final RecognizerPhase phase;
  final String? emittedLabel;
  final double confidence;
  final List<ClassScore> top3;

  /// Medium-confidence Top-2 candidates shown as quick tap chips when the model
  /// is close to triggering but below the automatic emission threshold.
  final List<ClassScore> suggestions;

  const DecisionOutcome({
    required this.phase,
    required this.emittedLabel,
    required this.confidence,
    required this.top3,
    this.suggestions = const [],
  });
}

/// Peak-sensitive EMA decision engine with:
/// - Explicit `NINGUNA` background rejection
/// - Optional active vocabulary context masking (dramatically reduces 51-way ambiguity)
/// - Per-class confidence threshold + minimum margin over 2nd best class
/// - Short cooldown enabling smooth consecutive repetition without duplicates
/// - Medium-confidence Top-2 quick suggestions for effortless 1-tap fallback
class SignDecisionEngine {
  final SignVocabulary vocabulary;
  final int smoothingWindowK;
  final double emaAlpha;
  final int cooldownMs;
  final int sameSignRepeatCooldownMs;

  List<double>? _emaProbs;
  Set<String>? _activeLabelsLower;
  int? _lastEmittedIndex;
  int _lastEmitTimestampMs = -100000;
  bool _sawNeutralDipSinceLastEmit = true;
  int _neutralDipFrames = 0;
  int? _streakIndex;
  int _streakCount = 0;

  SignDecisionEngine({
    required this.vocabulary,
    this.smoothingWindowK = 2,
    this.emaAlpha = 0.78,
    this.cooldownMs = 1100,
    this.sameSignRepeatCooldownMs = 3000,
  });

  void setActiveLabels(Set<String>? labels) {
    _activeLabelsLower = labels
        ?.map((e) => e.trim().toLowerCase())
        .where((e) => e.isNotEmpty)
        .toSet();
    _emaProbs = null;
  }

  void reset() {
    _emaProbs = null;
    _lastEmittedIndex = null;
    _lastEmitTimestampMs = -100000;
    _sawNeutralDipSinceLastEmit = true;
    _neutralDipFrames = 0;
    _streakIndex = null;
    _streakCount = 0;
  }

  DecisionOutcome update(
    List<double> probabilities, {
    required int timestampMs,
    required bool hasActiveHands,
  }) {
    if (probabilities.isEmpty || !hasActiveHands) {
      _emaProbs = null;
      _sawNeutralDipSinceLastEmit = true;
      _neutralDipFrames = 4;
      _streakIndex = null;
      _streakCount = 0;
      return const DecisionOutcome(
        phase: RecognizerPhase.waiting,
        emittedLabel: null,
        confidence: 0.0,
        top3: [],
        suggestions: [],
      );
    }

    final masked = _applyContextMask(probabilities);
    final nClasses = masked.length;

    // Peak-sensitive Exponential Moving Average (reacts 2x faster than flat K=4)
    if (_emaProbs == null || _emaProbs!.length != nClasses) {
      _emaProbs = List<double>.from(masked);
    } else {
      final prev = _emaProbs!;
      final alpha = emaAlpha.clamp(0.3, 0.95);
      final oneMinus = 1.0 - alpha;
      for (int i = 0; i < nClasses; i++) {
        prev[i] = alpha * masked[i] + oneMinus * prev[i];
      }
    }

    final smoothed = _emaProbs!;
    final scored = List<ClassScore>.generate(
      nClasses,
      (i) => ClassScore(
        index: i,
        label: vocabulary.labelAt(i),
        probability: smoothed[i],
      ),
    )..sort((a, b) => b.probability.compareTo(a.probability));

    final top3 = scored.take(3).toList(growable: false);
    final best = scored[0];
    final secondProb = scored.length > 1 ? scored[1].probability : 0.0;
    final margin = best.probability - secondProb;

    final isNoneBest = best.index == vocabulary.noneIndex;
    final threshold = vocabulary.thresholdAt(best.index);
    final requiredMargin = vocabulary.minMargin;

    if (isNoneBest || best.probability < threshold * 0.85) {
      _neutralDipFrames++;
      if (_neutralDipFrames >= 4) {
        _sawNeutralDipSinceLastEmit = true;
      }
      _streakIndex = null;
      _streakCount = 0;
    } else {
      _neutralDipFrames = 0;
      if (_streakIndex == best.index) {
        _streakCount++;
      } else {
        _streakIndex = best.index;
        _streakCount = 1;
      }
    }

    final elapsedSinceEmit = timestampMs - _lastEmitTimestampMs;
    final passesStreak =
        best.probability >= 0.56 || _streakCount >= smoothingWindowK;

    if (!isNoneBest &&
        best.probability >= threshold &&
        margin >= requiredMargin &&
        passesStreak) {
      final isSameAsLast = _lastEmittedIndex == best.index;
      final canEmit = isSameAsLast
          ? (_sawNeutralDipSinceLastEmit && elapsedSinceEmit >= cooldownMs) ||
              elapsedSinceEmit >= sameSignRepeatCooldownMs
          : elapsedSinceEmit >= cooldownMs;

      if (canEmit) {
        _lastEmittedIndex = best.index;
        _lastEmitTimestampMs = timestampMs;
        _sawNeutralDipSinceLastEmit = false;
        _neutralDipFrames = 0;
        _emaProbs = null;
        _streakIndex = null;
        _streakCount = 0;
        return DecisionOutcome(
          phase: RecognizerPhase.recognized,
          emittedLabel: best.label,
          confidence: best.probability,
          top3: top3,
          suggestions: const [],
        );
      }

      return DecisionOutcome(
        phase: RecognizerPhase.reading,
        emittedLabel: null,
        confidence: best.probability,
        top3: top3,
        suggestions: const [],
      );
    }

    // Build Top-2 quick suggestions for medium-confidence non-NINGUNA candidates
    final suggestions = scored
        .where((s) =>
            s.index != vocabulary.noneIndex && s.probability >= 0.22)
        .take(2)
        .toList(growable: false);

    return DecisionOutcome(
      phase: isNoneBest ? RecognizerPhase.waiting : RecognizerPhase.reading,
      emittedLabel: null,
      confidence: isNoneBest ? 0.0 : best.probability,
      top3: top3,
      suggestions: suggestions,
    );
  }

  List<double> _applyContextMask(List<double> raw) {
    final active = _activeLabelsLower;
    if (active == null || active.isEmpty) return raw;

    final out = List<double>.filled(raw.length, 0.0);
    double sum = 0.0;
    for (int i = 0; i < raw.length; i++) {
      final isNone = i == vocabulary.noneIndex;
      if (isNone ||
          active.contains(vocabulary.labelAt(i).trim().toLowerCase())) {
        final v = math.max(0.0, raw[i]);
        out[i] = v;
        sum += v;
      }
    }
    if (sum <= 1e-8) return raw;
    final inv = 1.0 / sum;
    for (int i = 0; i < out.length; i++) {
      out[i] *= inv;
    }
    return out;
  }
}
