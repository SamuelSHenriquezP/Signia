import 'dart:collection';
import 'dart:math' as math;

import '../camera/holistic_frame.dart';
import 'avatar_pose_3d.dart';

/// Grammatical Non-Manual Marker (RNM) detected from facial expression & head motion.
enum RnmCue {
  neutral,
  question,
  negation,
  affirmation,
}

/// Real-time RNM detector analyzing head yaw/pitch oscillation and eyebrow cues
/// from [HolisticFrame] streams so LSC grammar (negation, questions, affirmation)
/// is reflected naturally in the Spanish translation.
class RnmGrammarDetector {
  final int windowFrames;
  final ListQueue<double> _yawHistory = ListQueue<double>();
  final ListQueue<double> _pitchHistory = ListQueue<double>();
  final ListQueue<double> _browHistory = ListQueue<double>();
  final ListQueue<double> _smileHistory = ListQueue<double>();

  RnmCue _currentCue = RnmCue.neutral;

  RnmGrammarDetector({this.windowFrames = 18});

  RnmCue get currentCue => _currentCue;

  void reset() {
    _yawHistory.clear();
    _pitchHistory.clear();
    _browHistory.clear();
    _smileHistory.clear();
    _currentCue = RnmCue.neutral;
  }

  /// Updates RNM state from a live [HolisticFrame] and returns the active [RnmCue].
  RnmCue updateFromFrame(HolisticFrame frame, {AvatarPose3D? pose}) {
    if (!frame.hasFace) {
      _currentCue = RnmCue.neutral;
      return _currentCue;
    }
    pose ??= AvatarPose3D.fromHolisticFrame(frame);
    return updateFromAngles(
      headYaw: pose.headYaw,
      headPitch: pose.headPitch,
      browRaise: pose.browRaise,
      smile: pose.smile,
    );
  }

  /// Direct angle update (also handy for unit testing & 3D Avatar evaluation).
  RnmCue updateFromAngles({
    required double headYaw,
    required double headPitch,
    required double browRaise,
    double smile = 0.0,
  }) {
    _push(_yawHistory, headYaw);
    _push(_pitchHistory, headPitch);
    _push(_browHistory, browRaise);
    _push(_smileHistory, smile);

    if (_yawHistory.length < 6) {
      _currentCue = RnmCue.neutral;
      return _currentCue;
    }

    // 1. Head shake (Negation): >= 2 directional reversals in yaw with meaningful span
    if (_detectOscillation(_yawHistory, minSpan: 0.14, minReversals: 2)) {
      _currentCue = RnmCue.negation;
      return _currentCue;
    }

    // 2. Sustained interrogative brow RNM:
    // - Furrowed brows (avgBrow <= -0.38): LSC WH-questions (¿Qué?, ¿Dónde?, ¿Por qué?)
    // - Strongly raised brows without joyful smile (avgBrow >= 0.48 && avgSmile < 0.45):
    //   LSC Yes/No polar questions, avoiding false question marks on happy greetings!
    final recentBrows = _browHistory.toList(growable: false);
    final recentSmiles = _smileHistory.toList(growable: false);
    final tailStart = math.max(0, recentBrows.length - 6);
    double sumSignedBrow = 0.0;
    double sumSmile = 0.0;
    for (int i = tailStart; i < recentBrows.length; i++) {
      sumSignedBrow += recentBrows[i];
      sumSmile += recentSmiles[i];
    }
    final denom = math.max(1, recentBrows.length - tailStart);
    final avgSignedBrow = sumSignedBrow / denom;
    final avgSmile = sumSmile / denom;
    if (avgSignedBrow <= -0.38 ||
        (avgSignedBrow >= 0.48 && avgSmile < 0.45)) {
      _currentCue = RnmCue.question;
      return _currentCue;
    }

    // 3. Head nod (Affirmation)
    if (_detectOscillation(_pitchHistory, minSpan: 0.14, minReversals: 2)) {
      _currentCue = RnmCue.affirmation;
      return _currentCue;
    }

    _currentCue = RnmCue.neutral;
    return _currentCue;
  }

  void _push(ListQueue<double> q, double v) {
    q.addLast(v);
    while (q.length > windowFrames) {
      q.removeFirst();
    }
  }

  bool _detectOscillation(
    ListQueue<double> series, {
    required double minSpan,
    required int minReversals,
  }) {
    final list = series.toList(growable: false);
    double minV = list.first;
    double maxV = list.first;
    for (final v in list) {
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
    if (maxV - minV < minSpan) return false;

    int reversals = 0;
    int lastDir = 0;
    for (int i = 1; i < list.length; i++) {
      final d = list[i] - list[i - 1];
      if (d.abs() < 0.025) continue;
      final dir = d > 0 ? 1 : -1;
      if (lastDir != 0 && dir != lastDir) {
        reversals++;
      }
      lastDir = dir;
    }
    return reversals >= minReversals;
  }
}
