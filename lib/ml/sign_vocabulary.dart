import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/services.dart';

import 'sign_guides_catalog.dart';
import 'hand_motion_matcher.dart';

class SignLabelEntry {
  final int index;
  final String name;
  final double threshold;

  const SignLabelEntry({
    required this.index,
    required this.name,
    required this.threshold,
  });

  factory SignLabelEntry.fromJson(Map<String, dynamic> json) => SignLabelEntry(
        index: (json['index'] as num).toInt(),
        name: json['name'] as String,
        threshold: (json['threshold'] as num?)?.toDouble() ?? 0.68,
      );
}

class SignGuideInfo {
  final String name;
  final String category;
  final String description;
  final String nonManualCue;
  final String tip;
  final int difficulty;

  const SignGuideInfo({
    required this.name,
    required this.category,
    required this.description,
    required this.nonManualCue,
    this.tip = '',
    this.difficulty = 1,
  });
}

class SignVocabulary {
  final int version;
  final int sequenceLength;
  final int featureDim;
  final int noneIndex;
  final double defaultThreshold;
  final double minMargin;
  final bool useFaceFeatures;
  final List<SignLabelEntry> entries;
  final HandMotionMatcher? handMotion;

  const SignVocabulary({
    required this.version,
    required this.sequenceLength,
    required this.featureDim,
    required this.noneIndex,
    required this.defaultThreshold,
    required this.minMargin,
    this.useFaceFeatures = false,
    required this.entries,
    this.handMotion,
  });

  List<SignLabelEntry> get signEntries =>
      entries.where((e) => e.index != noneIndex).toList(growable: false);

  String labelAt(int index) =>
      (index >= 0 && index < entries.length) ? entries[index].name : 'NINGUNA';

  double thresholdAt(int index) =>
      (index >= 0 && index < entries.length)
          ? entries[index].threshold
          : defaultThreshold;

  factory SignVocabulary.fromJson(Map<String, dynamic> json, {HandMotionMatcher? handMotion}) {
    final rawLabels = (json['labels'] as List<dynamic>? ?? const []);
    return SignVocabulary(
      handMotion: handMotion,
      version: (json['version'] as num?)?.toInt() ?? 1,
      sequenceLength: (json['sequence_length'] as num?)?.toInt() ?? 48,
      featureDim: (json['feature_dim'] as num?)?.toInt() ?? 509,
      noneIndex: (json['none_index'] as num?)?.toInt() ?? 0,
      defaultThreshold: (json['default_threshold'] as num?)?.toDouble() ?? 0.50,
      minMargin: (json['min_margin'] as num?)?.toDouble() ?? 0.12,
      useFaceFeatures: (json['use_face_features'] as bool?) ?? false,
      entries: rawLabels
          .map((e) => SignLabelEntry.fromJson(e as Map<String, dynamic>))
          .toList(growable: false),
    );
  }

  static Future<SignVocabulary> loadFromAssets([
    String path = 'assets/ml/labels.json',
  ]) async {
    final text = await rootBundle.loadString(path);
    final json = jsonDecode(text) as Map<String, dynamic>;
    HandMotionMatcher? matcher;
    if (path == 'assets/ml/labels.json') {
      try {
        final data = await rootBundle.load('assets/ml/hand_motion.bin');
        matcher = HandMotionMatcher(Float32List.view(
            data.buffer, data.offsetInBytes, data.lengthInBytes ~/ 4));
      } catch (_) {
        // A missing optional reference set must not disable the main model.
        matcher = null;
      }
    }
    return SignVocabulary.fromJson(json, handMotion: matcher);
  }

  static const SignVocabulary fallbackDefault = SignVocabulary(
    version: 1,
    sequenceLength: 48,
    featureDim: 509,
    noneIndex: 0,
    defaultThreshold: 0.68,
    minMargin: 0.18,
    entries: [
      SignLabelEntry(index: 0, name: 'NINGUNA', threshold: 0.50),
      SignLabelEntry(index: 1, name: 'Ayuda', threshold: 0.68),
      SignLabelEntry(index: 2, name: 'Buenos días', threshold: 0.68),
      SignLabelEntry(index: 3, name: 'Gracias', threshold: 0.68),
      SignLabelEntry(index: 4, name: 'Hambre', threshold: 0.68),
      SignLabelEntry(index: 5, name: 'Por favor', threshold: 0.68),
    ],
  );

  /// Complete built-in LSC execution guides for all 53 vocabulary signs.
  static Map<String, SignGuideInfo> get guides => SignGuidesCatalog.guides;

  static SignGuideInfo guideFor(String label) =>
      SignGuidesCatalog.guideFor(label);
}
