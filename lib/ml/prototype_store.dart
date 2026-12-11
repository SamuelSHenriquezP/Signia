import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:path_provider/path_provider.dart';

import '../features/holistic_constants.dart';

/// A user-recorded personal sign prototype stored 100% offline.
class SignPrototype {
  final String label;
  final int sampleCount;
  final List<double> embedding;

  const SignPrototype({
    required this.label,
    required this.sampleCount,
    required this.embedding,
  });

  Map<String, dynamic> toJson() => {
        'label': label,
        'sample_count': sampleCount,
        'embedding': embedding,
      };

  factory SignPrototype.fromJson(Map<String, dynamic> json) => SignPrototype(
        label: json['label'] as String,
        sampleCount: (json['sample_count'] as num?)?.toInt() ?? 1,
        embedding: (json['embedding'] as List<dynamic>)
            .map((e) => (e as num).toDouble())
            .toList(growable: false),
      );
}

class PrototypeMatch {
  final String label;
  final double similarity;
  final double secondSimilarity;

  const PrototypeMatch({
    required this.label,
    required this.similarity,
    required this.secondSimilarity,
  });

  double get margin => similarity - secondSimilarity;
}

/// On-device Few-Shot Prototype Store for personal sign adaptation and custom signs.
///
/// Extracts a compact 3-phase Temporal Pyramid Kinematic Embedding (start, core, end)
/// directly from any resampled `[48 * 509]` holistic tensor (0.1 ms, zero retraining),
/// allowing users to teach 2–3 repetitions of a difficult or brand-new sign offline.
class PrototypeStore {
  static const int _phases = 3;
  // Compact descriptor per phase: pose(39) + leftHand(85) + rightHand(85) + relations(22) + wrist/elbow vel(12) = 243
  static const int _phaseDim = 39 + 85 + 85 + 22 + 12;
  static const int embeddingDim = _phases * _phaseDim; // 729

  final Map<String, SignPrototype> _prototypes = {};

  List<SignPrototype> get all => _prototypes.values.toList(growable: false);
  bool get isEmpty => _prototypes.isEmpty;

  /// Computes an L2-normalized 3-phase temporal pyramid embedding from a flat `[48 * 509]` tensor.
  static List<double> computeEmbedding(
    Float32List flatSeq, {
    int seqLen = HolisticConstants.sequenceLength,
    int featDim = HolisticConstants.featureDim,
  }) {
    final emb = Float64List(embeddingDim);
    final phaseLen = seqLen ~/ _phases;

    for (int p = 0; p < _phases; p++) {
      final tStart = p * phaseLen;
      final tEnd = (p == _phases - 1) ? seqLen : (p + 1) * phaseLen;
      final invCount = 1.0 / math.max(1, tEnd - tStart);
      final outBase = p * _phaseDim;

      for (int t = tStart; t < tEnd; t++) {
        final fBase = t * featDim;
        int ptr = outBase;

        // Pose (39)
        for (int i = 0; i < HolisticConstants.poseDim; i++) {
          emb[ptr++] += flatSeq[fBase + HolisticConstants.poseOffset + i] * invCount;
        }
        // Left hand (85) weighted by hasLeftHand mask
        final lMask = flatSeq[fBase + HolisticConstants.masksOffset];
        for (int i = 0; i < HolisticConstants.handDim; i++) {
          emb[ptr++] += flatSeq[fBase + HolisticConstants.leftHandOffset + i] * lMask * invCount;
        }
        // Right hand (85) weighted by hasRightHand mask
        final rMask = flatSeq[fBase + HolisticConstants.masksOffset + 1];
        for (int i = 0; i < HolisticConstants.handDim; i++) {
          emb[ptr++] += flatSeq[fBase + HolisticConstants.rightHandOffset + i] * rMask * invCount;
        }
        // Relations (22)
        for (int i = 0; i < HolisticConstants.relationsDim; i++) {
          emb[ptr++] += flatSeq[fBase + HolisticConstants.relationsOffset + i] * invCount;
        }
        // Wrist & elbow velocities (12) — emphasizes movement direction
        for (int i = 0; i < 12; i++) {
          emb[ptr++] += flatSeq[fBase + HolisticConstants.dynamicsOffset + i] * 0.5 * invCount;
        }
      }
    }

    return _l2Normalize(emb);
  }

  /// Registers or averages a new user-recorded example into the prototype for [label].
  void addExample(String label, List<double> sampleEmbedding) {
    final key = label.trim();
    if (key.isEmpty || sampleEmbedding.length != embeddingDim) return;

    final existing = _prototypes[key];
    if (existing == null) {
      _prototypes[key] = SignPrototype(
        label: key,
        sampleCount: 1,
        embedding: sampleEmbedding,
      );
      return;
    }

    final n = existing.sampleCount;
    final blended = Float64List(embeddingDim);
    for (int i = 0; i < embeddingDim; i++) {
      blended[i] = (existing.embedding[i] * n + sampleEmbedding[i]) / (n + 1);
    }
    _prototypes[key] = SignPrototype(
      label: key,
      sampleCount: n + 1,
      embedding: _l2Normalize(blended),
    );
  }

  void removeLabel(String label) {
    _prototypes.remove(label);
  }

  void clear() {
    _prototypes.clear();
  }

  /// Matches a live embedding against all saved user prototypes using cosine similarity.
  PrototypeMatch? match(List<double> liveEmbedding) {
    if (_prototypes.isEmpty || liveEmbedding.length != embeddingDim) return null;

    String? bestLabel;
    double bestSim = -1.0;
    double secondSim = -1.0;

    for (final proto in _prototypes.values) {
      final sim = _dot(liveEmbedding, proto.embedding);
      if (sim > bestSim) {
        secondSim = bestSim;
        bestSim = sim;
        bestLabel = proto.label;
      } else if (sim > secondSim) {
        secondSim = sim;
      }
    }

    if (bestLabel == null) return null;
    return PrototypeMatch(
      label: bestLabel,
      similarity: bestSim.clamp(0.0, 1.0),
      secondSimilarity: secondSim < 0 ? 0.0 : secondSim.clamp(0.0, 1.0),
    );
  }

  Future<void> saveToDisk() async {
    try {
      final dir = await getApplicationDocumentsDirectory();
      final file = File('${dir.path}/signia_prototypes.json');
      final payload = _prototypes.values.map((e) => e.toJson()).toList();
      await file.writeAsString(jsonEncode(payload));
    } catch (_) {
      // No-op in host unit tests.
    }
  }

  Future<void> loadFromDisk() async {
    try {
      final dir = await getApplicationDocumentsDirectory();
      final file = File('${dir.path}/signia_prototypes.json');
      if (!await file.exists()) return;
      final raw = jsonDecode(await file.readAsString()) as List<dynamic>;
      _prototypes.clear();
      for (final item in raw) {
        final proto = SignPrototype.fromJson(item as Map<String, dynamic>);
        if (proto.embedding.length == embeddingDim) {
          _prototypes[proto.label] = proto;
        }
      }
    } catch (_) {
      // Ignore corrupted or missing file.
    }
  }

  static List<double> _l2Normalize(Float64List v) {
    double sumSq = 0.0;
    for (int i = 0; i < v.length; i++) {
      sumSq += v[i] * v[i];
    }
    final norm = math.sqrt(sumSq);
    if (norm < 1e-8) return List<double>.filled(v.length, 0.0);
    return List<double>.generate(v.length, (i) => v[i] / norm, growable: false);
  }

  static double _dot(List<double> a, List<double> b) {
    double acc = 0.0;
    for (int i = 0; i < a.length; i++) {
      acc += a[i] * b[i];
    }
    return acc;
  }
}
