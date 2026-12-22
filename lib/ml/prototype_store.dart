import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:path_provider/path_provider.dart';

import '../features/holistic_constants.dart';

/// A user-recorded personal sign prototype stored 100% offline.
///
/// Stores both the L2-normalized centroid [embedding] and up to [maxSamplesPerLabel]
/// individual L2-normalized exemplar embeddings for multi-sample k-NN matching,
/// preserving natural user variations without over-smoothing them.
class SignPrototype {
  static const int maxSamplesPerLabel = 14;

  final String label;
  final int sampleCount;
  final List<double> embedding;
  final List<List<double>> samples;

  const SignPrototype({
    required this.label,
    required this.sampleCount,
    required this.embedding,
    this.samples = const [],
  });

  Map<String, dynamic> toJson() => {
        'label': label,
        'sample_count': sampleCount,
        'embedding': embedding,
        if (samples.isNotEmpty) 'samples': samples,
      };

  factory SignPrototype.fromJson(Map<String, dynamic> json) {
    final centroid = (json['embedding'] as List<dynamic>)
        .map((e) => (e as num).toDouble())
        .toList(growable: false);
    final rawSamples = json['samples'] as List<dynamic>?;
    final parsedSamples = rawSamples != null
        ? rawSamples
            .map(
              (s) => (s as List<dynamic>)
                  .map((e) => (e as num).toDouble())
                  .toList(growable: false),
            )
            .where((s) => s.length == centroid.length)
            .toList(growable: false)
        : <List<double>>[centroid];
    return SignPrototype(
      label: json['label'] as String,
      sampleCount: (json['sample_count'] as num?)?.toInt() ?? parsedSamples.length,
      embedding: centroid,
      samples: parsedSamples.isEmpty ? [centroid] : parsedSamples,
    );
  }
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
  Future<void> _saveChain = Future<void>.value();

  static String _normKey(String label) => label.trim().toLowerCase();

  List<SignPrototype> get all => _prototypes.values.toList(growable: false);
  bool get isEmpty => _prototypes.isEmpty;

  SignPrototype? getByLabel(String label) {
    final norm = _normKey(label);
    if (norm.isEmpty) return null;
    return _prototypes[norm];
  }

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

  /// Registers a new user-recorded example into the prototype for [label].
  void addExample(String label, List<double> sampleEmbedding) {
    final displayLabel = label.trim();
    final norm = _normKey(displayLabel);
    if (norm.isEmpty || sampleEmbedding.length != embeddingDim) return;

    final existing = _prototypes[norm];
    if (existing == null) {
      _prototypes[norm] = SignPrototype(
        label: displayLabel,
        sampleCount: 1,
        embedding: sampleEmbedding,
        samples: [sampleEmbedding],
      );
      return;
    }

    final updatedSamples = <List<double>>[...existing.samples, sampleEmbedding];
    // Preserve diverse variants (close-up, normal, fast, slow) when at capacity
    // by evicting the older sample that is most redundant with another sample.
    while (updatedSamples.length > SignPrototype.maxSamplesPerLabel) {
      int evictIdx = 0;
      double highestPairSim = -2.0;
      final limit = updatedSamples.length - 1; // keep newest sample
      for (int i = 0; i < limit; i++) {
        for (int j = i + 1; j < updatedSamples.length; j++) {
          final sim = _dot(updatedSamples[i], updatedSamples[j]);
          if (sim > highestPairSim) {
            highestPairSim = sim;
            evictIdx = i;
          }
        }
      }
      updatedSamples.removeAt(evictIdx);
    }

    final blended = Float64List(embeddingDim);
    for (final s in updatedSamples) {
      for (int i = 0; i < embeddingDim; i++) {
        blended[i] += s[i] / updatedSamples.length;
      }
    }

    _prototypes[norm] = SignPrototype(
      label: existing.label,
      sampleCount: existing.sampleCount + 1,
      embedding: _l2Normalize(blended),
      samples: List<List<double>>.unmodifiable(updatedSamples),
    );
  }

  void removeLabel(String label) {
    _prototypes.remove(_normKey(label));
  }

  void clear() {
    _prototypes.clear();
  }

  /// Computes hybrid k-NN + centroid cosine similarity for a specific [label].
  double similarityFor(String label, List<double> liveEmbedding) {
    if (liveEmbedding.length != embeddingDim) return 0.0;
    final proto = getByLabel(label);
    if (proto == null) return 0.0;
    return _scorePrototype(proto, liveEmbedding).clamp(0.0, 1.0);
  }

  /// Matches a live embedding against all saved user prototypes using hybrid
  /// max-exemplar + centroid cosine similarity.
  ///
  /// When [allowedLabels] is active (context preset), any custom user-taught
  /// sign not present in [baseVocabularyLabels] remains active so personal
  /// signs are never silently blocked by thematic filters.
  PrototypeMatch? match(
    List<double> liveEmbedding, {
    Set<String>? allowedLabels,
    Set<String>? baseVocabularyLabels,
  }) {
    if (_prototypes.isEmpty || liveEmbedding.length != embeddingDim) return null;

    final allowedLower = (allowedLabels != null && allowedLabels.isNotEmpty)
        ? allowedLabels.map(_normKey).toSet()
        : null;
    final baseVocabLower = baseVocabularyLabels?.map(_normKey).toSet();

    String? bestLabel;
    double bestSim = -1.0;
    double secondSim = -1.0;

    for (final entry in _prototypes.entries) {
      final norm = entry.key;
      final proto = entry.value;
      if (allowedLower != null) {
        final isBaseVocabSign =
            baseVocabLower == null || baseVocabLower.contains(norm);
        if (isBaseVocabSign && !allowedLower.contains(norm)) {
          continue;
        }
      }
      final sim = _scorePrototype(proto, liveEmbedding);
      if (sim > bestSim) {
        secondSim = bestSim;
        bestSim = sim;
        bestLabel = proto.label;
      } else if (sim > secondSim) {
        secondSim = sim;
      }
    }

    if (bestLabel == null) return null;
    // When only 1 candidate prototype exists, use a neutral 0.79 baseline
    // rather than 0.0 so `margin >= 0.05` still requires genuine confidence (>= 0.84).
    return PrototypeMatch(
      label: bestLabel,
      similarity: bestSim.clamp(0.0, 1.0),
      secondSimilarity: secondSim < 0 ? 0.79 : secondSim.clamp(0.0, 1.0),
    );
  }

  double _scorePrototype(SignPrototype proto, List<double> liveEmbedding) {
    final centroidSim = _dot(liveEmbedding, proto.embedding);
    if (proto.samples.isEmpty) return centroidSim;
    double maxSampleSim = -1.0;
    for (final s in proto.samples) {
      final sim = _dot(liveEmbedding, s);
      if (sim > maxSampleSim) maxSampleSim = sim;
    }
    return 0.65 * maxSampleSim + 0.35 * centroidSim;
  }

  Future<void> saveToDisk() {
    final snapshot = jsonEncode(
      _prototypes.values.map((e) => e.toJson()).toList(growable: false),
    );
    _saveChain = _saveChain.then((_) async {
      try {
        final dir = await getApplicationDocumentsDirectory();
        final file = File('${dir.path}/signia_prototypes.json');
        final tmp = File('${dir.path}/signia_prototypes.json.tmp');
        await tmp.writeAsString(snapshot, flush: true);
        try {
          await tmp.rename(file.path);
        } catch (_) {
          await file.writeAsString(snapshot, flush: true);
        }
      } catch (_) {
        // No-op in host unit tests.
      }
    });
    return _saveChain;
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
        final norm = _normKey(proto.label);
        if (norm.isNotEmpty && proto.embedding.length == embeddingDim) {
          _prototypes[norm] = proto;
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
