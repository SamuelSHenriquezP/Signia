import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:path_provider/path_provider.dart';

import '../camera/holistic_frame.dart';
import 'avatar_pose_3d.dart';
import 'lsc_reference_clips_store.dart';
import 'prototype_store.dart';
import 'sign_vocabulary.dart';

/// A learned multi-sign phrase mapping: e.g. `["Hola", "Café"] -> "Hola, quiero un café"`.
class LearnedPhraseRule {
  final List<String> glosses;
  final String meaning;
  final int confirmedCount;

  const LearnedPhraseRule({
    required this.glosses,
    required this.meaning,
    this.confirmedCount = 1,
  });

  Map<String, dynamic> toJson() => {
        'glosses': glosses,
        'meaning': meaning,
        'confirmed_count': confirmedCount,
      };

  factory LearnedPhraseRule.fromJson(Map<String, dynamic> json) =>
      LearnedPhraseRule(
        glosses: (json['glosses'] as List<dynamic>)
            .map((e) => e.toString())
            .toList(growable: false),
        meaning: json['meaning'] as String,
        confirmedCount: (json['confirmed_count'] as num?)?.toInt() ?? 1,
      );
}

/// A captured sign variant queued during live translation for later review
/// and training in the Calibrar tab (never interrupts live translation).
class PendingLearningItem {
  final String id;
  final String label;
  final String? predictedLabel;
  final List<double> embedding;
  final AvatarClip3D? capturedClip;
  final String createdAtIso;

  const PendingLearningItem({
    required this.id,
    required this.label,
    this.predictedLabel,
    required this.embedding,
    this.capturedClip,
    required this.createdAtIso,
  });

  Map<String, dynamic> toJson() => {
        'id': id,
        'label': label,
        'predicted_label': predictedLabel,
        'embedding': embedding,
        if (capturedClip != null) 'captured_clip': capturedClip!.toJson(),
        'created_at_iso': createdAtIso,
      };

  factory PendingLearningItem.fromJson(Map<String, dynamic> json) =>
      PendingLearningItem(
        id: json['id'] as String,
        label: json['label'] as String,
        predictedLabel: json['predicted_label'] as String?,
        embedding: (json['embedding'] as List<dynamic>)
            .map((e) => (e as num).toDouble())
            .toList(growable: false),
        capturedClip: json['captured_clip'] != null
            ? AvatarClip3D.fromJson(
                json['captured_clip'] as Map<String, dynamic>,
              )
            : null,
        createdAtIso: (json['created_at_iso'] as String?) ?? '',
      );
}

/// Outcome returned when the user confirms or corrects a sign via the 3D Avatar.
class LearningFeedbackResult {
  final String label;
  final bool addedNewVariant;
  final int totalVariants;
  final int totalSamples;
  final bool correctedFromMismatch;

  const LearningFeedbackResult({
    required this.label,
    required this.addedNewVariant,
    required this.totalVariants,
    this.totalSamples = 1,
    required this.correctedFromMismatch,
  });
}

/// Intelligent on-device self-learning engine supporting:
/// - Smart multi-variant clustering (retains distinct signing styles/hands/speeds)
/// - Multi-reference 3D Avatar clips per sign (replays user-confirmed variants)
/// - Confusion-correction priors when the user corrects A -> B
/// - Learned multi-sign phrase compositions (sequence of glosses -> natural meaning)
/// - Safe high-confidence passive auto-adaptation (toggleable)
class SelfLearningEngine {
  static const int maxReferenceClipsPerSign = 4;
  static const int maxPendingItems = 20;
  static const double _noveltyThreshold = 0.91;
  static const MethodChannel _cameraChannel = MethodChannel('com.signia/camera');

  final PrototypeStore prototypeStore;
  final Map<String, List<AvatarClip3D>> _referenceClips = {};
  final Map<String, Map<String, int>> _confusionCounts = {};
  final List<LearnedPhraseRule> _learnedPhrases = [];
  final List<PendingLearningItem> _pendingQueue = [];
  Future<void> _saveChain = Future<void>.value();

  bool autoLearnEnabled = true;
  int _totalConfirmed = 0;
  int _totalAutoLearned = 0;
  int _savedDevFeedbackCount = 0;
  int _lastAutoLearnMs = -100000;

  SelfLearningEngine({required this.prototypeStore});

  int get totalConfirmed => _totalConfirmed;
  int get totalAutoLearned => _totalAutoLearned;
  int get savedDevFeedbackCount => _savedDevFeedbackCount;
  List<LearnedPhraseRule> get learnedPhrases =>
      List<LearnedPhraseRule>.unmodifiable(_learnedPhrases);
  List<PendingLearningItem> get pendingQueue =>
      List<PendingLearningItem>.unmodifiable(_pendingQueue);
  int get pendingCount => _pendingQueue.length;

  /// Returns all available 3D Avatar reference clips for [label]:
  /// authentic real Colombian human LSC reference (when available, falling back
  /// to procedural) + all user-confirmed real 3D variants.
  List<AvatarClip3D> referenceClipsFor(String label) {
    final base = LscReferenceClipsStore.clipFor(label) ??
        AvatarClip3D.proceduralForSign(label);
    final key = _normKey(label);
    final personal = _referenceClips[key] ?? const <AvatarClip3D>[];
    return [base, ...personal];
  }

  /// Returns how many distinct recorded 3D variants exist for [label].
  int variantCountFor(String label) {
    final proto = prototypeStore.getByLabel(label);
    return proto?.samples.length ?? 0;
  }

  /// Returns total reinforced repetitions recorded for [label].
  int repetitionCountFor(String label) {
    final proto = prototypeStore.getByLabel(label);
    return proto?.sampleCount ?? 0;
  }

  /// Queues a confirmed suggestion ("¿Intentaste decir...?") for later review
  /// and training without interrupting or modifying the live model mid-sentence.
  Future<void> queuePendingVariant({
    required String label,
    String? predictedLabel,
    required List<double> embedding,
    AvatarClip3D? capturedClip,
  }) async {
    final cleanLabel = label.trim();
    if (cleanLabel.isEmpty || embedding.length != PrototypeStore.embeddingDim) {
      return;
    }
    final nowIso = DateTime.now().toIso8601String();
    final item = PendingLearningItem(
      id: '${DateTime.now().microsecondsSinceEpoch}_${cleanLabel.hashCode.toRadixString(16)}',
      label: cleanLabel,
      predictedLabel: predictedLabel,
      embedding: embedding,
      capturedClip: capturedClip,
      createdAtIso: nowIso,
    );
    _pendingQueue.insert(0, item);
    while (_pendingQueue.length > maxPendingItems) {
      _pendingQueue.removeLast();
    }
    await saveToDisk();
  }

  /// Approves a queued pending variant and trains the model/prototype store with it.
  Future<LearningFeedbackResult?> approvePendingItem(String id) async {
    final idx = _pendingQueue.indexWhere((e) => e.id == id);
    if (idx < 0) return null;
    final item = _pendingQueue.removeAt(idx);
    return confirmOrCorrectSign(
      confirmedLabel: item.label,
      predictedLabel: item.predictedLabel,
      embedding: item.embedding,
      capturedClip: item.capturedClip,
    );
  }

  /// Approves all queued pending variants in one batch.
  Future<int> approveAllPending() async {
    final items = List<PendingLearningItem>.from(_pendingQueue);
    _pendingQueue.clear();
    int learned = 0;
    for (final item in items) {
      await confirmOrCorrectSign(
        confirmedLabel: item.label,
        predictedLabel: item.predictedLabel,
        embedding: item.embedding,
        capturedClip: item.capturedClip,
      );
      learned++;
    }
    return learned;
  }

  /// Dismisses a queued pending variant without training it.
  Future<void> dismissPendingItem(String id) async {
    _pendingQueue.removeWhere((e) => e.id == id);
    await saveToDisk();
  }

  /// Removes a calibrated or custom sign completely from prototypes, 3D
  /// reference clips, pending review queue, and confusion-correction priors.
  Future<void> removeSignCompletely(String label) async {
    final key = _normKey(label);
    if (key.isEmpty) return;
    prototypeStore.removeLabel(label);
    _referenceClips.remove(key);
    _pendingQueue.removeWhere((item) => _normKey(item.label) == key);
    _confusionCounts.remove(key);
    for (final map in _confusionCounts.values) {
      map.remove(key);
    }
    _confusionCounts.removeWhere((_, map) => map.isEmpty);
    await prototypeStore.saveToDisk();
    await saveToDisk();
  }

  /// User explicitly confirms or corrects a captured sign using the 3D Avatar.
  /// Also appends the real raw [HolisticFrame] sequence to the cumulative
  /// development feedback corpus (`signia_dev_feedback.jsonl`) for continuous
  /// model retraining.
  Future<LearningFeedbackResult> confirmOrCorrectSign({
    required String confirmedLabel,
    String? predictedLabel,
    List<double>? embedding,
    AvatarClip3D? capturedClip,
    List<HolisticFrame>? rawFrames,
    String? feedbackType,
  }) async {
    final cleanLabel = confirmedLabel.trim();
    bool addedNewVariant = false;

    if (embedding != null && embedding.length == PrototypeStore.embeddingDim) {
      final existingSim = prototypeStore.similarityFor(cleanLabel, embedding);
      final isNovelVariant = existingSim < _noveltyThreshold;
      prototypeStore.addExample(cleanLabel, embedding);
      addedNewVariant = isNovelVariant;
      await prototypeStore.saveToDisk();
    }

    if (capturedClip != null && capturedClip.frames.isNotEmpty) {
      _storeReferenceClip(cleanLabel, capturedClip);
    }

    final corrected = predictedLabel != null &&
        predictedLabel.trim().isNotEmpty &&
        _normKey(predictedLabel) != _normKey(cleanLabel);
    if (corrected) {
      final pKey = _normKey(predictedLabel);
      final cKey = _normKey(cleanLabel);
      final map = _confusionCounts.putIfAbsent(pKey, () => <String, int>{});
      map[cKey] = (map[cKey] ?? 0) + 1;
    } else if (predictedLabel != null && predictedLabel.trim().isNotEmpty) {
      // User confirmed the predicted sign really IS right: gently decay any old
      // confusion penalties against this class so priors never get stuck.
      final pKey = _normKey(predictedLabel);
      final map = _confusionCounts[pKey];
      if (map != null && map.isNotEmpty) {
        for (final k in map.keys.toList(growable: false)) {
          final next = (map[k] ?? 0) - 1;
          if (next <= 0) {
            map.remove(k);
          } else {
            map[k] = next;
          }
        }
        if (map.isEmpty) _confusionCounts.remove(pKey);
      }
    }

    // Persist the raw landmark capture permanently for continuous retraining
    final resolvedType = feedbackType ??
        (corrected
            ? 'corrected'
            : (predictedLabel == null || predictedLabel.trim().isEmpty)
                ? 'taught_unknown'
                : 'confirmed');
    final framesToSave = (rawFrames != null && rawFrames.isNotEmpty)
        ? rawFrames
        : (capturedClip != null && capturedClip.frames.isNotEmpty
            ? capturedClip.frames
                .map((p) => p.toHolisticFrame())
                .toList(growable: false)
            : null);
    if (framesToSave != null && framesToSave.isNotEmpty) {
      await _appendDevFeedbackRecord(
        label: cleanLabel,
        predictedLabel: predictedLabel,
        feedbackType: resolvedType,
        frames: framesToSave,
      );
    }

    _totalConfirmed++;
    await saveToDisk();

    return LearningFeedbackResult(
      label: cleanLabel,
      addedNewVariant: addedNewVariant,
      totalVariants: variantCountFor(cleanLabel),
      totalSamples: repetitionCountFor(cleanLabel),
      correctedFromMismatch: corrected,
    );
  }

  /// Safe passive self-learning: when a sign is recognized with very high
  /// confidence and clean margin, gently learns new natural variants offline.
  Future<bool> maybeAutoLearn({
    required String label,
    required double confidence,
    required double margin,
    required int timestampMs,
    required List<double> embedding,
    AvatarClip3D? capturedClip,
  }) async {
    if (!autoLearnEnabled) return false;
    if (confidence < 0.86 || margin < 0.22) return false;
    if (timestampMs - _lastAutoLearnMs < 4000) return false;
    if (embedding.length != PrototypeStore.embeddingDim) return false;

    final existingSim = prototypeStore.similarityFor(label, embedding);
    // Only auto-learn if it's either the first clean prototype or a genuinely
    // new yet consistent variant (0.76..0.90) — prevents drift or redundancy.
    final shouldLearn =
        existingSim == 0.0 || (existingSim >= 0.76 && existingSim < _noveltyThreshold);
    if (!shouldLearn) return false;

    _lastAutoLearnMs = timestampMs;
    _totalAutoLearned++;
    prototypeStore.addExample(label, embedding);
    if (capturedClip != null && capturedClip.frames.isNotEmpty) {
      _storeReferenceClip(label, capturedClip, tagPrefix: 'Auto-variante');
    }
    await prototypeStore.saveToDisk();
    await saveToDisk();
    return true;
  }

  /// Learns a custom multi-sign phrase meaning (e.g. `["Hola", "Café"] -> "Hola, quiero un café"`).
  Future<void> learnPhrase(List<String> glosses, String meaning) async {
    final cleanedGlosses = glosses
        .map((g) => g.trim())
        .where((g) => g.isNotEmpty)
        .toList(growable: false);
    final cleanedMeaning = meaning.trim();
    if (cleanedGlosses.length < 2 || cleanedMeaning.isEmpty) return;

    final sig = cleanedGlosses.map(_normKey).join('|');
    final idx = _learnedPhrases.indexWhere(
      (r) => r.glosses.map(_normKey).join('|') == sig,
    );
    if (idx >= 0) {
      final prev = _learnedPhrases[idx];
      _learnedPhrases[idx] = LearnedPhraseRule(
        glosses: cleanedGlosses,
        meaning: cleanedMeaning,
        confirmedCount: prev.confirmedCount + 1,
      );
    } else {
      _learnedPhrases.insert(
        0,
        LearnedPhraseRule(
          glosses: cleanedGlosses,
          meaning: cleanedMeaning,
          confirmedCount: 1,
        ),
      );
    }
    await saveToDisk();
  }

  Future<void> removePhraseAt(int index) async {
    if (index < 0 || index >= _learnedPhrases.length) return;
    _learnedPhrases.removeAt(index);
    await saveToDisk();
  }

  /// Applies gentle user-learned confusion priors to raw class probabilities
  /// so repeatedly corrected mistakes are fixed in live inference.
  void applyConfusionPriors(List<double> probs, SignVocabulary vocabulary) {
    if (_confusionCounts.isEmpty || probs.isEmpty) return;

    int bestIdx = -1;
    double bestProb = 0.0;
    for (int i = 0; i < probs.length; i++) {
      if (i == vocabulary.noneIndex) continue;
      if (probs[i] > bestProb) {
        bestProb = probs[i];
        bestIdx = i;
      }
    }
    if (bestIdx < 0 || bestProb < 0.30) return;

    final predictedKey = _normKey(vocabulary.labelAt(bestIdx));
    final corrections = _confusionCounts[predictedKey];
    if (corrections == null || corrections.isEmpty) return;

    double sum = 0.0;
    for (final entry in corrections.entries) {
      if (entry.value < 1) continue; // Learn immediately from the 1st correction
      final targetIdx = _findLabelIndex(vocabulary, entry.key);
      if (targetIdx <= 0 || targetIdx >= probs.length) continue;
      // Progressive bounded shift (0.10 on 1st correction -> up to 0.24)
      final shift = (0.04 + entry.value * 0.06).clamp(0.0, 0.24);
      probs[targetIdx] = (probs[targetIdx] + shift).clamp(0.0, 1.0);
      probs[bestIdx] = (probs[bestIdx] - shift * 0.65).clamp(0.0, 1.0);
    }

    for (final v in probs) {
      sum += v;
    }
    if (sum > 1e-8) {
      for (int i = 0; i < probs.length; i++) {
        probs[i] /= sum;
      }
    }
  }

  void _storeReferenceClip(
    String label,
    AvatarClip3D clip, {
    String tagPrefix = 'Tu variante',
  }) {
    final key = _normKey(label);
    final list = _referenceClips.putIfAbsent(key, () => <AvatarClip3D>[]);
    final tagged = AvatarClip3D(
      label: label,
      sourceTag: '$tagPrefix #${list.length + 1}',
      frames: clip.frames,
    );
    list.add(tagged);
    while (list.length > maxReferenceClipsPerSign) {
      list.removeAt(0);
    }
  }

  int _findLabelIndex(SignVocabulary vocab, String normLabel) {
    for (final e in vocab.entries) {
      if (_normKey(e.name) == normLabel) return e.index;
    }
    return -1;
  }

  String _normKey(String s) => s.trim().toLowerCase();

  int get totalReferenceClips =>
      _referenceClips.values.fold<int>(0, (s, list) => s + list.length);

  /// Deterministic FNV-1a 32-bit fingerprint (stable across app restarts & devices,
  /// unlike Dart's randomized `String.hashCode`).
  String _clipFingerprint(AvatarClip3D clip) {
    final first = clip.frames.isNotEmpty ? clip.frames.first.rightWrist : null;
    final last = clip.frames.isNotEmpty ? clip.frames.last.rightWrist : null;
    final sig = '${clip.label}|${clip.sourceTag}|${clip.frames.length}|'
        '${clip.durationMs}|'
        '${first?.x.toStringAsFixed(3)}|${last?.y.toStringAsFixed(3)}';
    int hash = 0x811c9dc5;
    for (int i = 0; i < sig.length; i++) {
      hash ^= sig.codeUnitAt(i);
      hash = (hash * 0x01000193) & 0xffffffff;
    }
    return hash.toRadixString(16).padLeft(8, '0');
  }

  String _rawFramesFingerprint(
    String label,
    String feedbackType,
    List<HolisticFrame> frames,
  ) {
    final first = frames.first;
    final last = frames.last;
    final fw = first.hasRightHand
        ? first.rightHand.first
        : (first.hasLeftHand ? first.leftHand.first : Landmark3D.zero);
    final lw = last.hasRightHand
        ? last.rightHand.first
        : (last.hasLeftHand ? last.leftHand.first : Landmark3D.zero);
    final sig = '$label|$feedbackType|${frames.length}|'
        '${first.timestampMs}|${last.timestampMs}|'
        '${fw.x.toStringAsFixed(3)}|${lw.y.toStringAsFixed(3)}';
    int hash = 0x811c9dc5;
    for (int i = 0; i < sig.length; i++) {
      hash ^= sig.codeUnitAt(i);
      hash = (hash * 0x01000193) & 0xffffffff;
    }
    return hash.toRadixString(16).padLeft(8, '0');
  }

  /// Appends a single live feedback sample permanently to `signia_dev_feedback.jsonl`.
  Future<void> _appendDevFeedbackRecord({
    required String label,
    String? predictedLabel,
    required String feedbackType,
    required List<HolisticFrame> frames,
    String participantId = 'USER_LIVE',
  }) async {
    try {
      final dir = await getApplicationDocumentsDirectory();
      final file = File('${dir.path}/signia_dev_feedback.jsonl');
      final clipId = _rawFramesFingerprint(label, feedbackType, frames);
      final record = {
        'clip_id': clipId,
        'participant_id': participantId,
        'split': 'train_refs',
        'label': label,
        if (predictedLabel != null && predictedLabel.trim().isNotEmpty)
          'predicted_label': predictedLabel.trim(),
        'feedback_type': feedbackType,
        'captured_at_iso': DateTime.now().toIso8601String(),
        'frame_count': frames.length,
        'frames': frames.map((f) => f.toJson()).toList(growable: false),
      };
      await file.writeAsString('${jsonEncode(record)}\n', mode: FileMode.append);
      _savedDevFeedbackCount++;
    } catch (_) {
      // No-op in host unit tests without path_provider.
    }
  }

  /// Builds a deduplicated development bundle (combining all raw live feedback
  /// captures + any extra confirmed 3D variants), copies it into Android
  /// `Descargas/Signia/`, and optionally opens the native Share sheet so the
  /// user can send it directly to the development PC for continuous retraining.
  Future<({String? savedLocation, int totalSamples, bool shared})>
      exportAndSendToDevelopment({bool openShareSheet = true}) async {
    try {
      final dir = await getApplicationDocumentsDirectory();
      final liveFile = File('${dir.path}/signia_dev_feedback.jsonl');
      final seenIds = <String>{};
      final linesOut = <String>[];

      if (await liveFile.exists()) {
        for (final raw in await liveFile.readAsLines()) {
          final trimmed = raw.trim();
          if (trimmed.isEmpty) continue;
          try {
            final map = jsonDecode(trimmed) as Map<String, dynamic>;
            final cid = map['clip_id'] as String?;
            if (cid != null && cid.isNotEmpty) {
              if (!seenIds.add(cid)) continue;
            }
            linesOut.add(trimmed);
          } catch (_) {
            // Skip malformed line.
          }
        }
      }

      // Include any avatar-confirmed reference clips not already in liveFile
      final extraPayload = buildJsonlExport(existingClipIds: seenIds);
      for (final line in extraPayload.split('\n')) {
        final trimmed = line.trim();
        if (trimmed.isNotEmpty) linesOut.add(trimmed);
      }

      if (linesOut.isEmpty) {
        return (savedLocation: null, totalSamples: 0, shared: false);
      }

      final now = DateTime.now();
      final stamp =
          '${now.year}${now.month.toString().padLeft(2, '0')}${now.day.toString().padLeft(2, '0')}_'
          '${now.hour.toString().padLeft(2, '0')}${now.minute.toString().padLeft(2, '0')}';
      final fileName = 'signia_feedback_$stamp.jsonl';
      final bundleFile = File('${dir.path}/$fileName');
      await bundleFile.writeAsString('${linesOut.join('\n')}\n', flush: true);

      String savedLocation = bundleFile.path;
      bool shared = false;
      if (!kIsWeb && defaultTargetPlatform == TargetPlatform.android) {
        try {
          final exported = await _cameraChannel.invokeMethod<String>(
            'exportFileToDownloads',
            {'sourcePath': bundleFile.path, 'fileName': fileName},
          );
          if (exported != null && exported.isNotEmpty) {
            savedLocation = exported;
          }
        } catch (_) {
          // Keep internal path if MediaStore export fails.
        }
        if (openShareSheet) {
          try {
            shared = (await _cameraChannel.invokeMethod<bool>(
                  'shareFile',
                  {
                    'sourcePath': bundleFile.path,
                    'subject': 'Signia LSC feedback (${linesOut.length} muestras)',
                  },
                )) ??
                false;
          } catch (_) {
            shared = false;
          }
        }
      }
      _savedDevFeedbackCount = linesOut.length;
      return (
        savedLocation: savedLocation,
        totalSamples: linesOut.length,
        shared: shared,
      );
    } catch (_) {
      return (savedLocation: null, totalSamples: 0, shared: false);
    }
  }

  /// Serializes user-confirmed 3D Avatar clips into JSONL lines directly
  /// compatible with `training/train.py --jsonl-dir` (`load_jsonl_captures`),
  /// skipping any `clip_id` already present in [existingClipIds].
  String buildJsonlExport({
    String participantId = 'USER_AVATAR',
    Set<String> existingClipIds = const {},
  }) {
    final buf = StringBuffer();
    for (final clips in _referenceClips.values) {
      for (final clip in clips) {
        if (clip.frames.isEmpty) continue;
        final clipId = _clipFingerprint(clip);
        if (existingClipIds.contains(clipId)) continue;
        final framesJson = clip.frames
            .map((pose) => pose.toHolisticFrame().toJson())
            .toList(growable: false);
        final record = {
          'clip_id': clipId,
          'participant_id': participantId,
          'label': clip.label,
          'source': clip.sourceTag,
          'exported_at_iso': DateTime.now().toIso8601String(),
          'frame_count': framesJson.length,
          'frames': framesJson,
        };
        buf.writeln(jsonEncode(record));
      }
    }
    return buf.toString();
  }

  /// Incrementally appends newly confirmed 3D variants to
  /// `signia_learned_variants.jsonl` without overwriting previous exports,
  /// deduplicating automatically by `clip_id`.
  Future<({String? path, int newlyExported, int totalInFile})>
      exportVariantsToJsonl({
    String participantId = 'USER_AVATAR',
  }) async {
    final count = totalReferenceClips;
    if (count == 0) {
      return (path: null, newlyExported: 0, totalInFile: 0);
    }
    try {
      final dir = await getApplicationDocumentsDirectory();
      final file = File('${dir.path}/signia_learned_variants.jsonl');

      final existingIds = <String>{};
      int existingLines = 0;
      if (await file.exists()) {
        final lines = await file.readAsLines();
        for (final line in lines) {
          final trimmed = line.trim();
          if (trimmed.isEmpty) continue;
          existingLines++;
          try {
            final map = jsonDecode(trimmed) as Map<String, dynamic>;
            final cid = map['clip_id'] as String?;
            if (cid != null && cid.isNotEmpty) existingIds.add(cid);
          } catch (_) {
            // Keep counting valid lines even if an older record has no clip_id.
          }
        }
      }

      final newPayload = buildJsonlExport(
        participantId: participantId,
        existingClipIds: existingIds,
      );
      final newLines = newPayload
          .split('\n')
          .where((l) => l.trim().isNotEmpty)
          .length;

      if (newLines > 0) {
        await file.writeAsString(newPayload, mode: FileMode.append);
      }

      return (
        path: file.path,
        newlyExported: newLines,
        totalInFile: existingLines + newLines,
      );
    } catch (_) {
      return (path: null, newlyExported: 0, totalInFile: 0);
    }
  }

  /// Exports all personal prototypes, 3D Avatar variants, and learned phrases
  /// into a shareable `.signia.json` regional vocabulary pack (100% offline).
  String exportRegionalPackJson({
    required String packName,
    String region = 'Colombia',
  }) {
    final payload = {
      'format': 'signia_regional_pack_v1',
      'pack_name': packName.trim().isEmpty ? 'Mi Paquete LSC' : packName.trim(),
      'region': region.trim().isEmpty ? 'Colombia' : region.trim(),
      'created_at_iso': DateTime.now().toIso8601String(),
      'prototypes': prototypeStore.all.map((p) => p.toJson()).toList(),
      'learned_phrases': _learnedPhrases.map((p) => p.toJson()).toList(),
      'reference_clips': _referenceClips.map(
        (k, v) => MapEntry(k, v.map((c) => c.toJson()).toList()),
      ),
    };
    return const JsonEncoder.withIndent('  ').convert(payload);
  }

  /// Safely merges a `.signia.json` regional pack into this device without
  /// overwriting existing local knowledge.
  Future<({String packName, int signsMerged, int clipsMerged, int phrasesMerged})>
      importRegionalPackJson(String rawJson) async {
    final data = jsonDecode(rawJson) as Map<String, dynamic>;
    final packName = (data['pack_name'] as String?) ?? 'Paquete LSC';
    int signsMerged = 0;
    int clipsMerged = 0;
    int phrasesMerged = 0;

    final rawProtos = data['prototypes'] as List<dynamic>? ?? const [];
    for (final item in rawProtos) {
      final proto = SignPrototype.fromJson(item as Map<String, dynamic>);
      final exemplars =
          proto.samples.isNotEmpty ? proto.samples : [proto.embedding];
      bool addedAny = false;
      for (final emb in exemplars) {
        if (emb.length == PrototypeStore.embeddingDim) {
          prototypeStore.addExample(proto.label, emb);
          addedAny = true;
        }
      }
      if (addedAny) signsMerged++;
    }

    final rawClips = data['reference_clips'] as Map<String, dynamic>? ?? {};
    for (final entry in rawClips.entries) {
      for (final c in (entry.value as List<dynamic>)) {
        final clip = AvatarClip3D.fromJson(c as Map<String, dynamic>);
        if (clip.frames.isNotEmpty) {
          _storeReferenceClip(clip.label, clip, tagPrefix: packName);
          clipsMerged++;
        }
      }
    }

    final rawPhrases = data['learned_phrases'] as List<dynamic>? ?? const [];
    for (final item in rawPhrases) {
      final rule = LearnedPhraseRule.fromJson(item as Map<String, dynamic>);
      if (rule.glosses.length >= 2 && rule.meaning.trim().isNotEmpty) {
        await learnPhrase(rule.glosses, rule.meaning);
        phrasesMerged++;
      }
    }

    await prototypeStore.saveToDisk();
    await saveToDisk();
    return (
      packName: packName,
      signsMerged: signsMerged,
      clipsMerged: clipsMerged,
      phrasesMerged: phrasesMerged,
    );
  }

  Future<String?> saveRegionalPackToDisk({
    required String packName,
    String region = 'Colombia',
  }) async {
    try {
      final dir = await getApplicationDocumentsDirectory();
      final slug = packName
          .toLowerCase()
          .replaceAll(RegExp(r'[^a-z0-9]+'), '_')
          .replaceAll(RegExp(r'^_|_$'), '');
      final fileName =
          '${slug.isEmpty ? "signia_pack" : slug}.signia.json';
      final file = File('${dir.path}/$fileName');
      await file.writeAsString(
        exportRegionalPackJson(packName: packName, region: region),
      );
      return file.path;
    } catch (_) {
      return null;
    }
  }

  Future<void> saveToDisk() {
    final snapshot = jsonEncode({
      'auto_learn_enabled': autoLearnEnabled,
      'total_confirmed': _totalConfirmed,
      'total_auto_learned': _totalAutoLearned,
      'saved_dev_feedback_count': _savedDevFeedbackCount,
      'confusion_counts': _confusionCounts,
      'learned_phrases': _learnedPhrases.map((e) => e.toJson()).toList(),
      'pending_queue': _pendingQueue.map((e) => e.toJson()).toList(),
      'reference_clips': _referenceClips.map(
        (k, v) => MapEntry(k, v.map((c) => c.toJson()).toList()),
      ),
    });
    _saveChain = _saveChain.then((_) async {
      try {
        final dir = await getApplicationDocumentsDirectory();
        final file = File('${dir.path}/signia_self_learning.json');
        final tmp = File('${dir.path}/signia_self_learning.json.tmp');
        await tmp.writeAsString(snapshot, flush: true);
        try {
          await tmp.rename(file.path);
        } catch (_) {
          await file.writeAsString(snapshot, flush: true);
        }
      } catch (_) {
        // No-op in unit tests.
      }
    });
    return _saveChain;
  }

  Future<void> loadFromDisk() async {
    try {
      final dir = await getApplicationDocumentsDirectory();
      final file = File('${dir.path}/signia_self_learning.json');
      if (!await file.exists()) return;
      final data = jsonDecode(await file.readAsString()) as Map<String, dynamic>;
      autoLearnEnabled = (data['auto_learn_enabled'] as bool?) ?? true;
      _totalConfirmed = (data['total_confirmed'] as num?)?.toInt() ?? 0;
      _totalAutoLearned = (data['total_auto_learned'] as num?)?.toInt() ?? 0;
      _savedDevFeedbackCount =
          (data['saved_dev_feedback_count'] as num?)?.toInt() ?? 0;
      final liveFile = File('${dir.path}/signia_dev_feedback.jsonl');
      if (await liveFile.exists()) {
        final lineCount = (await liveFile.readAsLines())
            .where((l) => l.trim().isNotEmpty)
            .length;
        if (lineCount > _savedDevFeedbackCount) {
          _savedDevFeedbackCount = lineCount;
        }
      }

      _confusionCounts.clear();
      final rawConf = data['confusion_counts'] as Map<String, dynamic>? ?? {};
      for (final entry in rawConf.entries) {
        final inner = <String, int>{};
        (entry.value as Map<String, dynamic>).forEach((k, v) {
          inner[k] = (v as num).toInt();
        });
        _confusionCounts[entry.key] = inner;
      }

      _learnedPhrases.clear();
      final rawPhrases = data['learned_phrases'] as List<dynamic>? ?? const [];
      for (final item in rawPhrases) {
        _learnedPhrases.add(
          LearnedPhraseRule.fromJson(item as Map<String, dynamic>),
        );
      }

      _pendingQueue.clear();
      final rawPending = data['pending_queue'] as List<dynamic>? ?? const [];
      for (final item in rawPending) {
        final p = PendingLearningItem.fromJson(item as Map<String, dynamic>);
        if (p.embedding.length == PrototypeStore.embeddingDim) {
          _pendingQueue.add(p);
        }
      }

      _referenceClips.clear();
      final rawClips = data['reference_clips'] as Map<String, dynamic>? ?? {};
      for (final entry in rawClips.entries) {
        final clips = (entry.value as List<dynamic>)
            .map((c) => AvatarClip3D.fromJson(c as Map<String, dynamic>))
            .toList();
        _referenceClips[entry.key] = clips;
      }
    } catch (_) {
      // Ignore corrupted or missing file.
    }
  }
}
