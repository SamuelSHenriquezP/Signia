import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;

import 'package:path_provider/path_provider.dart';

/// Per-sign learning statistics persisted 100% offline.
class SignProgressRecord {
  final String label;
  final int attempts;
  final int successCount;
  final double bestConfidence;
  final String? lastPracticedDate; // YYYY-MM-DD

  const SignProgressRecord({
    required this.label,
    this.attempts = 0,
    this.successCount = 0,
    this.bestConfidence = 0.0,
    this.lastPracticedDate,
  });

  /// A sign is considered mastered after at least 2 successful live executions.
  bool get isMastered => successCount >= 2;

  SignProgressRecord copyWith({
    int? attempts,
    int? successCount,
    double? bestConfidence,
    String? lastPracticedDate,
  }) =>
      SignProgressRecord(
        label: label,
        attempts: attempts ?? this.attempts,
        successCount: successCount ?? this.successCount,
        bestConfidence: bestConfidence ?? this.bestConfidence,
        lastPracticedDate: lastPracticedDate ?? this.lastPracticedDate,
      );

  Map<String, dynamic> toJson() => {
        'label': label,
        'attempts': attempts,
        'success_count': successCount,
        'best_confidence': bestConfidence,
        'last_practiced_date': lastPracticedDate,
      };

  factory SignProgressRecord.fromJson(Map<String, dynamic> json) =>
      SignProgressRecord(
        label: json['label'] as String,
        attempts: (json['attempts'] as num?)?.toInt() ?? 0,
        successCount: (json['success_count'] as num?)?.toInt() ?? 0,
        bestConfidence: (json['best_confidence'] as num?)?.toDouble() ?? 0.0,
        lastPracticedDate: json['last_practiced_date'] as String?,
      );
}

/// Offline persistence store for interactive LSC learning progress & daily streak.
class LearningProgressStore {
  final Map<String, SignProgressRecord> _records = {};
  Future<void> _saveChain = Future<void>.value();
  int _streakDays = 0;
  String? _lastActiveDate;

  int get streakDays => _streakDays;

  int get totalMastered =>
      _records.values.where((r) => r.isMastered).length;

  int get totalPracticed =>
      _records.values.where((r) => r.attempts > 0).length;

  SignProgressRecord recordFor(String label) =>
      _records[label] ?? SignProgressRecord(label: label);

  bool isMastered(String label) => recordFor(label).isMastered;

  int masteredCountIn(Iterable<String> labels) =>
      labels.where((l) => isMastered(l)).length;

  double completionFor(List<String> labels) {
    if (labels.isEmpty) return 0.0;
    return masteredCountIn(labels) / labels.length;
  }

  /// Records a practice attempt for [label], updating mastery & daily streak.
  void recordAttempt(
    String label, {
    required bool succeeded,
    required double confidence,
    DateTime? now,
  }) {
    final today = _formatDate(now ?? DateTime.now());
    _updateStreak(today);

    final prev = recordFor(label);
    _records[label] = prev.copyWith(
      attempts: prev.attempts + 1,
      successCount: prev.successCount + (succeeded ? 1 : 0),
      bestConfidence: math.max(prev.bestConfidence, confidence.clamp(0.0, 1.0)),
      lastPracticedDate: today,
    );
  }

  /// Returns up to [count] recommended signs prioritizing unmastered signs.
  List<String> recommendedSigns(List<String> availableSigns, {int count = 5}) {
    final unmastered = availableSigns.where((s) => !isMastered(s)).toList();
    if (unmastered.length >= count) {
      return unmastered.take(count).toList(growable: false);
    }
    final mastered = availableSigns.where((s) => isMastered(s)).toList();
    return [...unmastered, ...mastered].take(count).toList(growable: false);
  }

  void _updateStreak(String today) {
    if (_lastActiveDate == today) return;
    if (_lastActiveDate == null) {
      _streakDays = 1;
      _lastActiveDate = today;
      return;
    }
    try {
      final prevDt = DateTime.parse(_lastActiveDate!);
      final todayDt = DateTime.parse(today);
      final diffDays = todayDt.difference(prevDt).inDays;
      if (diffDays == 1) {
        _streakDays += 1;
      } else if (diffDays > 1) {
        _streakDays = 1;
      }
      _lastActiveDate = today;
    } catch (_) {
      _streakDays = 1;
      _lastActiveDate = today;
    }
  }

  static String _formatDate(DateTime dt) {
    final y = dt.year.toString().padLeft(4, '0');
    final m = dt.month.toString().padLeft(2, '0');
    final d = dt.day.toString().padLeft(2, '0');
    return '$y-$m-$d';
  }

  Future<void> saveToDisk() {
    final snapshot = jsonEncode({
      'streak_days': _streakDays,
      'last_active_date': _lastActiveDate,
      'records': _records.values.map((r) => r.toJson()).toList(),
    });
    _saveChain = _saveChain.then((_) async {
      try {
        final dir = await getApplicationDocumentsDirectory();
        final file = File('${dir.path}/signia_learning_progress.json');
        final tmp = File('${dir.path}/signia_learning_progress.json.tmp');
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
      final file = File('${dir.path}/signia_learning_progress.json');
      if (!await file.exists()) return;
      final data = jsonDecode(await file.readAsString()) as Map<String, dynamic>;
      _streakDays = (data['streak_days'] as num?)?.toInt() ?? 0;
      _lastActiveDate = data['last_active_date'] as String?;
      _records.clear();
      final rawRecords = data['records'] as List<dynamic>? ?? const [];
      for (final item in rawRecords) {
        final rec = SignProgressRecord.fromJson(item as Map<String, dynamic>);
        _records[rec.label] = rec;
      }
    } catch (_) {
      // Ignore corrupted or missing file.
    }
  }
}
