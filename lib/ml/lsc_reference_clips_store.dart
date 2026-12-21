import 'dart:convert';

import 'package:flutter/services.dart';

import 'avatar_pose_3d.dart';

/// Loads authentic Colombian human signer 3D reference clips extracted from
/// official LSC50 (Universidad de los Andes) and LSC5 (Universidad de Antioquia)
/// datasets (`assets/ml/lsc_reference_clips.json`) so [HumanoidAvatar3D]
/// replays real human signing kinematics instead of synthetic curves.
class LscReferenceClipsStore {
  LscReferenceClipsStore._();

  static final Map<String, AvatarClip3D> _clips = {};
  static bool _loaded = false;

  static bool get isLoaded => _loaded;
  static int get count => _clips.length;

  static String _norm(String label) => label.trim().toLowerCase();

  /// Loads all bundled real human LSC 3D reference clips once from assets.
  static Future<void> loadFromAssets({
    String assetPath = 'assets/ml/lsc_reference_clips.json',
  }) async {
    if (_loaded && _clips.isNotEmpty) return;
    try {
      final raw = await rootBundle.loadString(assetPath);
      final data = jsonDecode(raw) as Map<String, dynamic>;
      final rawClips = data['clips'] as Map<String, dynamic>? ?? const {};
      _clips.clear();
      for (final entry in rawClips.entries) {
        final clip = AvatarClip3D.fromJson(entry.value as Map<String, dynamic>);
        if (clip.frames.isNotEmpty) {
          _clips[_norm(entry.key)] = clip;
        }
      }
      _loaded = true;
    } catch (_) {
      // Gracefully fall back to procedural clips in unit tests or missing asset.
    }
  }

  /// Returns the authentic human Colombian LSC 3D clip for [label], or null
  /// if [label] is a custom/unlisted sign.
  static AvatarClip3D? clipFor(String label) => _clips[_norm(label)];
}
