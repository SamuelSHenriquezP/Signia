import 'package:flutter/material.dart';

import '../camera/camera_service.dart';
import '../learning/learning_progress_store.dart';
import '../ml/prototype_store.dart';
import '../ml/self_learning_engine.dart';
import '../ml/sign_guides_catalog.dart';
import '../ml/sign_vocabulary.dart';
import '../ml/tflite_backend.dart';
import '../speech/offline_tts_service.dart';
import 'practice_session_screen.dart';
import 'sign_guide_sheet.dart';
import 'spanish_to_lsc_sheet.dart';

/// Structured LSC Learning Hub with thematic lessons, progress tracking,
/// and direct launch into live camera-verified practice sessions.
class LearnScreen extends StatefulWidget {
  final CameraService cameraService;
  final SignInferenceBackend backend;
  final SignVocabulary vocabulary;
  final PrototypeStore prototypeStore;
  final SelfLearningEngine? selfLearningEngine;
  final LearningProgressStore progressStore;
  final OfflineTtsService ttsService;
  final bool cameraPermissionGranted;
  final VoidCallback? onStartPractice;
  final VoidCallback? onEndPractice;
  final VoidCallback? onPendingChanged;

  const LearnScreen({
    super.key,
    required this.cameraService,
    required this.backend,
    required this.vocabulary,
    required this.prototypeStore,
    this.selfLearningEngine,
    required this.progressStore,
    required this.ttsService,
    this.cameraPermissionGranted = true,
    this.onStartPractice,
    this.onEndPractice,
    this.onPendingChanged,
  });

  @override
  State<LearnScreen> createState() => _LearnScreenState();
}

class _LearnScreenState extends State<LearnScreen> {
  Future<void> _launchPractice(String title, List<String> signs) async {
    if (signs.isEmpty) return;
    widget.onStartPractice?.call();
    await Navigator.of(context).push(
      MaterialPageRoute<void>(
        builder: (_) => PracticeSessionScreen(
          title: title,
          signs: signs,
          cameraService: widget.cameraService,
          backend: widget.backend,
          vocabulary: widget.vocabulary,
          prototypeStore: widget.prototypeStore,
          selfLearningEngine: widget.selfLearningEngine,
          progressStore: widget.progressStore,
          ttsService: widget.ttsService,
          cameraPermissionGranted: widget.cameraPermissionGranted,
          onPendingChanged: widget.onPendingChanged,
        ),
      ),
    );
    widget.onEndPractice?.call();
    if (mounted) setState(() {});
  }

  void _openFullCatalog() {
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      builder: (_) => SignGuideSheet(
        vocabulary: widget.vocabulary,
        onSpeakExample: (text) =>
            widget.ttsService.speak(text, flush: true, ignoreMute: true),
        onPracticeSign: (sign) {
          Navigator.pop(context);
          _launchPractice('Práctica: $sign', [sign]);
        },
      ),
    );
  }

  IconData _moduleIcon(String name) {
    return switch (name) {
      'waving_hand' => Icons.waving_hand_rounded,
      'favorite' => Icons.volunteer_activism_rounded,
      'local_cafe' => Icons.local_cafe_rounded,
      'help' => Icons.help_outline_rounded,
      'groups' => Icons.groups_rounded,
      'mood' => Icons.mood_rounded,
      _ => Icons.sign_language_rounded,
    };
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final allSigns =
        widget.vocabulary.signEntries.map((e) => e.name).toList(growable: false);
    final totalSigns = allSigns.length;
    final masteredTotal = widget.progressStore.masteredCountIn(allSigns);
    final overallProgress = totalSigns > 0 ? masteredTotal / totalSigns : 0.0;
    final recommended = widget.progressStore.recommendedSigns(allSigns, count: 5);

    return SafeArea(
      child: Column(
        children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 12, 12, 8),
            child: Row(
              children: [
                Container(
                  padding: const EdgeInsets.all(8),
                  decoration: BoxDecoration(
                    color: scheme.primary.withValues(alpha: 0.16),
                    borderRadius: BorderRadius.circular(14),
                  ),
                  child: Icon(Icons.school_rounded,
                      color: scheme.primary, size: 20),
                ),
                const SizedBox(width: 10),
                Expanded(
                  child: Text(
                    'Aprender LSC',
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: Theme.of(context).textTheme.titleLarge?.copyWith(
                          fontWeight: FontWeight.w800,
                          letterSpacing: -0.3,
                        ),
                  ),
                ),
                if (widget.selfLearningEngine != null)
                  IconButton(
                    tooltip: 'Traducir Español → Muñeco 3D LSC',
                    onPressed: () {
                      showModalBottomSheet<void>(
                        context: context,
                        isScrollControlled: true,
                        showDragHandle: true,
                        builder: (_) => SpanishToLscSheet(
                          vocabulary: widget.vocabulary,
                          selfLearningEngine: widget.selfLearningEngine!,
                        ),
                      );
                    },
                    icon: const Icon(Icons.swap_horiz_rounded),
                  ),
                if (MediaQuery.sizeOf(context).width < 360)
                  IconButton(
                    tooltip: 'Diccionario',
                    onPressed: _openFullCatalog,
                    icon: const Icon(Icons.menu_book_rounded),
                  )
                else
                  FilledButton.tonalIcon(
                    onPressed: _openFullCatalog,
                    style: FilledButton.styleFrom(
                      padding: const EdgeInsets.symmetric(
                          horizontal: 12, vertical: 8),
                    ),
                    icon: const Icon(Icons.menu_book_rounded, size: 17),
                    label: const Text('Diccionario'),
                  ),
              ],
            ),
          ),
          Expanded(
            child: ListView(
              padding: const EdgeInsets.fromLTRB(16, 6, 16, 24),
              children: [
                // Progress summary & Quick Practice gradient hero card
                Container(
                  decoration: BoxDecoration(
                    gradient: LinearGradient(
                      begin: Alignment.topLeft,
                      end: Alignment.bottomRight,
                      colors: [
                        scheme.primary.withValues(alpha: 0.24),
                        scheme.secondary.withValues(alpha: 0.12),
                      ],
                    ),
                    borderRadius: BorderRadius.circular(24),
                    border: Border.all(
                      color: scheme.primary.withValues(alpha: 0.30),
                    ),
                  ),
                  child: Card(
                    elevation: 0,
                    color: Colors.transparent,
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(20),
                  ),
                  child: Padding(
                    padding: const EdgeInsets.all(16),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Row(
                          children: [
                            Expanded(
                              child: Column(
                                crossAxisAlignment: CrossAxisAlignment.start,
                                children: [
                                  Text(
                                    'Tu progreso en LSC',
                                    style: Theme.of(context)
                                        .textTheme
                                        .titleMedium
                                        ?.copyWith(fontWeight: FontWeight.w800),
                                  ),
                                  const SizedBox(height: 2),
                                  Text(
                                    '$masteredTotal de $totalSigns señas dominadas',
                                    style: Theme.of(context).textTheme.bodySmall,
                                  ),
                                ],
                              ),
                            ),
                            Container(
                              padding: const EdgeInsets.symmetric(
                                horizontal: 10,
                                vertical: 6,
                              ),
                              decoration: BoxDecoration(
                                color: scheme.surface.withValues(alpha: 0.85),
                                borderRadius: BorderRadius.circular(16),
                              ),
                              child: Row(
                                mainAxisSize: MainAxisSize.min,
                                children: [
                                  Icon(Icons.local_fire_department_rounded,
                                      size: 16, color: scheme.primary),
                                  const SizedBox(width: 4),
                                  Text(
                                    '${widget.progressStore.streakDays} días',
                                    style: Theme.of(context)
                                        .textTheme
                                        .labelMedium
                                        ?.copyWith(fontWeight: FontWeight.w700),
                                  ),
                                ],
                              ),
                            ),
                          ],
                        ),
                        const SizedBox(height: 10),
                        ClipRRect(
                          borderRadius: BorderRadius.circular(8),
                          child: LinearProgressIndicator(
                            value: overallProgress.clamp(0.0, 1.0),
                            minHeight: 8,
                            backgroundColor:
                                scheme.surface.withValues(alpha: 0.6),
                          ),
                        ),
                        const SizedBox(height: 14),
                        SizedBox(
                          width: double.infinity,
                          child: FilledButton.icon(
                            onPressed: recommended.isEmpty
                                ? null
                                : () => _launchPractice(
                                      'Práctica rápida',
                                      recommended,
                                    ),
                            icon: const Icon(Icons.play_arrow_rounded),
                            label: Text(
                              'Práctica rápida (${recommended.length} señas)',
                            ),
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
                ),
                const SizedBox(height: 18),
                Text(
                  'Lecciones por tema',
                  style: Theme.of(context)
                      .textTheme
                      .titleMedium
                      ?.copyWith(fontWeight: FontWeight.bold),
                ),
                const SizedBox(height: 10),
                for (final module in SignGuidesCatalog.modules)
                  _ModuleCard(
                    module: module,
                    icon: _moduleIcon(module.iconName),
                    progressStore: widget.progressStore,
                    onPracticeModule: () =>
                        _launchPractice(module.title, module.signs),
                    onPracticeSingleSign: (sign) =>
                        _launchPractice('Práctica: $sign', [sign]),
                  ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

class _ModuleCard extends StatelessWidget {
  final SignLearningModule module;
  final IconData icon;
  final LearningProgressStore progressStore;
  final VoidCallback onPracticeModule;
  final ValueChanged<String> onPracticeSingleSign;

  const _ModuleCard({
    required this.module,
    required this.icon,
    required this.progressStore,
    required this.onPracticeModule,
    required this.onPracticeSingleSign,
  });

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final mastered = progressStore.masteredCountIn(module.signs);
    final total = module.signs.length;
    final frac = progressStore.completionFor(module.signs);

    return Card(
      elevation: 0,
      margin: const EdgeInsets.only(bottom: 12),
      color: scheme.surfaceContainerLow,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(18),
        side: BorderSide(color: scheme.outlineVariant.withValues(alpha: 0.6)),
      ),
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                CircleAvatar(
                  backgroundColor: scheme.primaryContainer,
                  child: Icon(icon, color: scheme.onPrimaryContainer, size: 20),
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        module.title,
                        style: Theme.of(context)
                            .textTheme
                            .titleSmall
                            ?.copyWith(fontWeight: FontWeight.w800),
                      ),
                      Text(
                        module.subtitle,
                        style: Theme.of(context)
                            .textTheme
                            .bodySmall
                            ?.copyWith(color: scheme.onSurfaceVariant),
                      ),
                    ],
                  ),
                ),
                FilledButton.tonal(
                  onPressed: onPracticeModule,
                  style: FilledButton.styleFrom(
                    visualDensity: VisualDensity.compact,
                    padding: const EdgeInsets.symmetric(horizontal: 12),
                  ),
                  child: const Text('Practicar'),
                ),
              ],
            ),
            const SizedBox(height: 10),
            Row(
              children: [
                Expanded(
                  child: ClipRRect(
                    borderRadius: BorderRadius.circular(6),
                    child: LinearProgressIndicator(
                      value: frac.clamp(0.0, 1.0),
                      minHeight: 6,
                      backgroundColor: scheme.surfaceContainerHighest,
                    ),
                  ),
                ),
                const SizedBox(width: 10),
                Text(
                  '$mastered/$total',
                  style: Theme.of(context)
                      .textTheme
                      .labelSmall
                      ?.copyWith(fontWeight: FontWeight.bold),
                ),
              ],
            ),
            const SizedBox(height: 10),
            Wrap(
              spacing: 6,
              runSpacing: 6,
              children: [
                for (final sign in module.signs)
                  ActionChip(
                    visualDensity: VisualDensity.compact,
                    avatar: progressStore.isMastered(sign)
                        ? Icon(Icons.check_circle_rounded,
                            size: 16, color: Colors.green.shade700)
                        : null,
                    label: Text(sign, style: const TextStyle(fontSize: 12)),
                    onPressed: () => onPracticeSingleSign(sign),
                  ),
              ],
            ),
          ],
        ),
      ),
    );
  }
}
