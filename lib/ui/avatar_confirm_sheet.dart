import 'package:flutter/material.dart';

import '../camera/holistic_frame.dart';
import '../ml/avatar_pose_3d.dart';
import '../ml/avatar_to_machine_trainer.dart';
import '../ml/self_learning_engine.dart';
import '../ml/sign_vocabulary.dart';
import 'humanoid_avatar_3d.dart';

/// Interactive confirmation & self-learning sheet powered by [HumanoidAvatar3D].
///
/// Replays the exact 3D gesture captured from the user alongside the standard
/// LSC 3D reference, letting the user:
/// 1. Confirm the sign (smartly learning a new variant if distinct)
/// 2. Correct the sign meaning (updating variants + confusion priors)
/// 3. Teach a custom natural-Spanish meaning for a multi-sign sequence
class AvatarConfirmSheet extends StatefulWidget {
  final String predictedLabel;
  final AvatarClip3D? capturedClip;
  final List<HolisticFrame>? capturedRawFrames;
  final List<double>? capturedEmbedding;
  final List<String> currentPhraseGlosses;
  final String currentComposedPhrase;
  final SignVocabulary vocabulary;
  final SelfLearningEngine selfLearningEngine;
  final bool isUnknownGesture;
  final ValueChanged<String>? onLabelCorrected;
  final ValueChanged<String>? onPhraseLearned;
  final VoidCallback? onLearnedChanged;

  const AvatarConfirmSheet({
    super.key,
    required this.predictedLabel,
    required this.capturedClip,
    this.capturedRawFrames,
    required this.capturedEmbedding,
    required this.currentPhraseGlosses,
    required this.currentComposedPhrase,
    required this.vocabulary,
    required this.selfLearningEngine,
    this.isUnknownGesture = false,
    this.onLabelCorrected,
    this.onPhraseLearned,
    this.onLearnedChanged,
  });

  @override
  State<AvatarConfirmSheet> createState() => _AvatarConfirmSheetState();
}

class _AvatarConfirmSheetState extends State<AvatarConfirmSheet> {
  bool _showCorrectionPicker = true;
  String? _selectedCorrection;
  final _customSignCtrl = TextEditingController();
  late final TextEditingController _phraseMeaningCtrl;
  bool _saving = false;

  @override
  void initState() {
    super.initState();
    _phraseMeaningCtrl = TextEditingController(
      text: widget.currentComposedPhrase,
    );
  }

  @override
  void dispose() {
    _customSignCtrl.dispose();
    _phraseMeaningCtrl.dispose();
    super.dispose();
  }

  Future<void> _confirmAsPredicted() async {
    setState(() => _saving = true);
    final res = await widget.selfLearningEngine.confirmOrCorrectSign(
      confirmedLabel: widget.predictedLabel,
      predictedLabel: widget.predictedLabel,
      embedding: widget.capturedEmbedding,
      capturedClip: widget.capturedClip,
      rawFrames: widget.capturedRawFrames,
      feedbackType: 'confirmed',
    );
    widget.onLearnedChanged?.call();
    if (!mounted) return;
    Navigator.pop(context);
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(
          res.addedNewVariant
              ? '¡Nueva variante aprendida para «${res.label}» (${res.totalVariants} variantes)!'
              : 'Confirmado «${res.label}» · modelo reforzado.',
        ),
      ),
    );
  }

  String get _correction {
    final custom = _customSignCtrl.text.trim();
    return custom.isNotEmpty ? custom : _selectedCorrection ?? '';
  }

  Future<void> _saveCorrection() async {
    final actual = _correction;
    if (actual.isEmpty || _saving) return;

    setState(() => _saving = true);
    final res = await widget.selfLearningEngine.confirmOrCorrectSign(
      confirmedLabel: actual,
      predictedLabel: widget.isUnknownGesture ? null : widget.predictedLabel,
      embedding: widget.capturedEmbedding,
      capturedClip: widget.capturedClip,
      rawFrames: widget.capturedRawFrames,
      feedbackType: widget.isUnknownGesture ? 'taught_unknown' : 'corrected',
    );
    if (!mounted) return;
    widget.onLabelCorrected?.call(actual);
    widget.onLearnedChanged?.call();
    Navigator.pop(context);
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(
          widget.isUnknownGesture
              ? 'IA aprendió «${res.label}» (${res.totalSamples} reps).'
              : 'Corregido y aprendido «${res.label}» (${res.totalSamples} reps).',
        ),
      ),
    );
  }

  Future<void> _savePhraseMeaning() async {
    final meaning = _phraseMeaningCtrl.text.trim();
    if (meaning.isEmpty || widget.currentPhraseGlosses.length < 2) return;
    setState(() => _saving = true);
    await widget.selfLearningEngine.learnPhrase(
      widget.currentPhraseGlosses,
      meaning,
    );
    if (!mounted) return;
    widget.onPhraseLearned?.call(meaning);
    widget.onLearnedChanged?.call();
    Navigator.pop(context);
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(
          'Secuencia aprendida: ${widget.currentPhraseGlosses.join(" + ")} → «$meaning»',
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final signNames =
        widget.vocabulary.signEntries
            .map((e) => e.name)
            .where((name) =>
                widget.isUnknownGesture || name != widget.predictedLabel)
            .toSet()
            .toList()
          ..sort();
    final clips = <AvatarClip3D>[
      if (widget.capturedClip != null) widget.capturedClip!,
      if (!_showCorrectionPicker && !widget.isUnknownGesture)
        ...widget.selfLearningEngine.referenceClipsFor(widget.predictedLabel),
    ];

    return Padding(
      padding: EdgeInsets.only(
        bottom: MediaQuery.of(context).viewInsets.bottom,
      ),
      child: SingleChildScrollView(
        padding: const EdgeInsets.fromLTRB(20, 4, 20, 24),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Row(
              children: [
                Icon(Icons.psychology_alt_rounded, color: scheme.primary),
                const SizedBox(width: 8),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        widget.isUnknownGesture
                            ? 'Enseñar seña a la IA'
                            : (_showCorrectionPicker
                                ? 'Corregir seña'
                                : 'Revisar gesto'),
                        style: Theme.of(context).textTheme.titleMedium
                            ?.copyWith(fontWeight: FontWeight.w800),
                      ),
                      Text(
                        widget.isUnknownGesture
                            ? 'Dile a Signia qué seña hiciste para aprenderla al instante'
                            : 'Signia entendió «${widget.predictedLabel}»',
                        style: Theme.of(context).textTheme.bodySmall
                            ?.copyWith(color: scheme.primary),
                      ),
                    ],
                  ),
                ),
              ],
            ),
            const SizedBox(height: 12),

            // Interactive 3D Humanoid replaying captured gesture + standard reference
            if (!_showCorrectionPicker)
              HumanoidAvatar3D(
                clips: clips,
                height: 225,
                onTrainMachineFromClip: (clip) async {
                  final targetLabel = widget.predictedLabel;
                  final labeledClip = AvatarClip3D(
                    label: targetLabel,
                    sourceTag: clip.sourceTag,
                    frames: clip.frames,
                  );
                  final report =
                      await AvatarToMachineTrainer.trainFromAvatarClip(
                        clip: labeledClip,
                        prototypeStore:
                            widget.selfLearningEngine.prototypeStore,
                        useFaceFeatures: widget.vocabulary.useFaceFeatures,
                        targetLength: widget.vocabulary.sequenceLength,
                      );
                  await widget.selfLearningEngine.confirmOrCorrectSign(
                    confirmedLabel: targetLabel,
                    predictedLabel: widget.predictedLabel,
                    capturedClip: labeledClip,
                  );
                  widget.onLearnedChanged?.call();
                  if (!context.mounted) return;
                  ScaffoldMessenger.of(context).showSnackBar(
                    SnackBar(
                      content: Text(
                        'Muñeco 3D entrenó a la IA con ${report.generatedVariants} variantes para «${report.label}» (${report.computeMs} ms).',
                      ),
                    ),
                  );
                },
              ),
            const SizedBox(height: 12),

            if (!_showCorrectionPicker) ...[
              Row(
                children: [
                  Expanded(
                    child: FilledButton.icon(
                      onPressed: _saving ? null : _confirmAsPredicted,
                      icon: const Icon(Icons.check_circle_rounded),
                      label: const Text('Confirmar'),
                    ),
                  ),
                  const SizedBox(width: 10),
                  OutlinedButton.icon(
                    onPressed: _saving
                        ? null
                        : () => setState(() => _showCorrectionPicker = true),
                    icon: const Icon(Icons.edit_rounded, size: 18),
                    label: const Text('Corregir'),
                  ),
                ],
              ),
            ] else ...[
              DropdownButtonFormField<String>(
                initialValue: _selectedCorrection,
                isExpanded: true,
                menuMaxHeight: 340,
                decoration: const InputDecoration(
                  labelText: '¿Qué seña hiciste?',
                  border: OutlineInputBorder(),
                  isDense: true,
                ),
                items: signNames
                    .map((s) => DropdownMenuItem(value: s, child: Text(s)))
                    .toList(),
                onChanged: _saving
                    ? null
                    : (v) {
                        _customSignCtrl.clear();
                        setState(() => _selectedCorrection = v);
                      },
              ),
              const SizedBox(height: 10),
              TextField(
                controller: _customSignCtrl,
                enabled: !_saving,
                onChanged: (_) => setState(() {}),
                decoration: const InputDecoration(
                  labelText: 'O escribe la palabra',
                  hintText: 'Ej.: Agua, Ayuda, Casa...',
                  border: OutlineInputBorder(),
                  isDense: true,
                ),
              ),
              const SizedBox(height: 10),
              Wrap(
                alignment: WrapAlignment.spaceBetween,
                children: [
                  TextButton(
                    onPressed: _saving
                        ? null
                        : () => setState(() => _showCorrectionPicker = false),
                    child: const Text('Ver gesto'),
                  ),
                  FilledButton.icon(
                    onPressed:
                        _saving ||
                            _correction.isEmpty ||
                            (!widget.isUnknownGesture &&
                                _correction == widget.predictedLabel)
                        ? null
                        : _saveCorrection,
                    icon: const Icon(Icons.check_rounded, size: 18),
                    label: const Text('Guardar'),
                  ),
                ],
              ),
            ],

            // Multi-sign sequence meaning teaching
            if (!_showCorrectionPicker &&
                widget.currentPhraseGlosses.length >= 2) ...[
              const SizedBox(height: 16),
              const Divider(),
              const SizedBox(height: 8),
              Text(
                'Secuencia detectada (${widget.currentPhraseGlosses.join(" + ")})',
                style: Theme.of(context).textTheme.labelLarge
                    ?.copyWith(fontWeight: FontWeight.bold),
              ),
              const SizedBox(height: 6),
              TextField(
                controller: _phraseMeaningCtrl,
                decoration: const InputDecoration(
                  labelText: '¿Qué significa esta secuencia completa?',
                  hintText: 'Ej.: Hola, me regalas un café por favor',
                  border: OutlineInputBorder(),
                  isDense: true,
                ),
              ),
              const SizedBox(height: 8),
              Align(
                alignment: Alignment.centerRight,
                child: FilledButton.tonalIcon(
                  onPressed: _saving ? null : _savePhraseMeaning,
                  icon: const Icon(Icons.library_add_check_rounded, size: 18),
                  label: const Text('Enseñar frase a la IA'),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}
