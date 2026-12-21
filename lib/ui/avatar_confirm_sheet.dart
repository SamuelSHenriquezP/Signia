import 'package:flutter/material.dart';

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
  final List<double>? capturedEmbedding;
  final List<String> currentPhraseGlosses;
  final String currentComposedPhrase;
  final SignVocabulary vocabulary;
  final SelfLearningEngine selfLearningEngine;
  final ValueChanged<String>? onLabelCorrected;
  final ValueChanged<String>? onPhraseLearned;
  final VoidCallback? onLearnedChanged;

  const AvatarConfirmSheet({
    super.key,
    required this.predictedLabel,
    required this.capturedClip,
    required this.capturedEmbedding,
    required this.currentPhraseGlosses,
    required this.currentComposedPhrase,
    required this.vocabulary,
    required this.selfLearningEngine,
    this.onLabelCorrected,
    this.onPhraseLearned,
    this.onLearnedChanged,
  });

  @override
  State<AvatarConfirmSheet> createState() => _AvatarConfirmSheetState();
}

class _AvatarConfirmSheetState extends State<AvatarConfirmSheet> {
  bool _showCorrectionPicker = false;
  late String _selectedCorrection;
  final _customSignCtrl = TextEditingController();
  late final TextEditingController _phraseMeaningCtrl;
  bool _saving = false;

  @override
  void initState() {
    super.initState();
    final signs = widget.vocabulary.signEntries.map((e) => e.name).toList();
    _selectedCorrection = signs.contains(widget.predictedLabel)
        ? widget.predictedLabel
        : (signs.isNotEmpty ? signs.first : widget.predictedLabel);
    _phraseMeaningCtrl =
        TextEditingController(text: widget.currentComposedPhrase);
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

  Future<void> _saveCorrection() async {
    final custom = _customSignCtrl.text.trim();
    final actual = custom.isNotEmpty ? custom : _selectedCorrection;
    if (actual.isEmpty) return;

    setState(() => _saving = true);
    final res = await widget.selfLearningEngine.confirmOrCorrectSign(
      confirmedLabel: actual,
      predictedLabel: widget.predictedLabel,
      embedding: widget.capturedEmbedding,
      capturedClip: widget.capturedClip,
    );
    widget.onLabelCorrected?.call(actual);
    widget.onLearnedChanged?.call();
    if (!mounted) return;
    Navigator.pop(context);
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(
          '¡Aprendido! Este gesto ahora se reconoce como «${res.label}» (${res.totalVariants} variantes).',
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
    widget.onPhraseLearned?.call(meaning);
    widget.onLearnedChanged?.call();
    if (!mounted) return;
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
    final signNames = widget.vocabulary.signEntries.map((e) => e.name).toList();
    final clips = <AvatarClip3D>[
      if (widget.capturedClip != null) widget.capturedClip!,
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
                        'Confirmar con Muñeco 3D',
                        style: Theme.of(context)
                            .textTheme
                            .titleMedium
                            ?.copyWith(fontWeight: FontWeight.w800),
                      ),
                      Text(
                        'Significado interpretado: «${widget.predictedLabel}»',
                        style: Theme.of(context)
                            .textTheme
                            .bodySmall
                            ?.copyWith(color: scheme.primary),
                      ),
                    ],
                  ),
                ),
              ],
            ),
            const SizedBox(height: 12),

            // Interactive 3D Humanoid replaying captured gesture + standard reference
            HumanoidAvatar3D(
              clips: clips,
              height: 225,
              onTrainMachineFromClip: (clip) async {
                final custom = _customSignCtrl.text.trim();
                final targetLabel = _showCorrectionPicker
                    ? (custom.isNotEmpty ? custom : _selectedCorrection)
                    : widget.predictedLabel;
                final labeledClip = AvatarClip3D(
                  label: targetLabel,
                  sourceTag: clip.sourceTag,
                  frames: clip.frames,
                );
                final report = await AvatarToMachineTrainer.trainFromAvatarClip(
                  clip: labeledClip,
                  prototypeStore: widget.selfLearningEngine.prototypeStore,
                  useFaceFeatures: widget.vocabulary.useFaceFeatures,
                  targetLength: widget.vocabulary.sequenceLength,
                );
                await widget.selfLearningEngine.confirmOrCorrectSign(
                  confirmedLabel: targetLabel,
                  predictedLabel: widget.predictedLabel,
                  capturedClip: labeledClip,
                );
                if (targetLabel != widget.predictedLabel) {
                  widget.onLabelCorrected?.call(targetLabel);
                }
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
                      label: const Text('Sí, aprender variante'),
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
                initialValue: signNames.contains(_selectedCorrection)
                    ? _selectedCorrection
                    : signNames.first,
                decoration: const InputDecoration(
                  labelText: '¿Qué seña hiciste realmente?',
                  border: OutlineInputBorder(),
                  isDense: true,
                ),
                items: signNames
                    .map((s) => DropdownMenuItem(value: s, child: Text(s)))
                    .toList(),
                onChanged: (v) {
                  if (v != null) setState(() => _selectedCorrection = v);
                },
              ),
              const SizedBox(height: 10),
              TextField(
                controller: _customSignCtrl,
                decoration: const InputDecoration(
                  labelText: 'O escribe un significado nuevo (opcional)',
                  hintText: 'Ej.: Agua, Ayuda, Casa...',
                  border: OutlineInputBorder(),
                  isDense: true,
                ),
              ),
              const SizedBox(height: 10),
              Row(
                children: [
                  TextButton(
                    onPressed: () =>
                        setState(() => _showCorrectionPicker = false),
                    child: const Text('Volver'),
                  ),
                  const Spacer(),
                  FilledButton.icon(
                    onPressed: _saving ? null : _saveCorrection,
                    icon: const Icon(Icons.auto_awesome_rounded, size: 18),
                    label: const Text('Guardar corrección'),
                  ),
                ],
              ),
            ],

            // Multi-sign sequence meaning teaching
            if (widget.currentPhraseGlosses.length >= 2) ...[
              const SizedBox(height: 16),
              const Divider(),
              const SizedBox(height: 8),
              Text(
                'Secuencia detectada (${widget.currentPhraseGlosses.join(" + ")})',
                style: Theme.of(context)
                    .textTheme
                    .labelLarge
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
