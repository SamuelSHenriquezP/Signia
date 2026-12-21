import 'package:flutter/material.dart';

import '../ml/avatar_pose_3d.dart';
import '../ml/fingerspelling_engine.dart';
import '../ml/self_learning_engine.dart';
import '../ml/sign_vocabulary.dart';
import '../speech/spanish_to_lsc_translator.dart';
import 'humanoid_avatar_3d.dart';

/// Bidirectional Spanish -> LSC 3D Avatar interpreter sheet.
///
/// Lets a hearing user type or pick a Spanish sentence and watch the 3D
/// Humanoid Avatar sign the complete continuous LSC sequence using the user's
/// own learned 3D variants (or standard LSC 3D references).
class SpanishToLscSheet extends StatefulWidget {
  final SignVocabulary vocabulary;
  final SelfLearningEngine selfLearningEngine;

  const SpanishToLscSheet({
    super.key,
    required this.vocabulary,
    required this.selfLearningEngine,
  });

  @override
  State<SpanishToLscSheet> createState() => _SpanishToLscSheetState();
}

class _SpanishToLscSheetState extends State<SpanishToLscSheet> {
  static const List<String> _quickExamples = [
    'Hola, ¿cómo estás?',
    'Quiero un café por favor',
    'Tengo mucha hambre',
    '¿Cuál es tu nombre?',
    'Buenos días, estoy feliz',
    'Muchas gracias, adiós',
  ];

  final _ctrl = TextEditingController(text: 'Hola, ¿cómo estás?');
  SpanishToLscResult _result =
      const SpanishToLscResult(glosses: [], unmatchedWords: []);
  AvatarClip3D? _sentenceClip;

  @override
  void initState() {
    super.initState();
    _translateAndBuildClip(_ctrl.text);
  }

  @override
  void dispose() {
    _ctrl.dispose();
    super.dispose();
  }

  void _translateAndBuildClip(String input) {
    final customLabels =
        widget.selfLearningEngine.prototypeStore.all.map((p) => p.label);
    final res = SpanishToLscTranslator.translate(
      input,
      vocabulary: widget.vocabulary,
      learnedPhrases: widget.selfLearningEngine.learnedPhrases,
      customLabels: customLabels,
    );

    AvatarClip3D? merged;
    final allClips = <AvatarClip3D>[];
    for (final tok in res.tokens) {
      if (tok.isFingerspelled) {
        allClips.add(FingerspellingEngine.buildWordClip(tok.text));
      } else {
        final refs = widget.selfLearningEngine.referenceClipsFor(tok.text);
        allClips.add(refs.length > 1 ? refs.last : refs.first);
      }
    }

    if (allClips.isNotEmpty) {
      merged = AvatarClip3D.concatenate(
        allClips,
        label: res.tokens
            .map((t) => t.isFingerspelled ? 'Deletreo:${t.text}' : t.text)
            .join(' → '),
        sourceTag: 'Español → LSC 3D',
      );
    }

    setState(() {
      _result = res;
      _sentenceClip = merged;
    });
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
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
                Icon(Icons.swap_horiz_rounded, color: scheme.primary),
                const SizedBox(width: 8),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        'Traductor Español → LSC 3D',
                        style: Theme.of(context)
                            .textTheme
                            .titleMedium
                            ?.copyWith(fontWeight: FontWeight.w800),
                      ),
                      Text(
                        'Escribe una frase y el muñeco 3D la seña completa',
                        style: Theme.of(context).textTheme.bodySmall,
                      ),
                    ],
                  ),
                ),
              ],
            ),
            const SizedBox(height: 12),

            TextField(
              controller: _ctrl,
              decoration: InputDecoration(
                hintText: 'Ej.: Hola, quiero un café por favor...',
                border: const OutlineInputBorder(),
                isDense: true,
                suffixIcon: IconButton(
                  tooltip: 'Traducir a LSC 3D',
                  icon: const Icon(Icons.send_rounded),
                  onPressed: () => _translateAndBuildClip(_ctrl.text),
                ),
              ),
              onSubmitted: _translateAndBuildClip,
            ),
            const SizedBox(height: 8),

            // Quick example chips
            SingleChildScrollView(
              scrollDirection: Axis.horizontal,
              child: Row(
                children: [
                  for (final ex in _quickExamples)
                    Padding(
                      padding: const EdgeInsets.only(right: 6),
                      child: ActionChip(
                        visualDensity: VisualDensity.compact,
                        label: Text(ex, style: const TextStyle(fontSize: 11.5)),
                        onPressed: () {
                          _ctrl.text = ex;
                          _translateAndBuildClip(ex);
                        },
                      ),
                    ),
                ],
              ),
            ),
            const SizedBox(height: 12),

            if (_sentenceClip != null) ...[
              HumanoidAvatar3D(
                key: ValueKey(_sentenceClip!.label),
                clips: [_sentenceClip!],
                height: 245,
              ),
              const SizedBox(height: 10),
              Wrap(
                spacing: 6,
                runSpacing: 6,
                children: [
                  for (final g in _result.glosses)
                    Chip(
                      visualDensity: VisualDensity.compact,
                      avatar: Icon(Icons.sign_language_rounded,
                          size: 15, color: scheme.primary),
                      label: Text(g),
                    ),
                ],
              ),
            ] else
              Card(
                elevation: 0,
                color: scheme.surfaceContainerLow,
                child: const Padding(
                  padding: EdgeInsets.all(16),
                  child: Text(
                    'Escribe palabras del vocabulario LSC (ej. Hola, Gracias, Café, Hambre, Familia, ¿Cómo estás?) para ver al muñeco 3D señarlas.',
                  ),
                ),
              ),

            if (_result.unmatchedWords.isNotEmpty) ...[
              const SizedBox(height: 8),
              Text(
                'Deletreadas automáticamente en Dactilología 3D: ${_result.unmatchedWords.join(", ")}',
                style: Theme.of(context)
                    .textTheme
                    .bodySmall
                    ?.copyWith(color: scheme.primary, fontWeight: FontWeight.w600),
              ),
            ],
          ],
        ),
      ),
    );
  }
}
