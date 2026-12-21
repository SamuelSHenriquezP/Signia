import 'package:flutter/material.dart';

import '../ml/sign_vocabulary.dart';

/// Modal catalog & execution guide for all signs supported by the active model.
class SignGuideSheet extends StatefulWidget {
  final SignVocabulary vocabulary;
  final ValueChanged<String>? onSpeakExample;
  final ValueChanged<String>? onPracticeSign;

  const SignGuideSheet({
    super.key,
    required this.vocabulary,
    this.onSpeakExample,
    this.onPracticeSign,
  });

  @override
  State<SignGuideSheet> createState() => _SignGuideSheetState();
}

class _SignGuideSheetState extends State<SignGuideSheet> {
  String _query = '';

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final allSigns = widget.vocabulary.signEntries;
    final filtered = _query.trim().isEmpty
        ? allSigns
        : allSigns
            .where((e) =>
                e.name.toLowerCase().contains(_query.trim().toLowerCase()))
            .toList(growable: false);

    return DraggableScrollableSheet(
      expand: false,
      initialChildSize: 0.72,
      minChildSize: 0.45,
      maxChildSize: 0.92,
      builder: (context, scrollController) {
        return Column(
          children: [
            const SizedBox(height: 8),
            Container(
              width: 40,
              height: 4,
              decoration: BoxDecoration(
                color: scheme.outlineVariant,
                borderRadius: BorderRadius.circular(2),
              ),
            ),
            Padding(
              padding: const EdgeInsets.fromLTRB(20, 14, 20, 8),
              child: Row(
                children: [
                  Icon(Icons.sign_language_rounded, color: scheme.primary),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          'Guía de Señas LSC',
                          style: Theme.of(context)
                              .textTheme
                              .titleLarge
                              ?.copyWith(fontWeight: FontWeight.bold),
                        ),
                        Text(
                          '${allSigns.length} señas activas en el modelo offline',
                          style: Theme.of(context).textTheme.bodySmall,
                        ),
                      ],
                    ),
                  ),
                ],
              ),
            ),
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 6),
              child: TextField(
                onChanged: (v) => setState(() => _query = v),
                decoration: InputDecoration(
                  prefixIcon: const Icon(Icons.search_rounded),
                  hintText: 'Buscar seña...',
                  isDense: true,
                  filled: true,
                  border: OutlineInputBorder(
                    borderRadius: BorderRadius.circular(14),
                    borderSide: BorderSide.none,
                  ),
                ),
              ),
            ),
            Expanded(
              child: ListView.separated(
                controller: scrollController,
                padding: const EdgeInsets.fromLTRB(20, 8, 20, 24),
                itemCount: filtered.length,
                separatorBuilder: (_, _) => const SizedBox(height: 10),
                itemBuilder: (context, index) {
                  final entry = filtered[index];
                  final info = SignVocabulary.guideFor(entry.name);
                  return Card(
                    elevation: 0,
                    color: scheme.surfaceContainerLow,
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(16),
                      side: BorderSide(color: scheme.outlineVariant),
                    ),
                    child: Padding(
                      padding: const EdgeInsets.all(14),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Row(
                            children: [
                              Expanded(
                                child: Text(
                                  info.name,
                                  style: Theme.of(context)
                                      .textTheme
                                      .titleMedium
                                      ?.copyWith(fontWeight: FontWeight.w700),
                                ),
                              ),
                              Chip(
                                label: Text(info.category),
                                visualDensity: VisualDensity.compact,
                              ),
                              if (widget.onPracticeSign != null)
                                IconButton(
                                  tooltip: 'Practicar con cámara',
                                  onPressed: () =>
                                      widget.onPracticeSign!(info.name),
                                  icon: const Icon(Icons.play_circle_outline_rounded),
                                ),
                              if (widget.onSpeakExample != null)
                                IconButton(
                                  tooltip: 'Escuchar pronunciación',
                                  onPressed: () =>
                                      widget.onSpeakExample!(info.name),
                                  icon: const Icon(Icons.volume_up_rounded),
                                ),
                            ],
                          ),
                          const SizedBox(height: 6),
                          Text(
                            info.description,
                            style: Theme.of(context).textTheme.bodyMedium,
                          ),
                          const SizedBox(height: 6),
                          Row(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Icon(
                                Icons.face_retouching_natural_rounded,
                                size: 16,
                                color: scheme.secondary,
                              ),
                              const SizedBox(width: 6),
                              Expanded(
                                child: Text(
                                  'RNM: ${info.nonManualCue}',
                                  style: Theme.of(context)
                                      .textTheme
                                      .bodySmall
                                      ?.copyWith(color: scheme.secondary),
                                ),
                              ),
                            ],
                          ),
                          if (info.tip.isNotEmpty) ...[
                            const SizedBox(height: 4),
                            Row(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Icon(
                                  Icons.lightbulb_outline_rounded,
                                  size: 16,
                                  color: scheme.tertiary,
                                ),
                                const SizedBox(width: 6),
                                Expanded(
                                  child: Text(
                                    'Tip: ${info.tip}',
                                    style: Theme.of(context)
                                        .textTheme
                                        .bodySmall
                                        ?.copyWith(color: scheme.tertiary),
                                  ),
                                ),
                              ],
                            ),
                          ],
                        ],
                      ),
                    ),
                  );
                },
              ),
            ),
          ],
        );
      },
    );
  }
}
