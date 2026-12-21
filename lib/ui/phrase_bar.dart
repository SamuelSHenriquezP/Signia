import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

/// Live editable phrase builder with speech, repeat, undo, copy, and clear actions.
class PhraseBar extends StatelessWidget {
  final TextEditingController controller;
  final VoidCallback onSpeakPhrase;
  final VoidCallback onRepeatLast;
  final VoidCallback onDeleteLast;
  final VoidCallback onClear;
  final bool hasWords;
  final ValueChanged<String>? onChanged;

  const PhraseBar({
    super.key,
    required this.controller,
    required this.onSpeakPhrase,
    required this.onRepeatLast,
    required this.onDeleteLast,
    required this.onClear,
    required this.hasWords,
    this.onChanged,
  });

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        TextField(
          controller: controller,
          onChanged: onChanged,
          maxLines: 2,
          minLines: 1,
          style: Theme.of(context).textTheme.bodyLarge?.copyWith(
                fontWeight: FontWeight.w500,
              ),
          decoration: InputDecoration(
            hintText: 'Las señas reconocidas aparecerán aquí...',
            filled: true,
            fillColor: scheme.surfaceContainerHighest.withValues(alpha: 0.65),
            contentPadding:
                const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
            border: OutlineInputBorder(
              borderRadius: BorderRadius.circular(14),
              borderSide: BorderSide.none,
            ),
          ),
        ),
        const SizedBox(height: 8),
        Wrap(
          spacing: 6,
          runSpacing: 6,
          children: [
            FilledButton.tonalIcon(
              onPressed: hasWords ? onSpeakPhrase : null,
              icon: const Icon(Icons.volume_up_rounded, size: 18),
              label: const Text('Leer frase'),
            ),
            OutlinedButton.icon(
              onPressed: hasWords ? onRepeatLast : null,
              icon: const Icon(Icons.replay_rounded, size: 18),
              label: const Text('Repetir'),
            ),
            IconButton.outlined(
              tooltip: 'Borrar última palabra',
              onPressed: hasWords ? onDeleteLast : null,
              icon: const Icon(Icons.backspace_outlined, size: 18),
            ),
            IconButton.outlined(
              tooltip: 'Copiar al portapapeles',
              onPressed: hasWords
                  ? () async {
                      await Clipboard.setData(
                        ClipboardData(text: controller.text.trim()),
                      );
                      if (context.mounted) {
                        ScaffoldMessenger.of(context).showSnackBar(
                          const SnackBar(
                            content: Text('Frase copiada al portapapeles'),
                            duration: Duration(seconds: 1),
                          ),
                        );
                      }
                    }
                  : null,
              icon: const Icon(Icons.copy_rounded, size: 18),
            ),
            IconButton.outlined(
              tooltip: 'Limpiar frase',
              onPressed: hasWords ? onClear : null,
              icon: const Icon(Icons.delete_outline_rounded, size: 18),
            ),
          ],
        ),
      ],
    );
  }
}
