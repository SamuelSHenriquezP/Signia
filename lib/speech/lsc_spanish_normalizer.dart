/// Lightweight 100% offline LSC gloss-to-natural-Spanish normalizer.
///
/// Colombian Sign Language (LSC) frequently uses topic-comment or
/// Subject-Object-Verb ordering without conjugated auxiliaries (e.g.,
/// "Yo Hambre Mucho" -> "Tengo mucha hambre"). This normalizer preserves
/// unknown words and formats punctuation cleanly for offline TTS.
class LscSpanishNormalizer {
  LscSpanishNormalizer._();

  static final List<_Rule> _rules = [
    _Rule(['yo', 'hambre', 'mucho'], 'Tengo mucha hambre'),
    _Rule(['yo', 'hambre', 'poco'], 'Tengo poca hambre'),
    _Rule(['yo', 'hambre'], 'Tengo hambre'),
    _Rule(['hambre', 'mucho'], 'Tengo mucha hambre'),
    _Rule(['yo', 'feliz'], 'Estoy feliz'),
    _Rule(['yo', 'contento'], 'Estoy contento'),
    _Rule(['yo', 'triste'], 'Estoy triste'),
    _Rule(['yo', 'aburrido'], 'Estoy aburrido'),
    _Rule(['yo', 'bien'], 'Estoy bien'),
    _Rule(['yo', 'mal'], 'Estoy mal'),
    _Rule(['yo', 'más o menos'], 'Estoy más o menos'),
    _Rule(['tú', 'nombre', '¿qué?'], '¿Cuál es tu nombre?'),
    _Rule(['tú', '¿cómo estás?'], '¿Cómo estás?'),
    _Rule(['yo', 'trabajar'], 'Voy a trabajar'),
    _Rule(['yo', 'comer'], 'Quiero comer'),
    _Rule(['buenos días', '¿cómo estás?'], 'Buenos días, ¿cómo estás?'),
    _Rule(['buenas tardes', '¿cómo estás?'], 'Buenas tardes, ¿cómo estás?'),
    _Rule(['buenas noches', '¿cómo estás?'], 'Buenas noches, ¿cómo estás?'),
    _Rule(['hola', '¿cómo estás?'], 'Hola, ¿cómo estás?'),
    _Rule(['gracias', 'por favor'], 'Muchas gracias, por favor'),
  ];

  static String normalize(List<String> glosses) {
    final cleaned = glosses
        .map((g) => g.trim())
        .where((g) => g.isNotEmpty)
        .toList(growable: false);
    if (cleaned.isEmpty) return '';

    final lower = cleaned.map((g) => g.toLowerCase()).toList(growable: false);
    final outTokens = <String>[];
    int i = 0;

    while (i < cleaned.length) {
      bool matched = false;
      for (final rule in _rules) {
        final len = rule.pattern.length;
        if (i + len <= lower.length) {
          bool ok = true;
          for (int k = 0; k < len; k++) {
            if (lower[i + k] != rule.pattern[k]) {
              ok = false;
              break;
            }
          }
          if (ok) {
            outTokens.add(rule.replacement);
            i += len;
            matched = true;
            break;
          }
        }
      }
      if (!matched) {
        outTokens.add(cleaned[i]);
        i++;
      }
    }

    final joined = outTokens.join(' ');
    if (joined.isEmpty) return '';
    return joined[0].toUpperCase() + joined.substring(1);
  }
}

class _Rule {
  final List<String> pattern;
  final String replacement;

  const _Rule(this.pattern, this.replacement);
}
