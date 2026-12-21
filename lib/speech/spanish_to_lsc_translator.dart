import '../ml/self_learning_engine.dart';
import '../ml/sign_vocabulary.dart';

class LscToken {
  final String text;
  final bool isFingerspelled;

  const LscToken({required this.text, this.isFingerspelled = false});
}

class SpanishToLscResult {
  final List<String> glosses;
  final List<String> unmatchedWords;

  /// Exact ordered sequence combining vocabulary signs and fingerspelled words
  /// in the natural position they appeared in the Spanish sentence.
  final List<LscToken> tokens;

  const SpanishToLscResult({
    required this.glosses,
    required this.unmatchedWords,
    this.tokens = const [],
  });

  bool get isEmpty => tokens.isEmpty && glosses.isEmpty;
}

/// 100% offline Spanish-to-LSC gloss translator enabling bidirectional
/// communication (Hearing person types Spanish -> 3D Humanoid Avatar signs LSC).
class SpanishToLscTranslator {
  SpanishToLscTranslator._();

  static const List<({String pattern, List<String> glosses})> _phraseRules = [
    (pattern: 'tengo mucha hambre', glosses: ['Yo', 'Hambre', 'Mucho']),
    (pattern: 'tengo poca hambre', glosses: ['Yo', 'Hambre', 'Poco']),
    (pattern: 'tengo hambre', glosses: ['Yo', 'Hambre']),
    (pattern: 'quiero un cafe por favor', glosses: ['Yo', 'Café', 'Por favor']),
    (pattern: 'quiero una aromatica por favor', glosses: ['Yo', 'Aromática', 'Por favor']),
    (pattern: 'un cafe por favor', glosses: ['Café', 'Por favor']),
    (pattern: 'una aromatica por favor', glosses: ['Aromática', 'Por favor']),
    (pattern: 'quiero cafe', glosses: ['Yo', 'Café']),
    (pattern: 'quiero aromatica', glosses: ['Yo', 'Aromática']),
    (pattern: 'quiero comer', glosses: ['Yo', 'Comer']),
    (pattern: 'voy a trabajar', glosses: ['Yo', 'Trabajar']),
    (pattern: 'me siento feliz', glosses: ['Yo', 'Sentir', 'Feliz']),
    (pattern: 'me siento contento', glosses: ['Yo', 'Sentir', 'Contento']),
    (pattern: 'me siento triste', glosses: ['Yo', 'Sentir', 'Triste']),
    (pattern: 'me siento aburrido', glosses: ['Yo', 'Sentir', 'Aburrido']),
    (pattern: 'me siento bien', glosses: ['Yo', 'Sentir', 'Bien']),
    (pattern: 'me siento mal', glosses: ['Yo', 'Sentir', 'Mal']),
    (pattern: 'estoy muy feliz', glosses: ['Yo', 'Feliz', 'Mucho']),
    (pattern: 'estoy feliz', glosses: ['Yo', 'Feliz']),
    (pattern: 'estoy contento', glosses: ['Yo', 'Contento']),
    (pattern: 'estoy triste', glosses: ['Yo', 'Triste']),
    (pattern: 'estoy aburrido', glosses: ['Yo', 'Aburrido']),
    (pattern: 'estoy bien', glosses: ['Yo', 'Bien']),
    (pattern: 'estoy mal', glosses: ['Yo', 'Mal']),
    (pattern: 'cual es tu nombre', glosses: ['Tú', 'Nombre', '¿Qué?']),
    (pattern: 'como te llamas', glosses: ['Tú', 'Nombre', '¿Qué?']),
    (pattern: 'donde trabajas', glosses: ['¿Dónde?', 'Trabajar', 'Tú']),
    (pattern: 'donde vives', glosses: ['¿Dónde?', 'Vivir', 'Tú']),
    (pattern: 'muchas gracias', glosses: ['Gracias', 'Mucho']),
    (pattern: 'que necesitas', glosses: ['¿Qué necesitas?']),
    (pattern: 'como estas', glosses: ['¿Cómo estás?']),
    (pattern: 'buenos dias', glosses: ['Buenos días']),
    (pattern: 'buenas tardes', glosses: ['Buenas tardes']),
    (pattern: 'buenas noches', glosses: ['Buenas noches']),
    (pattern: 'por favor', glosses: ['Por favor']),
    (pattern: 'con gusto', glosses: ['Con gusto']),
    (pattern: 'mas o menos', glosses: ['Más o menos']),
    (pattern: 'por que', glosses: ['¿Por qué?']),
  ];

  static const Set<String> _stopWords = {
    'el', 'la', 'los', 'las', 'un', 'una', 'unos', 'unas', 'de', 'del',
    'a', 'al', 'y', 'o', 'en', 'es', 'son', 'me', 'te', 'se', 'mi', 'tu',
    'su', 'muy', 'que', 'para', 'con',
  };

  /// Translates [spanishText] into ordered LSC glosses playable by [HumanoidAvatar3D].
  static SpanishToLscResult translate(
    String spanishText, {
    required SignVocabulary vocabulary,
    List<LearnedPhraseRule> learnedPhrases = const [],
    Iterable<String> customLabels = const [],
  }) {
    final normInput = _normalize(spanishText);
    if (normInput.isEmpty) {
      return const SpanishToLscResult(glosses: [], unmatchedWords: []);
    }

    // Build normalized lookup table of all known vocabulary + custom signs
    final knownLookup = <String, String>{};
    for (final entry in vocabulary.signEntries) {
      knownLookup[_normalize(entry.name)] = entry.name;
    }
    for (final custom in customLabels) {
      final k = _normalize(custom);
      if (k.isNotEmpty) knownLookup[k] = custom.trim();
    }

    // Build combined phrase rules: user-learned reverse rules first, then built-ins
    final allPhraseRules = <({List<String> tokens, List<String> glosses})>[
      for (final lp in learnedPhrases)
        if (_normalize(lp.meaning).isNotEmpty)
          (tokens: _tokenize(lp.meaning), glosses: lp.glosses),
      for (final pr in _phraseRules)
        (tokens: _tokenize(pr.pattern), glosses: pr.glosses),
    ]..sort((a, b) => b.tokens.length.compareTo(a.tokens.length));

    final words = _tokenize(spanishText);
    final outGlosses = <String>[];
    final unmatched = <String>[];
    final orderedTokens = <LscToken>[];
    int i = 0;

    while (i < words.length) {
      bool matched = false;

      // 1. Multi-word phrase rules (longest first)
      for (final rule in allPhraseRules) {
        final len = rule.tokens.length;
        if (len > 0 && i + len <= words.length) {
          bool ok = true;
          for (int k = 0; k < len; k++) {
            if (words[i + k] != rule.tokens[k]) {
              ok = false;
              break;
            }
          }
          if (ok) {
            outGlosses.addAll(rule.glosses);
            for (final g in rule.glosses) {
              orderedTokens.add(LscToken(text: g));
            }
            i += len;
            matched = true;
            break;
          }
        }
      }
      if (matched) continue;

      // 2. Direct 2-word or 1-word lookup against vocabulary & custom signs
      if (i + 1 < words.length) {
        final pair = '${words[i]} ${words[i + 1]}';
        final hit = knownLookup[pair];
        if (hit != null) {
          outGlosses.add(hit);
          orderedTokens.add(LscToken(text: hit));
          i += 2;
          continue;
        }
      }

      final single = words[i];
      final directHit = knownLookup[single];
      if (directHit != null) {
        outGlosses.add(directHit);
        orderedTokens.add(LscToken(text: directHit));
      } else if (!_stopWords.contains(single)) {
        unmatched.add(single);
        orderedTokens.add(LscToken(text: single, isFingerspelled: true));
      }
      i++;
    }

    return SpanishToLscResult(
      glosses: outGlosses,
      unmatchedWords: unmatched,
      tokens: orderedTokens,
    );
  }

  static List<String> _tokenize(String text) {
    final norm = _normalize(text);
    if (norm.isEmpty) return const [];
    return norm.split(RegExp(r'\s+')).where((w) => w.isNotEmpty).toList();
  }

  static String _normalize(String input) {
    final lower = input.toLowerCase();
    final replaced = lower
        .replaceAll('á', 'a')
        .replaceAll('é', 'e')
        .replaceAll('í', 'i')
        .replaceAll('ó', 'o')
        .replaceAll('ú', 'u')
        .replaceAll('ü', 'u')
        .replaceAll('ñ', 'n');
    return replaced.replaceAll(RegExp(r'[^a-z0-9\s]'), ' ').trim();
  }
}
