import '../ml/rnm_grammar_detector.dart';
import '../ml/self_learning_engine.dart';

/// Smart 100% offline LSC gloss-sequence to natural Spanish composer.
///
/// Handles continuous multi-sign LSC sequences:
/// 1. Priority matching against user-taught [LearnedPhraseRule] sequences
/// 2. Rich LSC topic-comment & SOV rules (greetings, cafe orders, emotions,
///    questions, negations, intensifiers, and subject-verb agreement)
/// 3. Clean capitalization and clause punctuation for natural offline TTS.
class LscSpanishNormalizer {
  LscSpanishNormalizer._();

  static final List<_Rule> _rules = [
    // 3+ gloss compound patterns (longest first)
    _Rule(['hola', 'buenos días', '¿cómo estás?'], 'Hola, buenos días, ¿cómo estás?'),
    _Rule(['yo', 'hambre', 'mucho'], 'Tengo mucha hambre'),
    _Rule(['yo', 'hambre', 'poco'], 'Tengo poca hambre'),
    _Rule(['yo', 'café', 'por favor'], 'Quiero un café, por favor'),
    _Rule(['yo', 'aromática', 'por favor'], 'Quiero una aromática, por favor'),
    _Rule(['yo', 'comer', 'mucho'], 'Quiero comer mucho'),
    _Rule(['yo', 'sentir', 'feliz'], 'Me siento feliz'),
    _Rule(['yo', 'sentir', 'contento'], 'Me siento contento'),
    _Rule(['yo', 'sentir', 'triste'], 'Me siento triste'),
    _Rule(['yo', 'sentir', 'aburrido'], 'Me siento aburrido'),
    _Rule(['yo', 'sentir', 'bien'], 'Me siento bien'),
    _Rule(['yo', 'sentir', 'mal'], 'Me siento mal'),
    _Rule(['yo', 'nunca', 'aburrido'], 'Nunca estoy aburrido'),
    _Rule(['yo', 'nunca', 'triste'], 'Nunca estoy triste'),
    _Rule(['yo', 'feliz', 'mucho'], 'Estoy muy feliz'),
    _Rule(['yo', 'triste', 'mucho'], 'Estoy muy triste'),
    _Rule(['yo', 'bien', 'gracias'], 'Estoy bien, gracias'),
    _Rule(['tú', 'nombre', '¿qué?'], '¿Cuál es tu nombre?'),
    _Rule(['¿cómo?', 'nombre', 'tú'], '¿Cómo te llamas?'),
    _Rule(['¿dónde?', 'trabajar', 'tú'], '¿Dónde trabajas?'),
    _Rule(['tú', '¿dónde?', 'trabajar'], '¿Dónde trabajas?'),
    _Rule(['¿dónde?', 'vivir', 'tú'], '¿Dónde vives?'),
    _Rule(['tú', '¿dónde?', 'vivir'], '¿Dónde vives?'),
    _Rule(['familia', 'yo', 'bien'], 'Mi familia y yo estamos bien'),
    _Rule(['familia', 'yo', 'feliz'], 'Mi familia y yo estamos felices'),
    _Rule(['gracias', 'con gusto', 'adiós'], 'Muchas gracias, con gusto, adiós'),

    // 2-gloss compound patterns
    _Rule(['yo', 'hambre'], 'Tengo hambre'),
    _Rule(['hambre', 'mucho'], 'Tengo mucha hambre'),
    _Rule(['hambre', 'poco'], 'Tengo poca hambre'),
    _Rule(['café', 'por favor'], 'Un café, por favor'),
    _Rule(['aromática', 'por favor'], 'Una aromática, por favor'),
    _Rule(['café', 'mucho'], 'Mucho café'),
    _Rule(['yo', 'feliz'], 'Estoy feliz'),
    _Rule(['yo', 'contento'], 'Estoy contento'),
    _Rule(['yo', 'triste'], 'Estoy triste'),
    _Rule(['yo', 'aburrido'], 'Estoy aburrido'),
    _Rule(['yo', 'bien'], 'Estoy bien'),
    _Rule(['yo', 'mal'], 'Estoy mal'),
    _Rule(['yo', 'más o menos'], 'Estoy más o menos'),
    _Rule(['yo', 'juicioso'], 'Soy juicioso'),
    _Rule(['tú', 'bien'], 'Estás bien'),
    _Rule(['tú', 'feliz'], 'Estás feliz'),
    _Rule(['tú', '¿cómo estás?'], '¿Cómo estás?'),
    _Rule(['ustedes', 'bien'], 'Ustedes están bien'),
    _Rule(['ustedes', '¿cómo estás?'], '¿Cómo están ustedes?'),
    _Rule(['todos', 'bien'], 'Todos estamos bien'),
    _Rule(['todos', 'feliz'], 'Todos estamos felices'),
    _Rule(['yo', 'trabajar'], 'Voy a trabajar'),
    _Rule(['yo', 'comer'], 'Quiero comer'),
    _Rule(['yo', 'vivir'], 'Yo vivo aquí'),
    _Rule(['yo', 'café'], 'Quiero café'),
    _Rule(['yo', 'aromática'], 'Quiero aromática'),
    _Rule(['buenos días', '¿cómo estás?'], 'Buenos días, ¿cómo estás?'),
    _Rule(['buenas tardes', '¿cómo estás?'], 'Buenas tardes, ¿cómo estás?'),
    _Rule(['buenas noches', '¿cómo estás?'], 'Buenas noches, ¿cómo estás?'),
    _Rule(['hola', '¿cómo estás?'], 'Hola, ¿cómo estás?'),
    _Rule(['hola', 'buenos días'], 'Hola, buenos días'),
    _Rule(['hola', 'buenas tardes'], 'Hola, buenas tardes'),
    _Rule(['hola', 'buenas noches'], 'Hola, buenas noches'),
    _Rule(['hola', 'bienvenido'], 'Hola, bienvenido'),
    _Rule(['gracias', 'por favor'], 'Muchas gracias, por favor'),
    _Rule(['gracias', 'mucho'], 'Muchas gracias'),
    _Rule(['perdón', 'permiso'], 'Perdón, con permiso'),
    _Rule(['bien', 'gracias'], 'Bien, gracias'),
    _Rule(['mal', 'triste'], 'Estoy mal y triste'),
    _Rule(['¿qué?', 'comer'], '¿Qué vamos a comer?'),
    _Rule(['¿cuándo?', 'comer'], '¿Cuándo comemos?'),
    _Rule(['¿dónde?', 'trabajar'], '¿Dónde trabajas?'),
    _Rule(['¿dónde?', 'vivir'], '¿Dónde vives?'),
    _Rule(['¿quién?', 'tú'], '¿Quién eres tú?'),
    _Rule(['¿por qué?', 'triste'], '¿Por qué estás triste?'),
    _Rule(['¿por qué?', 'mal'], '¿Por qué estás mal?'),
  ];

  static final RegExp _singleLetterRe = RegExp(r'^[A-Za-zÑñ]$');

  static List<String> _collapseFingerspelledRuns(List<String> tokens) {
    if (tokens.length < 2) return tokens;
    final out = <String>[];
    int i = 0;
    while (i < tokens.length) {
      if (_singleLetterRe.hasMatch(tokens[i])) {
        final buf = StringBuffer(tokens[i].toUpperCase());
        int j = i + 1;
        while (j < tokens.length && _singleLetterRe.hasMatch(tokens[j])) {
          buf.write(tokens[j].toLowerCase());
          j++;
        }
        out.add(buf.toString());
        i = j;
      } else {
        out.add(tokens[i]);
        i++;
      }
    }
    return out;
  }

  static String normalize(
    List<String> glosses, {
    List<LearnedPhraseRule> learnedPhrases = const [],
    RnmCue rnmCue = RnmCue.neutral,
  }) {
    final cleaned = _collapseFingerspelledRuns(
      glosses
          .map((g) => g.trim())
          .where((g) => g.isNotEmpty)
          .toList(growable: false),
    );
    if (cleaned.isEmpty) return '';

    final lower = cleaned.map((g) => g.toLowerCase()).toList(growable: false);

    // Sort user-learned phrases longest-first so specific multi-sign meanings win
    final sortedUserRules = List<LearnedPhraseRule>.from(learnedPhrases)
      ..sort((a, b) => b.glosses.length.compareTo(a.glosses.length));

    final outTokens = <String>[];
    int i = 0;

    while (i < cleaned.length) {
      bool matched = false;

      // 1. User-taught compound phrase rules first
      for (final rule in sortedUserRules) {
        final len = rule.glosses.length;
        if (len >= 2 && i + len <= lower.length) {
          bool ok = true;
          for (int k = 0; k < len; k++) {
            if (lower[i + k] != rule.glosses[k].trim().toLowerCase()) {
              ok = false;
              break;
            }
          }
          if (ok) {
            outTokens.add(rule.meaning);
            i += len;
            matched = true;
            break;
          }
        }
      }
      if (matched) continue;

      // 2. Built-in LSC grammar rules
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

    var sentence = outTokens.join(' ');
    if (sentence.isEmpty) return '';
    sentence = sentence[0].toUpperCase() + sentence.substring(1);

    // Apply live Non-Manual Marker (RNM) grammar
    final lowerSentence = sentence.toLowerCase();
    if (rnmCue == RnmCue.negation &&
        !lowerSentence.startsWith('no ') &&
        !lowerSentence.startsWith('nunca')) {
      sentence = 'No ${sentence[0].toLowerCase()}${sentence.substring(1)}';
    } else if (rnmCue == RnmCue.question && !sentence.contains('¿')) {
      final cleanEnd = sentence.endsWith('?')
          ? sentence.substring(0, sentence.length - 1)
          : sentence;
      sentence = '¿$cleanEnd?';
    }

    return sentence;
  }
}

class _Rule {
  final List<String> pattern;
  final String replacement;

  const _Rule(this.pattern, this.replacement);
}
