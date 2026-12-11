import 'dart:convert';

import 'package:flutter/services.dart';

class SignLabelEntry {
  final int index;
  final String name;
  final double threshold;

  const SignLabelEntry({
    required this.index,
    required this.name,
    required this.threshold,
  });

  factory SignLabelEntry.fromJson(Map<String, dynamic> json) => SignLabelEntry(
        index: (json['index'] as num).toInt(),
        name: json['name'] as String,
        threshold: (json['threshold'] as num?)?.toDouble() ?? 0.68,
      );
}

class SignGuideInfo {
  final String name;
  final String category;
  final String description;
  final String nonManualCue;

  const SignGuideInfo({
    required this.name,
    required this.category,
    required this.description,
    required this.nonManualCue,
  });
}

class SignVocabulary {
  final int version;
  final int sequenceLength;
  final int featureDim;
  final int noneIndex;
  final double defaultThreshold;
  final double minMargin;
  final bool useFaceFeatures;
  final List<SignLabelEntry> entries;

  const SignVocabulary({
    required this.version,
    required this.sequenceLength,
    required this.featureDim,
    required this.noneIndex,
    required this.defaultThreshold,
    required this.minMargin,
    this.useFaceFeatures = false,
    required this.entries,
  });

  List<SignLabelEntry> get signEntries =>
      entries.where((e) => e.index != noneIndex).toList(growable: false);

  String labelAt(int index) =>
      (index >= 0 && index < entries.length) ? entries[index].name : 'NINGUNA';

  double thresholdAt(int index) =>
      (index >= 0 && index < entries.length)
          ? entries[index].threshold
          : defaultThreshold;

  factory SignVocabulary.fromJson(Map<String, dynamic> json) {
    final rawLabels = (json['labels'] as List<dynamic>? ?? const []);
    return SignVocabulary(
      version: (json['version'] as num?)?.toInt() ?? 1,
      sequenceLength: (json['sequence_length'] as num?)?.toInt() ?? 48,
      featureDim: (json['feature_dim'] as num?)?.toInt() ?? 509,
      noneIndex: (json['none_index'] as num?)?.toInt() ?? 0,
      defaultThreshold: (json['default_threshold'] as num?)?.toDouble() ?? 0.50,
      minMargin: (json['min_margin'] as num?)?.toDouble() ?? 0.12,
      useFaceFeatures: (json['use_face_features'] as bool?) ?? false,
      entries: rawLabels
          .map((e) => SignLabelEntry.fromJson(e as Map<String, dynamic>))
          .toList(growable: false),
    );
  }

  static Future<SignVocabulary> loadFromAssets([
    String path = 'assets/ml/labels.json',
  ]) async {
    final text = await rootBundle.loadString(path);
    return SignVocabulary.fromJson(jsonDecode(text) as Map<String, dynamic>);
  }

  static const SignVocabulary fallbackDefault = SignVocabulary(
    version: 1,
    sequenceLength: 48,
    featureDim: 509,
    noneIndex: 0,
    defaultThreshold: 0.68,
    minMargin: 0.18,
    entries: [
      SignLabelEntry(index: 0, name: 'NINGUNA', threshold: 0.50),
      SignLabelEntry(index: 1, name: 'Ayuda', threshold: 0.68),
      SignLabelEntry(index: 2, name: 'Buenos días', threshold: 0.68),
      SignLabelEntry(index: 3, name: 'Gracias', threshold: 0.68),
      SignLabelEntry(index: 4, name: 'Hambre', threshold: 0.68),
      SignLabelEntry(index: 5, name: 'Por favor', threshold: 0.68),
    ],
  );

  /// Built-in LSC execution guides for initial vocabulary (extensible to LSC50).
  static const Map<String, SignGuideInfo> guides = {
    'Buenos días': SignGuideInfo(
      name: 'Buenos días',
      category: 'Saludos',
      description:
          'Lleva la mano dominante abierta desde el mentón hacia adelante y luego eleva el antebrazo describiendo un arco suave frente al torso.',
      nonManualCue: 'Expresión facial amable con ligera elevación de cejas.',
    ),
    'Hambre': SignGuideInfo(
      name: 'Hambre',
      category: 'Necesidades',
      description:
          'Con la mano dominante en forma de «C», deslízala verticalmente hacia abajo desde el centro del pecho hasta el estómago.',
      nonManualCue: 'Ligero fruncido de cejas y boca entreabierta expresiva.',
    ),
    'Gracias': SignGuideInfo(
      name: 'Gracias',
      category: 'Cortesía',
      description:
          'Toca suavemente el mentón con las yemas de la mano dominante extendida y llévala hacia adelante y abajo.',
      nonManualCue: 'Asentimiento leve de cabeza y sonrisa suave.',
    ),
    'Por favor': SignGuideInfo(
      name: 'Por favor',
      category: 'Cortesía',
      description:
          'Coloca la palma dominante abierta sobre el pecho y realiza un movimiento circular suave.',
      nonManualCue: 'Expresión cordial con cejas ligeramente elevadas.',
    ),
    'Ayuda': SignGuideInfo(
      name: 'Ayuda',
      category: 'Emergencia / Apoyo',
      description:
          'Apoya el puño cerrado de la mano dominante (pulgar arriba) sobre la palma abierta de la otra mano y eleva ambas juntas.',
      nonManualCue: 'Mirada atenta y cejas elevadas indicando solicitud.',
    ),
    'Café': SignGuideInfo(
      name: 'Café',
      category: 'Cafetería / Alimentos',
      description:
          'Coloca ambos puños cerrados uno sobre el otro frente al pecho y gira el superior en movimiento circular suave (como moler café).',
      nonManualCue: 'Expresión natural y cordial.',
    ),
    'Aromática': SignGuideInfo(
      name: 'Aromática',
      category: 'Cafetería / Alimentos',
      description:
          'Realiza el gesto de sostener una taza pequeña o bolsa de infusión llevando los dedos suavemente hacia los labios.',
      nonManualCue: 'Expresión amable y relajada.',
    ),
    '¿Qué necesitas?': SignGuideInfo(
      name: '¿Qué necesitas?',
      category: 'Atención / Diálogo',
      description:
          'Combina el gesto interrogativo con la mano dominante inclinada hacia adelante indicando ofrecimiento de ayuda.',
      nonManualCue: 'Cejas ligeramente fruncidas o elevadas en tono de pregunta.',
    ),
  };

  static SignGuideInfo guideFor(String label) {
    return guides[label] ??
        SignGuideInfo(
          name: label,
          category: 'Vocabulario LSC',
          description:
              'Ejecuta la seña «$label» frente al pecho manteniendo rostro, hombros y manos visibles dentro del encuadre.',
          nonManualCue: 'Acompaña con la expresión facial natural de la seña.',
        );
  }
}
