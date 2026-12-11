/// Context presets for active vocabulary filtering.
///
/// Masking inactive classes during live translation reduces 51-way ambiguity
/// and boosts real-world recognition accuracy on mobile phones.
class SignContextPreset {
  final String id;
  final String name;
  final String subtitle;

  /// Null means all signs in the loaded model are active.
  final Set<String>? activeLabels;

  const SignContextPreset({
    required this.id,
    required this.name,
    required this.subtitle,
    required this.activeLabels,
  });

  static const List<SignContextPreset> defaults = [
    SignContextPreset(
      id: 'all',
      name: 'Todas (53)',
      subtitle: 'Vocabulario completo LSC50 + LSC5',
      activeLabels: null,
    ),
    SignContextPreset(
      id: 'cafe',
      name: 'Cafetería (8)',
      subtitle: 'Atención al cliente y pedidos frecuentes',
      activeLabels: {
        'Hola',
        'Buenos días',
        'Buenas tardes',
        '¿Qué necesitas?',
        'Café',
        'Aromática',
        'Gracias',
        'Con gusto',
      },
    ),
    SignContextPreset(
      id: 'essentials',
      name: 'Esenciales (12)',
      subtitle: 'Saludos, cortesía y necesidades básicas',
      activeLabels: {
        'Hola',
        'Buenos días',
        'Buenas tardes',
        'Buenas noches',
        'Gracias',
        'Por favor',
        'Perdón',
        'Permiso',
        'Bien',
        'Mal',
        'Hambre',
        'Adiós',
      },
    ),
    SignContextPreset(
      id: 'greetings',
      name: 'Saludos (11)',
      subtitle: 'Cortesía y conversación inicial',
      activeLabels: {
        'Hola',
        'Buenos días',
        'Buenas tardes',
        'Buenas noches',
        'Bienvenido',
        '¿Cómo estás?',
        'Gracias',
        'Con gusto',
        'Por favor',
        'Perdón',
        'Adiós',
      },
    ),
    SignContextPreset(
      id: 'questions',
      name: 'Preguntas (12)',
      subtitle: 'Preguntas frecuentes y pronombres',
      activeLabels: {
        '¿Qué?',
        '¿Cómo?',
        '¿Cuándo?',
        '¿Dónde?',
        '¿Quién?',
        '¿Por qué?',
        '¿Cómo estás?',
        'Nombre',
        'Yo',
        'Tú',
        'Ustedes',
        'Todos',
      },
    ),
    SignContextPreset(
      id: 'family',
      name: 'Familia y Sentir (14)',
      subtitle: 'Personas y estados de ánimo',
      activeLabels: {
        'Familia',
        'Hermano',
        'Abuelo',
        'Tío',
        'Niño',
        'Niña',
        'Hombre',
        'Mujer',
        'Feliz',
        'Contento',
        'Triste',
        'Aburrido',
        'Sentir',
        'Bien',
      },
    ),
  ];
}
