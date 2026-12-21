import 'sign_vocabulary.dart';

/// Thematic learning module grouping LSC signs into progressive lessons.
class SignLearningModule {
  final String id;
  final String title;
  final String subtitle;
  final String iconName;
  final List<String> signs;

  const SignLearningModule({
    required this.id,
    required this.title,
    required this.subtitle,
    required this.iconName,
    required this.signs,
  });
}

/// Complete execution guide catalog for all 53 LSC50 + LSC5 signs.
class SignGuidesCatalog {
  SignGuidesCatalog._();

  static const List<SignLearningModule> modules = [
    SignLearningModule(
      id: 'greetings',
      title: 'Saludos y Despedidas',
      subtitle: 'Empieza cualquier conversación en LSC',
      iconName: 'waving_hand',
      signs: [
        'Hola',
        'Buenos días',
        'Buenas tardes',
        'Buenas noches',
        'Bienvenido',
        '¿Cómo estás?',
        'Adiós',
      ],
    ),
    SignLearningModule(
      id: 'courtesy',
      title: 'Cortesía y Esenciales',
      subtitle: 'Expresiones clave de respeto y trato diario',
      iconName: 'favorite',
      signs: [
        'Gracias',
        'Por favor',
        'Con gusto',
        'Perdón',
        'Permiso',
        'Bien',
        'Mal',
        'Más o menos',
      ],
    ),
    SignLearningModule(
      id: 'cafe',
      title: 'Cafetería y Comida',
      subtitle: 'Pedidos frecuentes y necesidades básicas',
      iconName: 'local_cafe',
      signs: [
        '¿Qué necesitas?',
        'Café',
        'Aromática',
        'Hambre',
        'Comer',
      ],
    ),
    SignLearningModule(
      id: 'questions',
      title: 'Preguntas y Pronombres',
      subtitle: 'Diálogo interactivo y referencias personales',
      iconName: 'help',
      signs: [
        '¿Qué?',
        '¿Cómo?',
        '¿Cuándo?',
        '¿Dónde?',
        '¿Quién?',
        '¿Por qué?',
        'Nombre',
        'Yo',
        'Tú',
        'Ustedes',
        'Todos',
      ],
    ),
    SignLearningModule(
      id: 'family',
      title: 'Familia y Personas',
      subtitle: 'Vocabulario sobre vínculos y personas',
      iconName: 'groups',
      signs: [
        'Familia',
        'Abuelo',
        'Tío',
        'Hermano',
        'Hombre',
        'Mujer',
        'Niño',
        'Niña',
        'Personas',
      ],
    ),
    SignLearningModule(
      id: 'emotions_actions',
      title: 'Emociones, Acciones y Cantidad',
      subtitle: 'Cómo te sientes, qué haces y en qué medida',
      iconName: 'mood',
      signs: [
        'Feliz',
        'Contento',
        'Triste',
        'Aburrido',
        'Sentir',
        'Juicioso',
        'Trabajar',
        'Vivir',
        'Seña',
        'Mucho',
        'Poco',
        'Nunca',
        'Diferente',
      ],
    ),
  ];

  static const Map<String, SignGuideInfo> guides = {
    'Hola': SignGuideInfo(
      name: 'Hola',
      category: 'Saludos',
      difficulty: 1,
      description:
          'Eleva la mano dominante abierta a la altura de la sien o junto al rostro y agítala suavemente de lado a lado.',
      nonManualCue: 'Sonrisa natural y contacto visual abierto.',
      tip: 'Mantén la palma mirando hacia la cámara sin cubrir el rostro.',
    ),
    'Buenos días': SignGuideInfo(
      name: 'Buenos días',
      category: 'Saludos',
      difficulty: 1,
      description:
          'Lleva la mano dominante abierta desde el mentón hacia adelante y luego eleva el antebrazo describiendo un arco suave frente al torso.',
      nonManualCue: 'Expresión facial amable con ligera elevación de cejas.',
      tip: 'Haz el movimiento continuo y pausado dentro del encuadre.',
    ),
    'Buenas tardes': SignGuideInfo(
      name: 'Buenas tardes',
      category: 'Saludos',
      difficulty: 2,
      description:
          'Inicia con la mano dominante desde el mentón hacia adelante («bueno») y luego inclina el antebrazo diagonalmente hacia abajo frente al pecho.',
      nonManualCue: 'Expresión cordial y leve asentimiento.',
      tip: 'Marca claramente el cambio entre la primera y segunda parte.',
    ),
    'Buenas noches': SignGuideInfo(
      name: 'Buenas noches',
      category: 'Saludos',
      difficulty: 2,
      description:
          'Realiza «bueno» desde el mentón y luego cruza o baja suavemente la mano dominante sobre el dorso de la mano base indicando el cierre del día.',
      nonManualCue: 'Expresión tranquila y relajada.',
      tip: 'Mantén ambas manos visibles frente al pecho.',
    ),
    'Bienvenido': SignGuideInfo(
      name: 'Bienvenido',
      category: 'Saludos',
      difficulty: 1,
      description:
          'Extiende la mano dominante abierta hacia afuera y tráela con un arco amplio y acogedor hacia tu torso.',
      nonManualCue: 'Sonrisa cálida y ligera inclinación hacia adelante.',
      tip: 'Evita sacar la mano del borde lateral de la cámara.',
    ),
    '¿Cómo estás?': SignGuideInfo(
      name: '¿Cómo estás?',
      category: 'Saludos',
      difficulty: 2,
      description:
          'Con ambas manos curvadas frente al pecho (dorso con dorso), gíralas suavemente hacia arriba abriendo las palmas en gesto de consulta.',
      nonManualCue: 'Cejas ligeramente fruncidas o elevadas en tono interrogativo.',
      tip: 'Haz el giro a la altura del pecho, bien centrado.',
    ),
    'Adiós': SignGuideInfo(
      name: 'Adiós',
      category: 'Saludos',
      difficulty: 1,
      description:
          'Eleva la mano dominante abierta al costado del hombro y flexiona los dedos o agita la palma suavemente despidiéndote.',
      nonManualCue: 'Sonrisa suave y ligero movimiento de cabeza.',
      tip: 'Sostén el movimiento al menos 1 segundo para que la ventana lo capture.',
    ),
    'Gracias': SignGuideInfo(
      name: 'Gracias',
      category: 'Cortesía',
      difficulty: 1,
      description:
          'Toca suavemente el mentón con las yemas de la mano dominante extendida y llévala hacia adelante y abajo en un solo trazo.',
      nonManualCue: 'Asentimiento leve de cabeza y sonrisa suave.',
      tip: 'No tapes completamente la boca al iniciar; roza el mentón.',
    ),
    'Por favor': SignGuideInfo(
      name: 'Por favor',
      category: 'Cortesía',
      difficulty: 1,
      description:
          'Coloca la palma dominante abierta sobre el centro del pecho y realiza un movimiento circular suave.',
      nonManualCue: 'Expresión cordial con cejas ligeramente elevadas.',
      tip: 'Completa al menos un círculo amplio y claro sobre el pecho.',
    ),
    'Con gusto': SignGuideInfo(
      name: 'Con gusto',
      category: 'Cortesía',
      difficulty: 1,
      description:
          'Apoya la palma abierta sobre el pecho y deslízala suavemente en círculo o hacia adelante mostrando disposición.',
      nonManualCue: 'Sonrisa amable y asentimiento cordial.',
      tip: 'Asegúrate de que el torso y el hombro estén bien encuadrados.',
    ),
    'Perdón': SignGuideInfo(
      name: 'Perdón',
      category: 'Cortesía',
      difficulty: 2,
      description:
          'Con el puño cerrado (o mano en configuración de disculpa) sobre el pecho, realiza un pequeño movimiento circular o suave roce en el mentón.',
      nonManualCue: 'Cejas levemente juntas y expresión de arrepentimiento.',
      tip: 'Mantén los dedos visibles de perfil para diferenciarlo de «Por favor».',
    ),
    'Permiso': SignGuideInfo(
      name: 'Permiso',
      category: 'Cortesía',
      difficulty: 2,
      description:
          'Con la palma base abierta hacia arriba, desliza las yemas de la mano dominante hacia adelante sobre ella con suavidad.',
      nonManualCue: 'Expresión atenta y respetuosa.',
      tip: 'Separa ligeramente las manos del torso para que la cámara vea ambas.',
    ),
    'Bien': SignGuideInfo(
      name: 'Bien',
      category: 'Cortesía',
      difficulty: 1,
      description:
          'Lleva los dedos de la mano dominante desde el mentón hacia adelante en un movimiento firme y limpio (o pulgar arriba según variante).',
      nonManualCue: 'Asentimiento afirmativo y expresión positiva.',
      tip: 'Realiza el trazo claro y sostén brevemente el final.',
    ),
    'Mal': SignGuideInfo(
      name: 'Mal',
      category: 'Cortesía',
      difficulty: 1,
      description:
          'Desde el mentón, gira la mano dominante hacia afuera y abajo volteando la palma hacia el suelo.',
      nonManualCue: 'Ligero gesto negativo de cabeza y cejas fruncidas.',
      tip: 'Marca bien el giro de la muñeca al bajar la mano.',
    ),
    'Más o menos': SignGuideInfo(
      name: 'Más o menos',
      category: 'Cortesía',
      difficulty: 1,
      description:
          'Extiende la mano dominante horizontal con la palma hacia abajo frente al pecho y balancéala suavemente de lado a lado.',
      nonManualCue: 'Expresión neutra o leve inclinación de cabeza.',
      tip: 'Haz 2 balanceos claros manteniendo los dedos extendidos.',
    ),
    'Ayuda': SignGuideInfo(
      name: 'Ayuda',
      category: 'Cortesía',
      difficulty: 1,
      description:
          'Apoya el puño cerrado de la mano dominante (pulgar arriba) sobre la palma abierta de la otra mano y eleva ambas juntas.',
      nonManualCue: 'Mirada atenta y cejas elevadas indicando solicitud.',
      tip: 'Sube ambas manos en bloque frente al pecho.',
    ),
    '¿Qué necesitas?': SignGuideInfo(
      name: '¿Qué necesitas?',
      category: 'Cafetería',
      difficulty: 2,
      description:
          'Combina el gesto interrogativo con la mano dominante inclinada hacia adelante ofreciendo asistencia.',
      nonManualCue: 'Cejas fruncidas o elevadas en tono de pregunta amable.',
      tip: 'Mantén la mano dentro del centro de la pantalla.',
    ),
    'Café': SignGuideInfo(
      name: 'Café',
      category: 'Cafetería',
      difficulty: 1,
      description:
          'Coloca ambos puños cerrados uno sobre el otro frente al pecho y gira el superior en movimiento circular suave (como moler café).',
      nonManualCue: 'Expresión natural y cordial.',
      tip: 'Haz al menos dos giros continuos frente al centro del pecho.',
    ),
    'Aromática': SignGuideInfo(
      name: 'Aromática',
      category: 'Cafetería',
      difficulty: 2,
      description:
          'Realiza el gesto de sostener una taza pequeña o bolsa de infusión llevando los dedos suavemente hacia los labios.',
      nonManualCue: 'Expresión amable y relajada.',
      tip: 'Evita bloquear los ojos con el antebrazo.',
    ),
    'Hambre': SignGuideInfo(
      name: 'Hambre',
      category: 'Cafetería',
      difficulty: 1,
      description:
          'Con la mano dominante en forma de «C», deslízala verticalmente hacia abajo desde el centro del pecho hasta el estómago.',
      nonManualCue: 'Ligero fruncido de cejas y boca entreabierta expresiva.',
      tip: 'Asegúrate de que el recorrido vertical sea bien visible.',
    ),
    'Comer': SignGuideInfo(
      name: 'Comer',
      category: 'Cafetería',
      difficulty: 1,
      description:
          'Junta las yemas de los dedos de la mano dominante en pico y llévalas repetidamente hacia la boca dos veces.',
      nonManualCue: 'Expresión natural mirando hacia adelante.',
      tip: 'Deja un pequeño espacio frente a los labios para no ocultar los dedos.',
    ),
    '¿Qué?': SignGuideInfo(
      name: '¿Qué?',
      category: 'Preguntas',
      difficulty: 2,
      description:
          'Con las palmas abiertas hacia arriba frente al torso (o índice en movimiento lateral corto), abre ligeramente las manos en gesto interrogativo.',
      nonManualCue: 'Cejas fruncidas y cabeza ligeramente inclinada hacia adelante.',
      tip: 'Sostén la apertura de las manos brevemente al final.',
    ),
    '¿Cómo?': SignGuideInfo(
      name: '¿Cómo?',
      category: 'Preguntas',
      difficulty: 2,
      description:
          'Junta los dorsos de ambas manos curvadas frente al pecho y rótalas hacia afuera hasta quedar con las palmas hacia arriba.',
      nonManualCue: 'Cejas fruncidas en expresión de pregunta.',
      tip: 'Mantén los codos cerca del cuerpo para mejor encuadre.',
    ),
    '¿Cuándo?': SignGuideInfo(
      name: '¿Cuándo?',
      category: 'Preguntas',
      difficulty: 2,
      description:
          'Con el índice de la mano base apuntando arriba, describe un círculo con el índice dominante alrededor y toca la punta.',
      nonManualCue: 'Cejas fruncidas y mirada directa.',
      tip: 'Separa claramente ambos dedos índices para que MediaPipe los distinga.',
    ),
    '¿Dónde?': SignGuideInfo(
      name: '¿Dónde?',
      category: 'Preguntas',
      difficulty: 1,
      description:
          'Levanta el dedo índice dominante a la altura del pecho y agítalo suavemente de izquierda a derecha.',
      nonManualCue: 'Cejas fruncidas buscando ubicación.',
      tip: 'Mantén los demás dedos bien cerrados para resaltar el índice.',
    ),
    '¿Quién?': SignGuideInfo(
      name: '¿Quién?',
      category: 'Preguntas',
      difficulty: 2,
      description:
          'Coloca el pulgar o índice cerca del mentón y mueve el dedo índice con pequeños toques o un leve giro frente a la barbilla.',
      nonManualCue: 'Cejas fruncidas y labios ligeramente fruncidos.',
      tip: 'No cubras completamente el mentón; mantén la mano ligeramente de lado.',
    ),
    '¿Por qué?': SignGuideInfo(
      name: '¿Por qué?',
      category: 'Preguntas',
      difficulty: 2,
      description:
          'Toca la frente con los dedos extendidos y llévalos hacia adelante cambiando a configuración de pregunta frente al rostro.',
      nonManualCue: 'Cejas marcadamente fruncidas e inclinación sutil de cabeza.',
      tip: 'Haz el recorrido desde la frente hacia afuera de forma clara.',
    ),
    'Nombre': SignGuideInfo(
      name: 'Nombre',
      category: 'Preguntas',
      difficulty: 2,
      description:
          'Con los dedos índice y medio extendidos de ambas manos (forma de «H»/«U»), golpea suavemente los dedos dominantes sobre los de la mano base dos veces.',
      nonManualCue: 'Expresión neutra o interrogativa según la frase.',
      tip: 'Coloca ambas manos frente al pecho con buena iluminación.',
    ),
    'Yo': SignGuideInfo(
      name: 'Yo',
      category: 'Pronombres',
      difficulty: 1,
      description:
          'Señala directamente al centro de tu pecho con el dedo índice dominante.',
      nonManualCue: 'Expresión neutra y mirada directa.',
      tip: 'Mantén el índice apuntando al pecho ~0.8 segundos.',
    ),
    'Tú': SignGuideInfo(
      name: 'Tú',
      category: 'Pronombres',
      difficulty: 1,
      description:
          'Señala hacia adelante (hacia la cámara/interlocutor) con el dedo índice dominante.',
      nonManualCue: 'Contacto visual directo.',
      tip: 'Inclina ligeramente el brazo para que la cámara vea la silueta del índice.',
    ),
    'Ustedes': SignGuideInfo(
      name: 'Ustedes',
      category: 'Pronombres',
      difficulty: 1,
      description:
          'Señala hacia adelante con el índice dominante describiendo un arco horizontal de izquierda a derecha abarcando a varias personas.',
      nonManualCue: 'Mirada acompañando el arco de lado a lado.',
      tip: 'Haz el arco amplio y fluido frente al pecho.',
    ),
    'Todos': SignGuideInfo(
      name: 'Todos',
      category: 'Pronombres',
      difficulty: 2,
      description:
          'Con la mano base abierta al frente, rodea con la mano dominante haciendo un círculo amplio hasta juntar ambas palmas.',
      nonManualCue: 'Expresión incluyente y abierta.',
      tip: 'Mantén el círculo dentro de la zona del torso.',
    ),
    'Familia': SignGuideInfo(
      name: 'Familia',
      category: 'Familia',
      difficulty: 2,
      description:
          'Con ambas manos en configuración «F» (pulgar e índice unidos), júntalas al frente y sepáralas trazando un círculo hasta unir los meñiques al frente.',
      nonManualCue: 'Expresión cálida y amable.',
      tip: 'Traza el círculo completo de manera simétrica.',
    ),
    'Abuelo': SignGuideInfo(
      name: 'Abuelo',
      category: 'Familia',
      difficulty: 2,
      description:
          'Con la mano dominante abierta, toca la frente con el pulgar (zona masculina) y desplaza la mano hacia adelante en dos pequeños arcos.',
      nonManualCue: 'Expresión respetuosa y cercana.',
      tip: 'Marca los dos pequeños arcos hacia adelante claramente.',
    ),
    'Tío': SignGuideInfo(
      name: 'Tío',
      category: 'Familia',
      difficulty: 2,
      description:
          'Coloca la mano dominante en configuración de la letra junto a la sien o costado de la frente y realiza un pequeño giro o sacudida corta.',
      nonManualCue: 'Expresión neutra.',
      tip: 'Mantén la mano ligeramente separada de la sien para mejor lectura.',
    ),
    'Hermano': SignGuideInfo(
      name: 'Hermano',
      category: 'Familia',
      difficulty: 2,
      description:
          'Lleva los dedos índice extendidos de ambas manos frente al pecho y júntalos paralelamente (o desde la frente hacia el mismo nivel).',
      nonManualCue: 'Expresión amigable.',
      tip: 'Alinea ambos dedos frente al centro del pecho.',
    ),
    'Hombre': SignGuideInfo(
      name: 'Hombre',
      category: 'Familia',
      difficulty: 1,
      description:
          'Lleva la mano dominante a la zona de la frente o sien y bájala suavemente hacia el pecho o mejilla según la variante LSC.',
      nonManualCue: 'Expresión neutra.',
      tip: 'Asegúrate de que el rostro completo esté dentro del encuadre.',
    ),
    'Mujer': SignGuideInfo(
      name: 'Mujer',
      category: 'Familia',
      difficulty: 1,
      description:
          'Desliza suavemente el pulgar o borde de la mano dominante por la línea de la mejilla hacia el mentón.',
      nonManualCue: 'Expresión neutra y serena.',
      tip: 'Mantén los dedos visibles sin tapar la cara completa.',
    ),
    'Niño': SignGuideInfo(
      name: 'Niño',
      category: 'Familia',
      difficulty: 1,
      description:
          'Realiza la marca masculina y luego baja la palma horizontal a un costado indicando estatura pequeña.',
      nonManualCue: 'Expresión amable.',
      tip: 'No bajes la mano fuera del borde inferior de la cámara.',
    ),
    'Niña': SignGuideInfo(
      name: 'Niña',
      category: 'Familia',
      difficulty: 1,
      description:
          'Desliza suavemente por la mejilla (marca femenina) y luego muestra la palma horizontal a un costado indicando estatura pequeña.',
      nonManualCue: 'Expresión amable.',
      tip: 'Mantén el gesto de estatura dentro del encuadre inferior.',
    ),
    'Personas': SignGuideInfo(
      name: 'Personas',
      category: 'Familia',
      difficulty: 2,
      description:
          'Con ambas manos en configuración «P» (índice y medio abajo, pulgar en medio), alterna pequeños movimientos circulares hacia adelante frente al pecho.',
      nonManualCue: 'Expresión neutra.',
      tip: 'Separa ambas manos unos centímetros para evitar oclusión.',
    ),
    'Feliz': SignGuideInfo(
      name: 'Feliz',
      category: 'Emociones',
      difficulty: 1,
      description:
          'Coloca la palma abierta (o ambas palmas) sobre el pecho y realiza movimientos circulares ascendentes y suaves.',
      nonManualCue: 'Sonrisa amplia y cejas ligeramente elevadas.',
      tip: 'Acompaña el movimiento con energía suave y constante.',
    ),
    'Contento': SignGuideInfo(
      name: 'Contento',
      category: 'Emociones',
      difficulty: 1,
      description:
          'Con las palmas abiertas frente al pecho, haz dos suaves toques ascendentes hacia el corazón expresando alegría.',
      nonManualCue: 'Sonrisa evidente y expresión alegre.',
      tip: 'Mantén las palmas orientadas hacia tu torso.',
    ),
    'Triste': SignGuideInfo(
      name: 'Triste',
      category: 'Emociones',
      difficulty: 1,
      description:
          'Coloca ambas manos abiertas con dedos separados frente al rostro y bájalas lentamente en línea vertical.',
      nonManualCue: 'Cejas inclinadas hacia arriba en el centro y expresión de tristeza.',
      tip: 'Baja las manos despacio dejando ver tu expresión facial.',
    ),
    'Aburrido': SignGuideInfo(
      name: 'Aburrido',
      category: 'Emociones',
      difficulty: 2,
      description:
          'Apoya el índice o la palma suavemente cerca de la mejilla/nariz y realiza un leve giro o descenso expresando desgano.',
      nonManualCue: 'Mirada relajada, párpados ligeramente caídos y expresión de tedio.',
      tip: 'Haz el gesto de forma pausada frente al rostro.',
    ),
    'Sentir': SignGuideInfo(
      name: 'Sentir',
      category: 'Emociones',
      difficulty: 1,
      description:
          'Dobla ligeramente el dedo medio de la mano dominante y deslízalo hacia arriba sobre el centro del pecho dos veces.',
      nonManualCue: 'Expresión acorde al sentimiento que acompañas.',
      tip: 'Mantén la mano ligeramente de perfil para ver el dedo medio.',
    ),
    'Juicioso': SignGuideInfo(
      name: 'Juicioso',
      category: 'Acciones y Estado',
      difficulty: 2,
      description:
          'Ejecuta la seña característica de LSC llevando la mano dominante desde la zona de la cabeza/pecho con movimiento ordenado y firme.',
      nonManualCue: 'Expresión seria y asentimiento afirmativo.',
      tip: 'Si usas una variante regional, calíbrala 3 veces en la pestaña Calibrar.',
    ),
    'Trabajar': SignGuideInfo(
      name: 'Trabajar',
      category: 'Acciones y Estado',
      difficulty: 1,
      description:
          'Con ambos puños cerrados frente al pecho, golpea suavemente la muñeca dominante sobre el dorso de la muñeca base dos veces.',
      nonManualCue: 'Expresión neutra y concentrada.',
      tip: 'Haz dos golpes claros manteniendo ambos puños en cuadro.',
    ),
    'Vivir': SignGuideInfo(
      name: 'Vivir',
      category: 'Acciones y Estado',
      difficulty: 2,
      description:
          'Con ambas manos en «L» o pulgares hacia el torso a la altura de la cintura/pecho bajo, súbelas en paralelo hacia los hombros.',
      nonManualCue: 'Expresión vital y positiva.',
      tip: 'Inicia dentro del encuadre sin bajar demasiado las manos.',
    ),
    'Seña': SignGuideInfo(
      name: 'Seña',
      category: 'Acciones y Estado',
      difficulty: 1,
      description:
          'Con ambos dedos índices extendidos frente al pecho, realiza círculos alternos hacia ti (como pedaleando en el aire).',
      nonManualCue: 'Expresión atenta.',
      tip: 'Haz 2 o 3 círculos alternos fluidos al centro del pecho.',
    ),
    'Mucho': SignGuideInfo(
      name: 'Mucho',
      category: 'Cantidad',
      difficulty: 1,
      description:
          'Junta ambas manos curvadas (en garra suave) frente al pecho y sepáralas hacia los lados ampliando el espacio entre ellas.',
      nonManualCue: 'Cejas elevadas y mejillas ligeramente infladas enfatizando magnitud.',
      tip: 'Evita sacar las manos del encuadre al separarlas.',
    ),
    'Poco': SignGuideInfo(
      name: 'Poco',
      category: 'Cantidad',
      difficulty: 1,
      description:
          'Acerca el pulgar y el índice de la mano dominante dejando un espacio muy pequeño entre ambos frente al pecho.',
      nonManualCue: 'Ojos ligeramente entrecerrados indicando pequeñez.',
      tip: 'Sostén la pinza frente al centro del pecho para que sea nítida.',
    ),
    'Nunca': SignGuideInfo(
      name: 'Nunca',
      category: 'Cantidad',
      difficulty: 2,
      description:
          'Con la mano dominante abierta de canto, traza un movimiento firme en «S» o barrido lateral hacia abajo indicando negación absoluta.',
      nonManualCue: 'Movimiento negativo de cabeza y cejas fruncidas.',
      tip: 'Haz el trazo con energía clara dentro de la zona media.',
    ),
    'Diferente': SignGuideInfo(
      name: 'Diferente',
      category: 'Cantidad',
      difficulty: 2,
      description:
          'Cruza ambos dedos índices frente al pecho y sepáralos bruscamente hacia lados opuestos.',
      nonManualCue: 'Ligero fruncido de cejas marcando contraste.',
      tip: 'Marca claramente el cruce inicial antes de separar los índices.',
    ),
  };

  static SignGuideInfo guideFor(String label) {
    return guides[label] ??
        SignGuideInfo(
          name: label,
          category: 'Vocabulario LSC',
          difficulty: 2,
          description:
              'Ejecuta la seña «$label» frente al pecho manteniendo rostro, hombros y manos visibles dentro del encuadre.',
          nonManualCue: 'Acompaña con la expresión facial natural de la seña.',
          tip: 'Si esta seña es nueva o regional, graba 3 repeticiones en la pestaña Calibrar.',
        );
  }
}
