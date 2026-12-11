# Signia LSC — Traductor Offline en Tiempo Real de Lengua de Señas Colombiana

Aplicación móvil en **Flutter + Android nativo (Kotlin)** 100% offline (funciona en modo avión) para traducir **Lengua de Señas Colombiana (LSC)** a texto y voz usando seguimiento holístico completo (**cuerpo + rostro RNM + ambas manos**) y un modelo neuronal secuencial ligero en **TFLite/LiteRT FP16 (XNNPACK)**.

## Arquitectura

- **`android/` (Kotlin nativo)**:
  - `CameraHolisticController.kt`: CameraX en `portraitUp` fijo, `YUV_420_888` con `STRATEGY_KEEP_ONLY_LATEST` y conversión diferida hacia **MediaPipe `HolisticLandmarker`** (`RunningMode.LIVE_STREAM`, `holistic_landmarker.task` empaquetado offline en `assets/`).
  - `SignTfliteInterpreter.kt`: Intérprete TFLite/LiteRT con delegado **XNNPACK** (4 hilos).
  - `NativeTtsHandler.kt`: Síntesis de voz nativa offline (`android.speech.tts.TextToSpeech`, prioridad `es-CO` → `es-ES` → `es`).
- **`lib/camera/`**: Contratos `HolisticFrame` y canal nativo de cámara.
- **`lib/features/`**: Extractor de características 3D de **509 dimensiones/frame**:
  - **Cuerpo / Pose (39)**: 13 puntos clave normalizados al punto medio y ancho de hombros.
  - **Mano izquierda (85) y Mano derecha (85)**: posición de muñeca en espacio corporal + 20 articulaciones locales escaladas por palma + distancias punta–muñeca + flexión falángica + apertura + vector normal de palma.
  - **Rostro RNM (166)**: 52 puntos semánticos (cejas, ojos, nariz, labios, contorno) normalizados por distancia interocular + `(pitch, yaw, roll)` + 7 métricas faciales (apertura bucal, estiramiento labial, cejas, EAR).
  - **Relaciones 3D invariantes a rotación (22)**: distancias de cada palma a 8 zonas anatómicas + distancias y vector relativo entre manos.
  - **Dinámica temporal (99)**: velocidad ($\Delta p / \Delta t$), aceleración ($\Delta v / \Delta t$) y rapideces escalares.
  - **Máscaras explícitas (13)**: presencia de manos/rostro, visibilidad corporal e interpolación breve de pérdidas (1–3 cuadros).
- **`lib/ml/`**: Ventana deslizante remuestreada a `T = 48`, suavizado temporal de `K` ventanas, umbral por clase, margen mínimo sobre la 2.ª clase, rechazo explícito de `NINGUNA`, cooldown corto para repetición consecutiva e interfaz preparada para futura cabeza CTC.
- **`lib/speech/`**: Servicio offline de voz.
- **`lib/ui/`**: Material 3 (claro/oscuro), vista de cámara inmersiva, overlay holístico configurable por capas, constructor de frases editable, historial, guía de señas, HUD diagnóstico opcional y Modo Captura protegido (PIN predeterminado: `1234`) con exportación JSONL.
- **`training/` (Python)**: Ingesta de **LSC50** + capturas **JSONL**, *data augmentation* 3D/temporal/espejado anatómico, división estricta por participante, arquitectura multi-rama (*Depthwise Separable Conv1D + Temporal Transformer + Attention Pooling*) y exportación a `assets/ml/model.tflite` + `assets/ml/labels.json`.

## Comandos principales

### Entrenamiento y evaluación offline (Python)
```powershell
# Entrenamiento con dataset sintético de verificación (vocabulario inicial + NINGUNA)
training\.venv\Scripts\python.exe training\train.py --synthetic --epochs 25

# Entrenamiento con LSC50 real y/o capturas JSONL desde la app
training\.venv\Scripts\python.exe training\train.py --lsc50-dir ruta\lsc50 --jsonl-dir ruta\capturas --epochs 60

# Evaluación offline directa del modelo TFLite exportado
training\.venv\Scripts\python.exe training\evaluate_offline.py
```

### Verificación y compilación Android (Flutter)
```powershell
flutter analyze
flutter test
flutter build apk --release
```
