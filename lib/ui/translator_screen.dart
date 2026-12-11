import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../camera/camera_service.dart';
import '../camera/holistic_frame.dart';
import '../ml/prototype_store.dart';
import '../ml/realtime_sign_recognizer.dart';
import '../ml/sign_context_presets.dart';
import '../ml/sign_decision_engine.dart';
import '../ml/sign_vocabulary.dart';
import '../ml/tflite_backend.dart';
import '../speech/lsc_spanish_normalizer.dart';
import '../speech/offline_tts_service.dart';
import 'capture_screen.dart';
import 'holistic_overlay_painter.dart';
import 'personal_calibration_screen.dart';
import 'phrase_bar.dart';
import 'sign_guide_sheet.dart';

class TranslatorScreen extends StatefulWidget {
  final ThemeMode themeMode;
  final VoidCallback onToggleTheme;

  const TranslatorScreen({
    super.key,
    required this.themeMode,
    required this.onToggleTheme,
  });

  @override
  State<TranslatorScreen> createState() => _TranslatorScreenState();
}

class _TranslatorScreenState extends State<TranslatorScreen>
    with WidgetsBindingObserver {
  final CameraService _cameraService = CameraService();
  final OfflineTtsService _ttsService = OfflineTtsService();
  final AndroidTfliteBackend _tfliteBackend = AndroidTfliteBackend();
  final PrototypeStore _prototypeStore = PrototypeStore();
  final TextEditingController _phraseController = TextEditingController();

  SignVocabulary _vocabulary = SignVocabulary.fallbackDefault;
  SignContextPreset _activeContext = SignContextPreset.defaults.first;
  RealtimeSignRecognizer? _recognizer;
  StreamSubscription<HolisticFrame>? _frameSub;

  HolisticFrame? _latestFrame;
  RecognitionSnapshot? _snapshot;
  OverlayLayerConfig _overlayLayers = const OverlayLayerConfig();

  bool _cameraPermissionGranted = false;
  bool _isFrontCamera = true;
  bool _showDiagnostics = false;
  bool _isMuted = false;
  bool _modelReady = false;
  bool _naturalSpanishMode = true;
  bool _ttsWarningVisible = false;
  bool _frameInFlight = false;
  String? _statusError;

  String _lastRecognizedWord = '';
  final List<String> _phraseWords = [];
  final List<String> _sessionHistory = [];
  final List<Landmark3D> _leftWristTrail = [];
  final List<Landmark3D> _rightWristTrail = [];

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _bootstrap();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.paused ||
        state == AppLifecycleState.inactive) {
      _ttsService.stop();
    }
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _frameSub?.cancel();
    _cameraService.stopCamera();
    _tfliteBackend.close();
    _ttsService.stop();
    _phraseController.dispose();
    super.dispose();
  }

  Future<void> _bootstrap() async {
    try {
      _vocabulary = await SignVocabulary.loadFromAssets();
    } catch (_) {
      _vocabulary = SignVocabulary.fallbackDefault;
    }

    try {
      await _tfliteBackend.load();
      _modelReady = _tfliteBackend.isLoaded;
    } catch (e) {
      _modelReady = false;
      _statusError = 'Modelo offline pendiente: $e';
    }

    await _prototypeStore.loadFromDisk();

    _recognizer = RealtimeSignRecognizer(
      backend: _tfliteBackend,
      vocabulary: _vocabulary,
      prototypeStore: _prototypeStore,
    );
    _recognizer?.setActiveLabels(_activeContext.activeLabels);

    if (defaultTargetPlatform == TargetPlatform.android) {
      await _initCameraWithPermission();
      final ttsStatus = await _ttsService.getStatus();
      final ready = (ttsStatus['ready'] as bool?) ?? false;
      final locale = (ttsStatus['locale'] as String?) ?? '';
      _ttsWarningVisible = !ready || !locale.toLowerCase().startsWith('es');
    }
    if (mounted) setState(() {});
  }

  Future<void> _initCameraWithPermission() async {
    try {
      var granted = await _cameraService.hasCameraPermission();
      if (!granted) {
        granted = await _cameraService.requestCameraPermission();
      }
      if (!mounted) return;
      setState(() => _cameraPermissionGranted = granted);
      if (!granted) return;

      await _cameraService.startCamera(isFrontCamera: _isFrontCamera);
      _frameSub?.cancel();
      _frameSub = _cameraService.holisticFrames.listen(_onHolisticFrame);
    } catch (e) {
      if (mounted) {
        setState(() => _statusError = 'Error al iniciar cámara: $e');
      }
    }
  }

  Future<void> _onHolisticFrame(HolisticFrame frame) async {
    final rec = _recognizer;
    if (rec == null || _frameInFlight) return;
    _frameInFlight = true;
    try {
      final snap = await rec.processFrame(frame);
      if (!mounted) return;

      final emitted = snap.newlyRecognizedSign;
      if (emitted != null && emitted.isNotEmpty) {
        _onSignRecognized(emitted);
      }

      setState(() {
        _latestFrame = frame;
        _snapshot = snap;
        if (frame.hasLeftHand) {
          _leftWristTrail.add(frame.leftHand[0]);
          if (_leftWristTrail.length > 16) _leftWristTrail.removeAt(0);
        } else {
          _leftWristTrail.clear();
        }
        if (frame.hasRightHand) {
          _rightWristTrail.add(frame.rightHand[0]);
          if (_rightWristTrail.length > 16) _rightWristTrail.removeAt(0);
        } else {
          _rightWristTrail.clear();
        }
      });
    } catch (_) {
      // Never crash the UI loop on a transient frame error.
    } finally {
      _frameInFlight = false;
    }
  }

  void _onSignRecognized(String word) {
    _lastRecognizedWord = word;
    _phraseWords.add(word);
    _syncPhraseController();
    _ttsService.speak(word, flush: true);
    HapticFeedback.lightImpact();
  }

  void _syncPhraseController() {
    final text = _naturalSpanishMode
        ? LscSpanishNormalizer.normalize(_phraseWords)
        : _phraseWords.join(' ');
    _phraseController.value = TextEditingValue(
      text: text,
      selection: TextSelection.collapsed(offset: text.length),
    );
  }

  void _speakFullPhrase() {
    final text = _phraseController.text.trim();
    if (text.isEmpty) return;
    _ttsService.speak(text, flush: true, ignoreMute: true);
    if (_sessionHistory.isEmpty || _sessionHistory.first != text) {
      setState(() {
        _sessionHistory.insert(0, text);
        if (_sessionHistory.length > 25) _sessionHistory.removeLast();
      });
    }
  }

  void _repeatLastWord() {
    if (_phraseWords.isNotEmpty) {
      _ttsService.speak(_phraseWords.last, flush: true, ignoreMute: true);
    } else if (_lastRecognizedWord.isNotEmpty) {
      _ttsService.speak(_lastRecognizedWord, flush: true, ignoreMute: true);
    }
  }

  void _deleteLastWord() {
    if (_phraseWords.isEmpty) return;
    setState(() {
      _phraseWords.removeLast();
      _syncPhraseController();
    });
  }

  void _clearPhrase() {
    final current = _phraseController.text.trim();
    setState(() {
      if (current.isNotEmpty &&
          (_sessionHistory.isEmpty || _sessionHistory.first != current)) {
        _sessionHistory.insert(0, current);
      }
      _phraseWords.clear();
      _lastRecognizedWord = '';
      _phraseController.clear();
    });
  }

  Future<void> _switchCamera() async {
    try {
      await _cameraService.switchCamera();
      _recognizer?.reset();
      if (mounted) {
        setState(() => _isFrontCamera = !_isFrontCamera);
      }
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('No se pudo cambiar la cámara: $e')),
        );
      }
    }
  }

  void _openLayersSheet() {
    showModalBottomSheet<void>(
      context: context,
      showDragHandle: true,
      builder: (ctx) {
        return StatefulBuilder(
          builder: (ctx, setModalState) {
            return Padding(
              padding: const EdgeInsets.fromLTRB(20, 4, 20, 24),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Capas visuales holísticas',
                    style: Theme.of(ctx)
                        .textTheme
                        .titleMedium
                        ?.copyWith(fontWeight: FontWeight.bold),
                  ),
                  const SizedBox(height: 8),
                  SwitchListTile(
                    title: const Text('Manos (izquierda y derecha)'),
                    value: _overlayLayers.showHands,
                    onChanged: (v) {
                      setState(() => _overlayLayers =
                          _overlayLayers.copyWith(showHands: v));
                      setModalState(() {});
                    },
                  ),
                  SwitchListTile(
                    title: const Text('Cuerpo (hombros, brazos y torso)'),
                    value: _overlayLayers.showBody,
                    onChanged: (v) {
                      setState(() => _overlayLayers =
                          _overlayLayers.copyWith(showBody: v));
                      setModalState(() {});
                    },
                  ),
                  SwitchListTile(
                    title: const Text('Rostro (cejas, ojos y labios RNM)'),
                    value: _overlayLayers.showFace,
                    onChanged: (v) {
                      setState(() => _overlayLayers =
                          _overlayLayers.copyWith(showFace: v));
                      setModalState(() {});
                    },
                  ),
                  SwitchListTile(
                    title: const Text('Estela de trayectoria de manos'),
                    value: _overlayLayers.showMotionTrail,
                    onChanged: (v) {
                      setState(() => _overlayLayers =
                          _overlayLayers.copyWith(showMotionTrail: v));
                      setModalState(() {});
                    },
                  ),
                  SwitchListTile(
                    title: const Text('Español natural automático (LSC → ES)'),
                    subtitle: const Text('Ej.: «Yo Hambre» → «Tengo hambre»'),
                    value: _naturalSpanishMode,
                    onChanged: (v) {
                      setState(() {
                        _naturalSpanishMode = v;
                        _syncPhraseController();
                      });
                      setModalState(() {});
                    },
                  ),
                ],
              ),
            );
          },
        );
      },
    );
  }

  void _openContextSheet() {
    showModalBottomSheet<void>(
      context: context,
      showDragHandle: true,
      builder: (ctx) {
        return ListView(
          shrinkWrap: true,
          padding: const EdgeInsets.fromLTRB(16, 4, 16, 24),
          children: [
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 6),
              child: Text(
                'Contexto de vocabulario activo',
                style: Theme.of(ctx)
                    .textTheme
                    .titleMedium
                    ?.copyWith(fontWeight: FontWeight.bold),
              ),
            ),
            for (final preset in SignContextPreset.defaults)
              ListTile(
                leading: Icon(
                  preset.id == _activeContext.id
                      ? Icons.radio_button_checked_rounded
                      : Icons.radio_button_unchecked_rounded,
                  color: Theme.of(ctx).colorScheme.primary,
                ),
                title: Text(preset.name),
                subtitle: Text(preset.subtitle),
                onTap: () {
                  setState(() {
                    _activeContext = preset;
                    _recognizer?.setActiveLabels(preset.activeLabels);
                  });
                  Navigator.pop(ctx);
                },
              ),
          ],
        );
      },
    );
  }

  Future<void> _openCalibrationScreen() async {
    await Navigator.of(context).push(
      MaterialPageRoute<void>(
        builder: (_) => PersonalCalibrationScreen(
          cameraService: _cameraService,
          vocabulary: _vocabulary,
          prototypeStore: _prototypeStore,
        ),
      ),
    );
    if (mounted) setState(() {});
  }

  void _openGuideSheet() {
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      builder: (_) => SignGuideSheet(
        vocabulary: _vocabulary,
        onSpeakExample: (text) =>
            _ttsService.speak(text, flush: true, ignoreMute: true),
      ),
    );
  }

  void _openHistorySheet() {
    showModalBottomSheet<void>(
      context: context,
      showDragHandle: true,
      builder: (ctx) {
        if (_sessionHistory.isEmpty) {
          return const Padding(
            padding: EdgeInsets.all(28),
            child: Center(
              child: Text('Aún no hay traducciones en el historial de esta sesión.'),
            ),
          );
        }
        return ListView.separated(
          shrinkWrap: true,
          padding: const EdgeInsets.fromLTRB(16, 4, 16, 24),
          itemCount: _sessionHistory.length,
          separatorBuilder: (_, _) => const Divider(height: 1),
          itemBuilder: (ctx, i) {
            final item = _sessionHistory[i];
            return ListTile(
              title: Text(item),
              trailing: IconButton(
                icon: const Icon(Icons.volume_up_rounded),
                onPressed: () =>
                    _ttsService.speak(item, flush: true, ignoreMute: true),
              ),
              onTap: () {
                Navigator.pop(ctx);
                _phraseController.text = item;
              },
            );
          },
        );
      },
    );
  }

  Future<void> _openCaptureModeProtected() async {
    final pinCtrl = TextEditingController();
    final allowed = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Acceso a Modo Captura'),
        content: TextField(
          controller: pinCtrl,
          keyboardType: TextInputType.number,
          obscureText: true,
          decoration: const InputDecoration(
            labelText: 'PIN de desarrollo (predeterminado: 1234)',
            border: OutlineInputBorder(),
          ),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx, false),
            child: const Text('Cancelar'),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(ctx, pinCtrl.text.trim() == '1234'),
            child: const Text('Entrar'),
          ),
        ],
      ),
    );
    pinCtrl.dispose();

    if (allowed == true && mounted) {
      await Navigator.of(context).push(
        MaterialPageRoute<void>(
          builder: (_) => CaptureScreen(
            cameraService: _cameraService,
            vocabulary: _vocabulary,
          ),
        ),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final phase = _snapshot?.phase ?? RecognizerPhase.waiting;
    final confidence = _snapshot?.confidence ?? 0.0;
    final framing = _latestFrame?.evaluateFraming();

    return Scaffold(
      body: SafeArea(
        child: Column(
          children: [
            // Top bar
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 8, 12, 6),
              child: Row(
                children: [
                  Icon(Icons.sign_language_rounded,
                      color: scheme.primary, size: 24),
                  const SizedBox(width: 8),
                  Text(
                    'Signia LSC',
                    style: Theme.of(context).textTheme.titleMedium?.copyWith(
                          fontWeight: FontWeight.w800,
                        ),
                  ),
                  const SizedBox(width: 8),
                  InkWell(
                    borderRadius: BorderRadius.circular(20),
                    onTap: _openContextSheet,
                    child: Container(
                      padding: const EdgeInsets.symmetric(
                          horizontal: 10, vertical: 4),
                      decoration: BoxDecoration(
                        color: _modelReady
                            ? scheme.primaryContainer
                            : scheme.errorContainer,
                        borderRadius: BorderRadius.circular(20),
                      ),
                      child: Row(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          Text(
                            _modelReady ? _activeContext.name : 'SIN MODELO',
                            style: Theme.of(context)
                                .textTheme
                                .labelSmall
                                ?.copyWith(
                                  fontWeight: FontWeight.w700,
                                  color: _modelReady
                                      ? scheme.onPrimaryContainer
                                      : scheme.onErrorContainer,
                                ),
                          ),
                          if (_modelReady) ...[
                            const SizedBox(width: 2),
                            Icon(
                              Icons.arrow_drop_down_rounded,
                              size: 16,
                              color: scheme.onPrimaryContainer,
                            ),
                          ],
                        ],
                      ),
                    ),
                  ),
                  const Spacer(),
                  IconButton(
                    tooltip: 'Historial de sesión',
                    onPressed: _openHistorySheet,
                    icon: const Icon(Icons.history_rounded),
                  ),
                  IconButton(
                    tooltip: 'Cambiar tema claro/oscuro',
                    onPressed: widget.onToggleTheme,
                    icon: Icon(
                      widget.themeMode == ThemeMode.dark
                          ? Icons.light_mode_rounded
                          : Icons.dark_mode_rounded,
                    ),
                  ),
                  IconButton(
                    tooltip: 'Modo captura (desarrollo)',
                    onPressed: _openCaptureModeProtected,
                    icon: const Icon(Icons.dataset_outlined),
                  ),
                ],
              ),
            ),

            // Immersive camera viewport
            Expanded(
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 12),
                child: ClipRRect(
                  borderRadius: BorderRadius.circular(24),
                  child: Stack(
                    fit: StackFit.expand,
                    children: [
                      if (_cameraPermissionGranted &&
                          defaultTargetPlatform == TargetPlatform.android)
                        const AndroidView(
                          viewType: 'com.signia/camera_preview',
                          creationParamsCodec: StandardMessageCodec(),
                        )
                      else
                        Container(
                          color: scheme.surfaceContainerHighest,
                          alignment: Alignment.center,
                          padding: const EdgeInsets.all(24),
                          child: Column(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              Icon(Icons.videocam_off_rounded,
                                  size: 48, color: scheme.outline),
                              const SizedBox(height: 12),
                              Text(
                                _statusError ??
                                    'Activa el permiso de cámara para traducir LSC en tiempo real sin conexión.',
                                textAlign: TextAlign.center,
                              ),
                              const SizedBox(height: 12),
                              FilledButton.icon(
                                onPressed: _initCameraWithPermission,
                                icon: const Icon(Icons.camera_alt_rounded),
                                label: const Text('Activar cámara'),
                              ),
                            ],
                          ),
                        ),

                      // Holistic skeleton + motion trail overlay
                      IgnorePointer(
                        child: CustomPaint(
                          painter: HolisticOverlayPainter(
                            frame: _latestFrame,
                            layers: _overlayLayers,
                            leftWristTrail: _leftWristTrail,
                            rightWristTrail: _rightWristTrail,
                          ),
                        ),
                      ),

                      if (_ttsWarningVisible)
                        Positioned(
                          bottom: 12,
                          right: 12,
                          child: ActionChip(
                            avatar: const Icon(Icons.record_voice_over_rounded, size: 16),
                            label: const Text('Configurar voz es-CO'),
                            onPressed: () async {
                              await _ttsService.openTtsSettings();
                              if (mounted) {
                                setState(() => _ttsWarningVisible = false);
                              }
                            },
                          ),
                        ),

                      // Subtle framing advice banner (only shown when needed)
                      if (framing != null && framing.message != null)
                        Positioned(
                          top: 12,
                          left: 16,
                          right: 16,
                          child: Center(
                            child: Container(
                              padding: const EdgeInsets.symmetric(
                                horizontal: 14,
                                vertical: 8,
                              ),
                              decoration: BoxDecoration(
                                color: Colors.black.withValues(alpha: 0.62),
                                borderRadius: BorderRadius.circular(20),
                              ),
                              child: Text(
                                framing.message!,
                                textAlign: TextAlign.center,
                                style: const TextStyle(
                                  color: Colors.white,
                                  fontSize: 12.5,
                                  fontWeight: FontWeight.w500,
                                ),
                              ),
                            ),
                          ),
                        ),

                      // Optional Diagnostic HUD
                      if (_showDiagnostics)
                        Positioned(
                          bottom: 12,
                          left: 12,
                          child: _DiagnosticHud(snapshot: _snapshot),
                        ),
                    ],
                  ),
                ),
              ),
            ),

            // Floating bottom translator panel
            Container(
              margin: const EdgeInsets.fromLTRB(12, 10, 12, 10),
              padding: const EdgeInsets.fromLTRB(16, 12, 16, 12),
              decoration: BoxDecoration(
                color: scheme.surfaceContainerLow,
                borderRadius: BorderRadius.circular(24),
                border: Border.all(
                  color: scheme.outlineVariant.withValues(alpha: 0.6),
                ),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                mainAxisSize: MainAxisSize.min,
                children: [
                  // Status + confidence bar
                  Row(
                    children: [
                      _StatusChip(phase: phase),
                      const SizedBox(width: 10),
                      Expanded(
                        child: ClipRRect(
                          borderRadius: BorderRadius.circular(6),
                          child: LinearProgressIndicator(
                            value: confidence.clamp(0.0, 1.0),
                            minHeight: 6,
                            backgroundColor: scheme.surfaceContainerHighest,
                          ),
                        ),
                      ),
                      const SizedBox(width: 8),
                      Text(
                        '${(confidence * 100).round()}%',
                        style: Theme.of(context).textTheme.labelMedium,
                      ),
                    ],
                  ),
                  const SizedBox(height: 8),

                  // Large recognized word
                  Text(
                    _lastRecognizedWord.isEmpty
                        ? 'Listo para traducir'
                        : _lastRecognizedWord,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: Theme.of(context).textTheme.headlineSmall?.copyWith(
                          fontWeight: FontWeight.w800,
                          color: _lastRecognizedWord.isEmpty
                              ? scheme.onSurfaceVariant
                              : scheme.primary,
                        ),
                  ),
                  // Top-2 quick suggestion chips when confidence is medium
                  if ((_snapshot?.suggestions.isNotEmpty ?? false)) ...[
                    const SizedBox(height: 6),
                    Wrap(
                      spacing: 8,
                      children: [
                        for (final sug in _snapshot!.suggestions)
                          ActionChip(
                            avatar: const Icon(Icons.touch_app_rounded, size: 15),
                            visualDensity: VisualDensity.compact,
                            label: Text(
                              '${sug.label} (${(sug.probability * 100).round()}%)',
                            ),
                            onPressed: () {
                              setState(() => _onSignRecognized(sug.label));
                            },
                          ),
                      ],
                    ),
                  ],
                  const SizedBox(height: 8),

                  // Live phrase builder
                  PhraseBar(
                    controller: _phraseController,
                    onSpeakPhrase: _speakFullPhrase,
                    onRepeatLast: _repeatLastWord,
                    onDeleteLast: _deleteLastWord,
                    onClear: _clearPhrase,
                    hasWords: _phraseController.text.trim().isNotEmpty,
                  ),
                  const SizedBox(height: 10),

                  // Quick action bar
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      _QuickActionBtn(
                        icon: _isMuted
                            ? Icons.volume_off_rounded
                            : Icons.volume_up_rounded,
                        label: _isMuted ? 'Silencio' : 'Voz',
                        active: !_isMuted,
                        onTap: () {
                          setState(() {
                            _isMuted = !_isMuted;
                            _ttsService.setMuted(_isMuted);
                          });
                        },
                      ),
                      _QuickActionBtn(
                        icon: Icons.cameraswitch_rounded,
                        label: 'Cámara',
                        onTap: _switchCamera,
                      ),
                      _QuickActionBtn(
                        icon: Icons.auto_fix_high_rounded,
                        label: 'Calibrar',
                        active: !_prototypeStore.isEmpty,
                        onTap: _openCalibrationScreen,
                      ),
                      _QuickActionBtn(
                        icon: Icons.layers_rounded,
                        label: 'Capas',
                        onTap: _openLayersSheet,
                      ),
                      _QuickActionBtn(
                        icon: Icons.menu_book_rounded,
                        label: 'Guía',
                        onTap: _openGuideSheet,
                      ),
                      _QuickActionBtn(
                        icon: Icons.analytics_outlined,
                        label: 'Diag.',
                        active: _showDiagnostics,
                        onTap: () =>
                            setState(() => _showDiagnostics = !_showDiagnostics),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _StatusChip extends StatelessWidget {
  final RecognizerPhase phase;

  const _StatusChip({required this.phase});

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final (label, color) = switch (phase) {
      RecognizerPhase.waiting => ('Esperando', scheme.outline),
      RecognizerPhase.reading => ('Leyendo seña', scheme.tertiary),
      RecognizerPhase.recognized => ('Seña reconocida', scheme.primary),
    };

    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
      decoration: BoxDecoration(
        color: color.withValues(alpha: 0.16),
        borderRadius: BorderRadius.circular(20),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Container(
            width: 8,
            height: 8,
            decoration: BoxDecoration(color: color, shape: BoxShape.circle),
          ),
          const SizedBox(width: 6),
          Text(
            label,
            style: Theme.of(context).textTheme.labelMedium?.copyWith(
                  color: color,
                  fontWeight: FontWeight.w700,
                ),
          ),
        ],
      ),
    );
  }
}

class _QuickActionBtn extends StatelessWidget {
  final IconData icon;
  final String label;
  final bool active;
  final VoidCallback onTap;

  const _QuickActionBtn({
    required this.icon,
    required this.label,
    this.active = false,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final fg = active ? scheme.primary : scheme.onSurfaceVariant;
    return InkWell(
      borderRadius: BorderRadius.circular(14),
      onTap: onTap,
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(icon, size: 22, color: fg),
            const SizedBox(height: 2),
            Text(
              label,
              style: Theme.of(context)
                  .textTheme
                  .labelSmall
                  ?.copyWith(color: fg, fontWeight: FontWeight.w600),
            ),
          ],
        ),
      ),
    );
  }
}

class _DiagnosticHud extends StatelessWidget {
  final RecognitionSnapshot? snapshot;

  const _DiagnosticHud({required this.snapshot});

  @override
  Widget build(BuildContext context) {
    final s = snapshot;
    final fps = s?.fps.toStringAsFixed(1) ?? '0.0';
    final lat = s?.inferenceLatencyMs.toStringAsFixed(1) ?? '0.0';
    final top3 = s?.top3 ?? const [];

    return Container(
      padding: const EdgeInsets.all(10),
      decoration: BoxDecoration(
        color: Colors.black.withValues(alpha: 0.72),
        borderRadius: BorderRadius.circular(14),
      ),
      child: DefaultTextStyle(
        style: const TextStyle(
          color: Colors.white,
          fontSize: 11,
          fontFamily: 'monospace',
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: [
            Text('FPS: $fps | TFLite: ${lat}ms | E:${(s?.motionEnergy ?? 0.0).toStringAsFixed(2)}'),
            const SizedBox(height: 2),
            Text(
              'P:${(s?.hasPose ?? false) ? "OK" : "--"} '
              'F:${(s?.hasFace ?? false) ? "OK" : "--"} '
              'L:${(s?.hasLeftHand ?? false) ? "OK" : "--"} '
              'R:${(s?.hasRightHand ?? false) ? "OK" : "--"}',
            ),
            if (top3.isNotEmpty) ...[
              const SizedBox(height: 4),
              for (final item in top3)
                Text(
                  '${item.label}: ${(item.probability * 100).toStringAsFixed(1)}%',
                ),
            ],
          ],
        ),
      ),
    );
  }
}
