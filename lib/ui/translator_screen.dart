import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../camera/camera_service.dart';
import '../camera/holistic_frame.dart';
import '../ml/prototype_store.dart';
import '../ml/realtime_sign_recognizer.dart';
import '../ml/rnm_grammar_detector.dart';
import '../ml/self_learning_engine.dart';
import '../ml/sign_context_presets.dart';
import '../ml/sign_decision_engine.dart';
import '../ml/sign_vocabulary.dart';
import '../ml/tflite_backend.dart';
import '../speech/lsc_spanish_normalizer.dart';
import '../speech/offline_tts_service.dart';
import 'avatar_confirm_sheet.dart';
import 'capture_screen.dart';
import 'conversation_screen.dart';
import 'holistic_overlay_painter.dart';
import 'personal_calibration_screen.dart';
import 'phrase_bar.dart';
import 'sign_guide_sheet.dart';
import 'spanish_to_lsc_sheet.dart';

class TranslatorScreen extends StatefulWidget {
  final ThemeMode themeMode;
  final VoidCallback onToggleTheme;

  // Shared services injected by SigniaShell (or created locally if used standalone)
  final CameraService? cameraService;
  final OfflineTtsService? ttsService;
  final AndroidTfliteBackend? tfliteBackend;
  final PrototypeStore? prototypeStore;
  final SelfLearningEngine? selfLearningEngine;
  final SignVocabulary? vocabulary;
  final bool? cameraPermissionGranted;
  final bool? modelReady;
  final bool? ttsWarningVisible;
  final String? statusError;
  final bool isActive;
  final int resumeEpoch;
  final Future<void> Function()? onRequestCameraPermission;
  final Future<void> Function()? onSwitchCamera;
  final VoidCallback? onDismissTtsWarning;
  final ValueChanged<String?>? onOpenCalibrationTab;
  final VoidCallback? onPendingChanged;

  const TranslatorScreen({
    super.key,
    required this.themeMode,
    required this.onToggleTheme,
    this.cameraService,
    this.ttsService,
    this.tfliteBackend,
    this.prototypeStore,
    this.selfLearningEngine,
    this.vocabulary,
    this.cameraPermissionGranted,
    this.modelReady,
    this.ttsWarningVisible,
    this.statusError,
    this.isActive = true,
    this.resumeEpoch = 0,
    this.onRequestCameraPermission,
    this.onSwitchCamera,
    this.onDismissTtsWarning,
    this.onOpenCalibrationTab,
    this.onPendingChanged,
  });

  @override
  State<TranslatorScreen> createState() => _TranslatorScreenState();
}

class _TranslatorScreenState extends State<TranslatorScreen>
    with WidgetsBindingObserver {
  late final CameraService _cameraService;
  late final OfflineTtsService _ttsService;
  late final AndroidTfliteBackend _tfliteBackend;
  late final PrototypeStore _prototypeStore;
  late final SelfLearningEngine _selfLearningEngine;
  late final bool _ownsServices;

  final TextEditingController _phraseController = TextEditingController();
  final RnmGrammarDetector _rnmDetector = RnmGrammarDetector();
  RnmCue _activeRnmCue = RnmCue.neutral;
  int _lastRnmActiveMs = -100000;

  SignVocabulary _vocabulary = SignVocabulary.fallbackDefault;
  SignContextPreset _activeContext = SignContextPreset.defaults.first;
  RealtimeSignRecognizer? _recognizer;
  StreamSubscription<HolisticFrame>? _frameSub;

  HolisticFrame? _latestFrame;
  RecognitionSnapshot? _snapshot;
  OverlayLayerConfig _overlayLayers = const OverlayLayerConfig();

  bool _localCameraPermissionGranted = false;
  bool _localModelReady = false;
  bool _localTtsWarningVisible = false;
  String? _localStatusError;

  bool _showDiagnostics = false;
  bool _isMuted = false;
  bool _naturalSpanishMode = true;
  bool _autoReadCompletePhrase = true;
  bool _liveFingerspelling = false;
  bool _frameInFlight = false;
  bool _pausedForModal = false;
  bool _hideCurrentSuggestions = false;

  String _lastRecognizedWord = '';
  String _committedPrefixText = '';
  final List<String> _phraseWords = [];
  List<String> _lastClauseGlosses = const [];
  final List<String> _sessionHistory = [];
  final List<Landmark3D> _leftWristTrail = [];
  final List<Landmark3D> _rightWristTrail = [];

  bool get _cameraGranted =>
      widget.cameraPermissionGranted ?? _localCameraPermissionGranted;
  bool get _isModelReady => widget.modelReady ?? _localModelReady;
  bool get _showTtsWarning =>
      widget.ttsWarningVisible ?? _localTtsWarningVisible;
  String? get _errorMsg => widget.statusError ?? _localStatusError;
  bool get _shouldProcessFrames => widget.isActive && !_pausedForModal;

  @override
  void initState() {
    super.initState();
    _ownsServices = widget.cameraService == null;
    _cameraService = widget.cameraService ?? CameraService();
    _ttsService = widget.ttsService ?? OfflineTtsService();
    _tfliteBackend = widget.tfliteBackend ?? AndroidTfliteBackend();
    _prototypeStore = widget.prototypeStore ?? PrototypeStore();
    _selfLearningEngine = widget.selfLearningEngine ??
        SelfLearningEngine(prototypeStore: _prototypeStore);
    _vocabulary = widget.vocabulary ?? SignVocabulary.fallbackDefault;

    _rebuildRecognizer();
    if (_ownsServices) {
      WidgetsBinding.instance.addObserver(this);
      _bootstrapStandalone();
    } else if (_shouldProcessFrames) {
      _attachFrameStream();
    }
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (!_ownsServices) return;
    if (state == AppLifecycleState.paused ||
        state == AppLifecycleState.inactive) {
      _ttsService.stop();
    } else if (state == AppLifecycleState.resumed) {
      _resetTransientBuffersOnResume();
    }
  }

  void _resetTransientBuffersOnResume() {
    _recognizer?.reset();
    _rnmDetector.reset();
    _activeRnmCue = RnmCue.neutral;
    _lastRnmActiveMs = -100000;
  }

  @override
  void didUpdateWidget(covariant TranslatorScreen oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.vocabulary != null && widget.vocabulary != _vocabulary) {
      _vocabulary = widget.vocabulary!;
      _rebuildRecognizer();
    }
    if (oldWidget.resumeEpoch != widget.resumeEpoch) {
      _resetTransientBuffersOnResume();
    }
    if (oldWidget.isActive != widget.isActive) {
      if (_shouldProcessFrames) {
        _resetTransientBuffersOnResume();
        _attachFrameStream();
      } else {
        _detachFrameStream();
      }
    }
  }

  void _rebuildRecognizer() {
    _recognizer = RealtimeSignRecognizer(
      backend: _tfliteBackend,
      vocabulary: _vocabulary,
      prototypeStore: _prototypeStore,
      selfLearningEngine: _selfLearningEngine,
      enableFingerspelling: _liveFingerspelling,
    );
    _recognizer?.setActiveLabels(_activeContext.activeLabels);
  }

  Future<void> _bootstrapStandalone() async {
    try {
      _vocabulary = await SignVocabulary.loadFromAssets();
    } catch (_) {
      _vocabulary = SignVocabulary.fallbackDefault;
    }

    try {
      await _tfliteBackend.load();
      _localModelReady = _tfliteBackend.isLoaded;
    } catch (e) {
      _localModelReady = false;
      _localStatusError = 'Modelo offline pendiente: $e';
    }

    await _prototypeStore.loadFromDisk();
    _rebuildRecognizer();

    if (defaultTargetPlatform == TargetPlatform.android) {
      await _initCameraStandalone();
      final ttsStatus = await _ttsService.getStatus();
      final ready = (ttsStatus['ready'] as bool?) ?? false;
      final locale = (ttsStatus['locale'] as String?) ?? '';
      _localTtsWarningVisible = !ready || !locale.toLowerCase().startsWith('es');
    }
    if (mounted) setState(() {});
  }

  Future<void> _initCameraStandalone() async {
    try {
      var granted = await _cameraService.hasCameraPermission();
      if (!granted) {
        granted = await _cameraService.requestCameraPermission();
      }
      if (!mounted) return;
      setState(() => _localCameraPermissionGranted = granted);
      if (!granted) return;

      await _cameraService.startCamera(isFrontCamera: true);
      if (_shouldProcessFrames) {
        _attachFrameStream();
      }
    } catch (e) {
      if (mounted) {
        setState(() => _localStatusError = 'Error al iniciar cámara: $e');
      }
    }
  }

  void _attachFrameStream() {
    _frameSub?.cancel();
    if (defaultTargetPlatform != TargetPlatform.android) return;
    _frameSub = _cameraService.holisticFrames.listen(_onHolisticFrame);
  }

  void _detachFrameStream() {
    _frameSub?.cancel();
    _frameSub = null;
  }

  @override
  void dispose() {
    _detachFrameStream();
    if (_ownsServices) {
      WidgetsBinding.instance.removeObserver(this);
      _cameraService.stopCamera();
      _tfliteBackend.close();
      _ttsService.stop();
    }
    _phraseController.dispose();
    super.dispose();
  }

  Future<void> _onHolisticFrame(HolisticFrame frame) async {
    final rec = _recognizer;
    if (rec == null || _frameInFlight || !_shouldProcessFrames) return;
    _frameInFlight = true;
    try {
      final rnmCue = _rnmDetector.updateFromFrame(frame);
      if (rnmCue != RnmCue.neutral) {
        _activeRnmCue = rnmCue;
        _lastRnmActiveMs = frame.timestampMs;
      } else if (_activeRnmCue != RnmCue.neutral &&
          _phraseWords.isEmpty &&
          frame.timestampMs - _lastRnmActiveMs > 2400) {
        _activeRnmCue = RnmCue.neutral;
      }
      final snap = await rec.processFrame(frame);
      if (!mounted || !_shouldProcessFrames) return;

      final emitted = snap.newlyRecognizedSign;
      if (emitted != null && emitted.isNotEmpty) {
        _onSignRecognized(emitted);
        _hideCurrentSuggestions = false;
      } else if (snap.suggestions.isEmpty) {
        _hideCurrentSuggestions = false;
      }
      if (snap.autoLearnedVariant) {
        widget.onPendingChanged?.call();
      }
      // On natural signing pause: speak ONLY the newly composed clause once
      // (avoiding redundant word-by-word + sentence double TTS) and commit it!
      if (snap.phrasePauseDetected && _phraseWords.isNotEmpty) {
        _finalizeActiveClauseOnPause();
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
    _lastClauseGlosses = List<String>.unmodifiable(_phraseWords);
    _syncPhraseController();
    // Speak individual words immediately only when complete-phrase auto-read is OFF;
    // when ON, the natural composed Spanish clause is spoken cleanly once on pause.
    if (!_autoReadCompletePhrase) {
      _ttsService.speak(word, flush: true);
    }
    HapticFeedback.lightImpact();
  }

  void _finalizeActiveClauseOnPause() {
    if (_phraseWords.isEmpty) return;
    final clauseText = _composeActiveClauseText();
    _lastClauseGlosses = List<String>.unmodifiable(_phraseWords);
    _committedPrefixText = _joinClauses(_committedPrefixText, clauseText);
    _phraseWords.clear();
    _activeRnmCue = RnmCue.neutral;
    _rnmDetector.reset();
    _syncPhraseController();

    if (_autoReadCompletePhrase && clauseText.isNotEmpty) {
      _ttsService.speak(clauseText, flush: true);
    }
    final full = _phraseController.text.trim();
    if (full.isNotEmpty &&
        (_sessionHistory.isEmpty || _sessionHistory.first != full)) {
      _sessionHistory.insert(0, full);
      if (_sessionHistory.length > 25) _sessionHistory.removeLast();
    }
  }

  void _onPhraseManuallyEdited(String rawText) {
    // Store manual text as a finalized Spanish prefix and clear active LSC
    // glosses so subsequent signs normalize cleanly as a new LSC clause!
    _committedPrefixText = rawText.trim();
    _phraseWords.clear();
    _activeRnmCue = RnmCue.neutral;
    setState(() {});
  }

  String _composeActiveClauseText() {
    if (_phraseWords.isEmpty) return '';
    return _naturalSpanishMode
        ? LscSpanishNormalizer.normalize(
            _phraseWords,
            learnedPhrases: _selfLearningEngine.learnedPhrases,
            rnmCue: _activeRnmCue,
          )
        : _phraseWords.join(' ');
  }

  static String _joinClauses(String prefix, String clause) {
    final p = prefix.trim();
    final c = clause.trim();
    if (p.isEmpty) return c;
    if (c.isEmpty) return p;
    final sep = RegExp(r'[.!?…]$').hasMatch(p) ? ' ' : '. ';
    return '$p$sep$c';
  }

  void _syncPhraseController() {
    final text = _joinClauses(_committedPrefixText, _composeActiveClauseText());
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
    } else if (_committedPrefixText.isNotEmpty) {
      final parts = _committedPrefixText.split(RegExp(r'\s+'));
      if (parts.isNotEmpty) {
        _ttsService.speak(parts.last, flush: true, ignoreMute: true);
      }
    }
  }

  void _deleteLastWord() {
    if (_phraseWords.isEmpty && _committedPrefixText.isEmpty) return;
    setState(() {
      if (_phraseWords.isNotEmpty) {
        _phraseWords.removeLast();
        if (_phraseWords.isEmpty) {
          _activeRnmCue = RnmCue.neutral;
          _rnmDetector.reset();
        }
      } else {
        final tokens = _committedPrefixText.split(RegExp(r'\s+'));
        if (tokens.isNotEmpty) {
          tokens.removeLast();
          _committedPrefixText = tokens.join(' ');
        }
      }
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
      _committedPrefixText = '';
      _phraseWords.clear();
      _lastClauseGlosses = const [];
      _lastRecognizedWord = '';
      _activeRnmCue = RnmCue.neutral;
      _rnmDetector.reset();
      _phraseController.clear();
    });
  }

  Future<void> _switchCamera() async {
    try {
      if (widget.onSwitchCamera != null) {
        await widget.onSwitchCamera!();
      } else {
        await _cameraService.switchCamera();
      }
      _recognizer?.reset();
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('No se pudo cambiar la cámara: $e')),
        );
      }
    }
  }

  Future<void> _openCalibration() async {
    if (widget.onOpenCalibrationTab != null) {
      widget.onOpenCalibrationTab!(_lastRecognizedWord.isNotEmpty ? _lastRecognizedWord : null);
      return;
    }
    _pausedForModal = true;
    _detachFrameStream();
    await Navigator.of(context).push(
      MaterialPageRoute<void>(
        builder: (_) => PersonalCalibrationScreen(
          cameraService: _cameraService,
          vocabulary: _vocabulary,
          prototypeStore: _prototypeStore,
          cameraPermissionGranted: _cameraGranted,
        ),
      ),
    );
    if (!mounted) return;
    _pausedForModal = false;
    _recognizer?.reset();
    if (_shouldProcessFrames) _attachFrameStream();
    setState(() {});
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
                  SwitchListTile(
                    title: const Text('Leer frase completa al pausar'),
                    subtitle: const Text('Lee toda la secuencia al terminar varias señas'),
                    value: _autoReadCompletePhrase,
                    onChanged: (v) {
                      setState(() => _autoReadCompletePhrase = v);
                      setModalState(() {});
                    },
                  ),
                  SwitchListTile(
                    title: const Text('Autoaprendizaje inteligente de variantes'),
                    subtitle: const Text('Aprende tu estilo automáticamente cuando hay alta confianza'),
                    value: _selfLearningEngine.autoLearnEnabled,
                    onChanged: (v) {
                      setState(() => _selfLearningEngine.autoLearnEnabled = v);
                      _selfLearningEngine.saveToDisk();
                      setModalState(() {});
                    },
                  ),
                  SwitchListTile(
                    title: const Text('Deletreo A–Z en vivo (Dactilología)'),
                    subtitle: const Text('Reconoce letras estáticas sostenidas con una mano'),
                    value: _liveFingerspelling,
                    onChanged: (v) {
                      setState(() {
                        _liveFingerspelling = v;
                        _recognizer?.enableFingerspelling = v;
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

  void _openAvatarConfirmSheet() {
    final rec = _recognizer;
    final label = _lastRecognizedWord.isNotEmpty
        ? _lastRecognizedWord
        : (rec?.lastCapturedPredictedLabel ?? 'Hola');
    final activeGlosses = _phraseWords.isNotEmpty
        ? List<String>.from(_phraseWords)
        : List<String>.from(_lastClauseGlosses);
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      showDragHandle: true,
      builder: (_) => AvatarConfirmSheet(
        predictedLabel: label,
        capturedClip: rec?.lastCapturedClip,
        capturedEmbedding: rec?.lastCapturedEmbedding,
        currentPhraseGlosses: activeGlosses,
        currentComposedPhrase: _phraseController.text.trim(),
        vocabulary: _vocabulary,
        selfLearningEngine: _selfLearningEngine,
        onLearnedChanged: widget.onPendingChanged,
        onLabelCorrected: (actual) {
          setState(() {
            _lastRecognizedWord = actual;
            if (_phraseWords.isNotEmpty) {
              _phraseWords[_phraseWords.length - 1] = actual;
            } else if (_lastClauseGlosses.isNotEmpty) {
              final updated = List<String>.from(_lastClauseGlosses);
              updated[updated.length - 1] = actual;
              _lastClauseGlosses = updated;
              _committedPrefixText = '';
              _phraseWords.addAll(updated);
            } else {
              _phraseWords.add(actual);
            }
            _syncPhraseController();
          });
        },
        onPhraseLearned: (meaning) {
          setState(() {
            if (_phraseWords.isEmpty && _lastClauseGlosses.isNotEmpty) {
              _committedPrefixText = meaning;
            }
            _syncPhraseController();
          });
        },
      ),
    );
  }

  Future<void> _openConversationScreen() async {
    _pausedForModal = true;
    _detachFrameStream();
    await Navigator.of(context).push(
      MaterialPageRoute<void>(
        builder: (_) => ConversationScreen(
          cameraService: _cameraService,
          backend: _tfliteBackend,
          vocabulary: _vocabulary,
          prototypeStore: _prototypeStore,
          selfLearningEngine: _selfLearningEngine,
          ttsService: _ttsService,
          cameraPermissionGranted: _cameraGranted,
        ),
      ),
    );
    if (!mounted) return;
    _pausedForModal = false;
    _recognizer?.reset();
    if (_shouldProcessFrames) _attachFrameStream();
    setState(() {});
  }

  void _openSpanishToLscSheet() {
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      showDragHandle: true,
      builder: (_) => SpanishToLscSheet(
        vocabulary: _vocabulary,
        selfLearningEngine: _selfLearningEngine,
      ),
    );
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
                _onPhraseManuallyEdited(item);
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
      _pausedForModal = true;
      _detachFrameStream();
      await Navigator.of(context).push(
        MaterialPageRoute<void>(
          builder: (_) => CaptureScreen(
            cameraService: _cameraService,
            vocabulary: _vocabulary,
          ),
        ),
      );
      if (!mounted) return;
      _pausedForModal = false;
      _recognizer?.reset();
      if (_shouldProcessFrames) _attachFrameStream();
    }
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final phase = _snapshot?.phase ?? RecognizerPhase.waiting;
    final confidence = _snapshot?.confidence ?? 0.0;
    final framing = _latestFrame?.evaluateFraming();

    return SafeArea(
      child: Column(
        children: [
          // Top bar (overflow-safe down to 320 dp narrow viewports)
          Padding(
            padding: const EdgeInsets.fromLTRB(12, 8, 8, 6),
            child: Row(
              children: [
                Icon(Icons.sign_language_rounded,
                    color: scheme.primary, size: 22),
                const SizedBox(width: 6),
                Expanded(
                  child: Row(
                    children: [
                      Flexible(
                        child: Text(
                          'Signia LSC',
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style:
                              Theme.of(context).textTheme.titleMedium?.copyWith(
                                    fontWeight: FontWeight.w800,
                                  ),
                        ),
                      ),
                      const SizedBox(width: 6),
                      Flexible(
                        child: InkWell(
                          borderRadius: BorderRadius.circular(20),
                          onTap: _openContextSheet,
                          child: Container(
                            padding: const EdgeInsets.symmetric(
                                horizontal: 8, vertical: 4),
                            decoration: BoxDecoration(
                              color: _isModelReady
                                  ? scheme.primaryContainer
                                  : scheme.errorContainer,
                              borderRadius: BorderRadius.circular(20),
                            ),
                            child: Row(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                Flexible(
                                  child: Text(
                                    _isModelReady
                                        ? _activeContext.name
                                        : 'SIN MODELO',
                                    maxLines: 1,
                                    overflow: TextOverflow.ellipsis,
                                    style: Theme.of(context)
                                        .textTheme
                                        .labelSmall
                                        ?.copyWith(
                                          fontWeight: FontWeight.w700,
                                          color: _isModelReady
                                              ? scheme.onPrimaryContainer
                                              : scheme.onErrorContainer,
                                        ),
                                  ),
                                ),
                                if (_isModelReady) ...[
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
                      ),
                    ],
                  ),
                ),
                IconButton(
                  visualDensity: VisualDensity.compact,
                  constraints:
                      const BoxConstraints(minWidth: 34, minHeight: 34),
                  padding: const EdgeInsets.all(6),
                  tooltip: 'Modo Conversación (Voz ↔ Muñeco 3D)',
                  onPressed: _openConversationScreen,
                  icon: const Icon(Icons.forum_outlined, size: 20),
                ),
                IconButton(
                  visualDensity: VisualDensity.compact,
                  constraints:
                      const BoxConstraints(minWidth: 34, minHeight: 34),
                  padding: const EdgeInsets.all(6),
                  tooltip: 'Traducir Español → Muñeco 3D LSC',
                  onPressed: _openSpanishToLscSheet,
                  icon: const Icon(Icons.swap_horiz_rounded, size: 20),
                ),
                IconButton(
                  visualDensity: VisualDensity.compact,
                  constraints:
                      const BoxConstraints(minWidth: 34, minHeight: 34),
                  padding: const EdgeInsets.all(6),
                  tooltip: 'Historial de sesión',
                  onPressed: _openHistorySheet,
                  icon: const Icon(Icons.history_rounded, size: 20),
                ),
                IconButton(
                  visualDensity: VisualDensity.compact,
                  constraints:
                      const BoxConstraints(minWidth: 34, minHeight: 34),
                  padding: const EdgeInsets.all(6),
                  tooltip: 'Cambiar tema claro/oscuro',
                  onPressed: widget.onToggleTheme,
                  icon: Icon(
                    widget.themeMode == ThemeMode.dark
                        ? Icons.light_mode_rounded
                        : Icons.dark_mode_rounded,
                    size: 20,
                  ),
                ),
                IconButton(
                  visualDensity: VisualDensity.compact,
                  constraints:
                      const BoxConstraints(minWidth: 34, minHeight: 34),
                  padding: const EdgeInsets.all(6),
                  tooltip: 'Modo captura (desarrollo)',
                  onPressed: _openCaptureModeProtected,
                  icon: const Icon(Icons.dataset_outlined, size: 20),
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
                    if (_shouldProcessFrames &&
                        _cameraGranted &&
                        defaultTargetPlatform == TargetPlatform.android)
                      const AndroidView(
                        viewType: 'com.signia/camera_preview',
                        creationParamsCodec: StandardMessageCodec(),
                      )
                    else
                      Container(
                        color: scheme.surfaceContainerHighest,
                        alignment: Alignment.center,
                        padding: const EdgeInsets.all(16),
                        child: SingleChildScrollView(
                          child: Column(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              Icon(Icons.videocam_off_rounded,
                                  size: 40, color: scheme.outline),
                              const SizedBox(height: 8),
                              Text(
                                _errorMsg ??
                                    'Activa el permiso de cámara para traducir LSC en tiempo real sin conexión.',
                                textAlign: TextAlign.center,
                              ),
                              const SizedBox(height: 10),
                              FilledButton.icon(
                                onPressed: widget.onRequestCameraPermission ??
                                    _initCameraStandalone,
                                icon: const Icon(Icons.camera_alt_rounded),
                                label: const Text('Activar cámara'),
                              ),
                            ],
                          ),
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

                    if (_showTtsWarning)
                      Positioned(
                        bottom: 12,
                        right: 12,
                        child: ActionChip(
                          avatar: const Icon(Icons.record_voice_over_rounded,
                              size: 16),
                          label: const Text('Configurar voz es-CO'),
                          onPressed: () async {
                            await _ttsService.openTtsSettings();
                            if (widget.onDismissTtsWarning != null) {
                              widget.onDismissTtsWarning!();
                            } else if (mounted) {
                              setState(() => _localTtsWarningVisible = false);
                            }
                          },
                        ),
                      ),

                    // Subtle framing advice banner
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
            margin: const EdgeInsets.fromLTRB(12, 10, 12, 8),
            padding: const EdgeInsets.fromLTRB(16, 12, 16, 10),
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
                // Status + optional RNM indicator + confidence bar
                Row(
                  children: [
                    _StatusChip(phase: phase),
                    if (_activeRnmCue == RnmCue.question ||
                        _activeRnmCue == RnmCue.negation) ...[
                      const SizedBox(width: 6),
                      Container(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 8,
                          vertical: 3,
                        ),
                        decoration: BoxDecoration(
                          color: scheme.secondaryContainer,
                          borderRadius: BorderRadius.circular(14),
                        ),
                        child: Text(
                          _activeRnmCue == RnmCue.question
                              ? 'RNM: ¿?'
                              : 'RNM: No',
                          style: Theme.of(context)
                              .textTheme
                              .labelSmall
                              ?.copyWith(
                                fontWeight: FontWeight.w700,
                                color: scheme.onSecondaryContainer,
                              ),
                        ),
                      ),
                    ],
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

                // Large recognized word + 3D Avatar confirmation pill
                Row(
                  children: [
                    Expanded(
                      child: Text(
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
                    ),
                    const SizedBox(width: 8),
                    ActionChip(
                      avatar: Icon(Icons.view_in_ar_rounded,
                          size: 16, color: scheme.primary),
                      visualDensity: VisualDensity.compact,
                      label: const Text('Muñeco 3D'),
                      onPressed: _openAvatarConfirmSheet,
                    ),
                  ],
                ),

                // "¿Intentaste decir...?" integrates directly into the phrase
                // and quietly queues the captured variant for later training in Calibrar.
                if (!_hideCurrentSuggestions &&
                    (_snapshot?.suggestions.isNotEmpty ?? false)) ...[
                  const SizedBox(height: 6),
                  Row(
                    children: [
                      Icon(Icons.help_outline_rounded,
                          size: 14, color: scheme.secondary),
                      const SizedBox(width: 4),
                      Text(
                        '¿Intentaste decir...?',
                        style: Theme.of(context).textTheme.labelSmall?.copyWith(
                              color: scheme.secondary,
                              fontWeight: FontWeight.w700,
                            ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 4),
                  Wrap(
                    spacing: 8,
                    children: [
                      for (final sug in _snapshot!.suggestions)
                        ActionChip(
                          avatar: const Icon(Icons.add_circle_outline_rounded,
                              size: 15),
                          visualDensity: VisualDensity.compact,
                          label: Text(
                            '${sug.label} (${(sug.probability * 100).round()}%)',
                          ),
                          onPressed: () {
                            final rec = _recognizer;
                            final emb = rec?.lastCapturedEmbedding;
                            final clip = rec?.lastCapturedClip;
                            final pred = rec?.lastCapturedPredictedLabel;
                            setState(() {
                              _hideCurrentSuggestions = true;
                              _onSignRecognized(sug.label);
                            });
                            if (emb != null) {
                              _selfLearningEngine
                                  .queuePendingVariant(
                                    label: sug.label,
                                    predictedLabel: pred,
                                    embedding: emb,
                                    capturedClip: clip,
                                  )
                                  .then((_) => widget.onPendingChanged?.call());
                            }
                          },
                        ),
                    ],
                  ),
                ],
                const SizedBox(height: 8),

                // Live phrase builder
                PhraseBar(
                  controller: _phraseController,
                  onChanged: _onPhraseManuallyEdited,
                  onSpeakPhrase: _speakFullPhrase,
                  onRepeatLast: _repeatLastWord,
                  onDeleteLast: _deleteLastWord,
                  onClear: _clearPhrase,
                  hasWords: _phraseController.text.trim().isNotEmpty,
                ),
                const SizedBox(height: 8),

                // Quick action bar (equal-flex slots prevent overflow on 320 dp screens)
                Row(
                  children: [
                    Expanded(
                      child: _QuickActionBtn(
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
                    ),
                    Expanded(
                      child: _QuickActionBtn(
                        icon: Icons.cameraswitch_rounded,
                        label: 'Cámara',
                        onTap: _switchCamera,
                      ),
                    ),
                    Expanded(
                      child: _QuickActionBtn(
                        icon: Icons.auto_fix_high_rounded,
                        label: 'Calibrar',
                        active: !_prototypeStore.isEmpty,
                        onTap: _openCalibration,
                      ),
                    ),
                    Expanded(
                      child: _QuickActionBtn(
                        icon: Icons.layers_rounded,
                        label: 'Capas',
                        active: _liveFingerspelling,
                        onTap: _openLayersSheet,
                      ),
                    ),
                    Expanded(
                      child: _QuickActionBtn(
                        icon: Icons.menu_book_rounded,
                        label: 'Guía',
                        onTap: _openGuideSheet,
                      ),
                    ),
                    Expanded(
                      child: _QuickActionBtn(
                        icon: Icons.analytics_outlined,
                        label: 'Diag.',
                        active: _showDiagnostics,
                        onTap: () =>
                            setState(() => _showDiagnostics = !_showDiagnostics),
                      ),
                    ),
                  ],
                ),
              ],
            ),
          ),
        ],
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
        padding: const EdgeInsets.symmetric(horizontal: 2, vertical: 6),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(icon, size: 21, color: fg),
            const SizedBox(height: 2),
            Text(
              label,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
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
            Text(
                'FPS: $fps | TFLite: ${lat}ms | E:${(s?.motionEnergy ?? 0.0).toStringAsFixed(2)}'),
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
