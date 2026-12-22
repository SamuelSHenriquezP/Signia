import 'dart:async';
import 'dart:ui';

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../camera/camera_service.dart';
import '../camera/holistic_frame.dart';
import '../ml/avatar_pose_3d.dart';
import '../ml/fingerspelling_engine.dart';
import '../ml/prototype_store.dart';
import '../ml/realtime_sign_recognizer.dart';
import '../ml/rnm_grammar_detector.dart';
import '../ml/self_learning_engine.dart';
import '../ml/sign_context_presets.dart';
import '../ml/sign_decision_engine.dart';
import '../ml/sign_vocabulary.dart';
import '../ml/tflite_backend.dart';
import '../speech/lsc_spanish_normalizer.dart';
import '../speech/offline_stt_service.dart';
import '../speech/offline_tts_service.dart';
import '../speech/spanish_to_lsc_translator.dart';
import 'avatar_confirm_sheet.dart';
import 'capture_screen.dart';
import 'conversation_screen.dart';
import 'holistic_overlay_painter.dart';
import 'humanoid_avatar_3d.dart';
import 'personal_calibration_screen.dart';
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
  final OfflineSttService _sttService = OfflineSttService();
  final RnmGrammarDetector _rnmDetector = RnmGrammarDetector();
  RnmCue _activeRnmCue = RnmCue.neutral;
  int _lastRnmActiveMs = -100000;

  // Live 3D Avatar overlay mode: 0 = hidden, 1 = floating PiP, 2 = expanded
  int _avatarMode = 0;
  int _modeBeforeReply = 0;
  bool _isListeningVoice = false;
  AvatarClip3D? _voiceReplyClip;
  String _voiceReplyText = '';
  Timer? _voiceReplyTimer;
  final List<({bool fromVoice, String text})> _recentTurns = [];

  SignVocabulary _vocabulary = SignVocabulary.fallbackDefault;
  SignContextPreset _activeContext = SignContextPreset.defaults.first;
  RealtimeSignRecognizer? _recognizer;
  StreamSubscription<HolisticFrame>? _frameSub;
  Timer? _trackingTimeout;

  HolisticFrame? _latestFrame;
  RecognitionSnapshot? _snapshot;
  OverlayLayerConfig _overlayLayers = const OverlayLayerConfig(
    showBody: false, showFace: false, showMotionTrail: false,
  );

  bool _localCameraPermissionGranted = false;
  bool _localModelReady = false;
  bool _localTtsWarningVisible = false;
  String? _localStatusError;

  bool _showDiagnostics = false;
  bool _isMuted = false;
  bool _naturalSpanishMode = true;
  bool _autoReadCompletePhrase = true;
  bool _interactiveLearningMode = true;
  bool _liveFingerspelling = false;
  bool _frameInFlight = false;
  bool _hasPendingFrame = false;
  bool _latestFrameIngested = false;
  AvatarPose3D? _livePose;
  bool _pausedForModal = false;
  List<ClassScore> _suggestions = const [];
  Timer? _suggestionTimer;
  String? _confirmQuestionWord;
  Timer? _confirmQuestionTimer;
  bool _unrecognizedPromptVisible = false;
  Timer? _unrecognizedPromptTimer;
  String? _learningFeedbackBanner;
  Timer? _learningFeedbackTimer;
  AvatarClip3D? _acceptedClip;
  List<HolisticFrame>? _acceptedRawFrames;
  List<double>? _acceptedEmbedding;
  AvatarClip3D? _unrecognizedClip;
  List<HolisticFrame>? _unrecognizedRawFrames;
  List<double>? _unrecognizedEmbedding;
  String _prefixBeforeLastClause = '';
  RnmCue _lastClauseCue = RnmCue.neutral;
  bool _reviewing = false;

  String _lastRecognizedWord = '';
  int _lastAcceptedWordMs = -100000;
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
  String? get _errorMsg => _localStatusError ?? widget.statusError;
  bool get _shouldProcessFrames => widget.isActive && !_pausedForModal;

  @override
  void initState() {
    super.initState();
    _ownsServices = widget.cameraService == null;
    _cameraService = widget.cameraService ?? CameraService();
    _ttsService = widget.ttsService ?? OfflineTtsService();
    _isMuted = _ttsService.isMuted;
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
    _dismissSuggestions();
    _dismissActiveQuestions();
    _snapshot = null;
    _hasPendingFrame = false;
    _latestFrameIngested = false;
    _rnmDetector.reset();
    _activeRnmCue = RnmCue.neutral;
    _lastRnmActiveMs = -100000;
  }

  @override
  void didUpdateWidget(covariant TranslatorScreen oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.cameraPermissionGranted != widget.cameraPermissionGranted ||
        oldWidget.resumeEpoch != widget.resumeEpoch) {
      _watchTracking();
    }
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
    _frameSub = _cameraService.holisticFrames.listen(
      _onHolisticFrame,
      onError: (Object error) {
        _trackingTimeout?.cancel();
        if (!mounted) return;
        setState(() {
          _localStatusError = error is PlatformException
              ? error.message ?? 'Error de seguimiento'
              : 'Error de seguimiento';
        });
      },
    );
    _watchTracking();
  }

  void _watchTracking() {
    _trackingTimeout?.cancel();
    if (!_cameraGranted || !_shouldProcessFrames || _reviewing) return;
    _trackingTimeout = Timer(const Duration(seconds: 5), () {
      if (!mounted || !_shouldProcessFrames) return;
      setState(() {
        _latestFrame = null;
        _livePose = null;
        _snapshot = null;
        _localStatusError = 'Sin respuesta de la cámara';
      });
    });
  }

  void _detachFrameStream() {
    _trackingTimeout?.cancel();
    _frameSub?.cancel();
    _frameSub = null;
  }

  @override
  void dispose() {
    _voiceReplyTimer?.cancel();
    _suggestionTimer?.cancel();
    _confirmQuestionTimer?.cancel();
    _unrecognizedPromptTimer?.cancel();
    _learningFeedbackTimer?.cancel();
    _sttService.stop();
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

  Future<void> _handleVoiceListen() async {
    if (_isListeningVoice) {
      await _sttService.stop();
      if (mounted) setState(() => _isListeningVoice = false);
      return;
    }

    if (defaultTargetPlatform != TargetPlatform.android) {
      _openSpanishToLscSheet();
      return;
    }

    var granted = await _sttService.hasAudioPermission();
    if (!granted) {
      granted = await _sttService.requestAudioPermission();
    }
    if (!granted || !mounted) return;

    setState(() => _isListeningVoice = true);
    try {
      final spoken = await _sttService.listenOnce();
      if (!mounted) return;
      setState(() => _isListeningVoice = false);
      if (spoken != null && spoken.trim().isNotEmpty) {
        _playVoiceReplyInLsc(spoken.trim());
      }
    } catch (_) {
      if (mounted) setState(() => _isListeningVoice = false);
    }
  }

  void _playVoiceReplyInLsc(String text) {
    final customLabels =
        _selfLearningEngine.prototypeStore.all.map((p) => p.label);
    final res = SpanishToLscTranslator.translate(
      text,
      vocabulary: _vocabulary,
      learnedPhrases: _selfLearningEngine.learnedPhrases,
      customLabels: customLabels,
    );
    final clips = <AvatarClip3D>[];
    for (final tok in res.tokens) {
      if (tok.isFingerspelled) {
        clips.add(FingerspellingEngine.buildWordClip(tok.text));
      } else {
        final refs = _selfLearningEngine.referenceClipsFor(tok.text);
        clips.add(refs.length > 1 ? refs.last : refs.first);
      }
    }
    if (clips.isEmpty) return;
    final stitched = AvatarClip3D.concatenate(
      clips,
      label: text,
      sourceTag: 'Respuesta en LSC',
    );
    _voiceReplyTimer?.cancel();
    setState(() {
      if (_voiceReplyClip == null) _modeBeforeReply = _avatarMode;
      _voiceReplyClip = stitched;
      _voiceReplyText = text;
      _avatarMode = 2; // Expand avatar so the LSC sign reply is crystal clear
      _recentTurns.add((fromVoice: true, text: text));
      if (_recentTurns.length > 2) _recentTurns.removeAt(0);
    });
    _voiceReplyTimer = Timer(
      Duration(milliseconds: stitched.durationMs + 1400),
      () {
        if (!mounted) return;
        setState(() {
          _voiceReplyClip = null;
          _voiceReplyText = '';
          _avatarMode = _modeBeforeReply;
        });
      },
    );
  }

  void _openMoreOptionsSheet() {
    showModalBottomSheet<void>(
      context: context,
      showDragHandle: true,
      builder: (ctx) {
        return SafeArea(
          child: ListView(
            shrinkWrap: true,
            padding: const EdgeInsets.fromLTRB(8, 0, 8, 16),
            children: [
              ListTile(
                leading: const Icon(Icons.auto_fix_high_rounded),
                title: const Text('Enseñar mi estilo a la muñeca'),
                subtitle: const Text('Calibración personal y autoaprendizaje'),
                onTap: () {
                  Navigator.pop(ctx);
                  _openCalibration();
                },
              ),
              ListTile(
                leading: const Icon(Icons.cloud_upload_outlined),
                title: const Text('Enviar datos a desarrollo'),
                subtitle: Text(
                  _selfLearningEngine.savedDevFeedbackCount > 0 ||
                          _selfLearningEngine.totalReferenceClips > 0
                      ? '${_selfLearningEngine.savedDevFeedbackCount > 0 ? _selfLearningEngine.savedDevFeedbackCount : _selfLearningEngine.totalReferenceClips} muestras guardadas · Descargas/Signia y compartir'
                      : 'Guarda tus confirmaciones y correcciones en .jsonl',
                ),
                onTap: () {
                  Navigator.pop(ctx);
                  _sendFeedbackToDevelopment();
                },
              ),
              ListTile(
                leading: const Icon(Icons.forum_outlined),
                title: const Text('Modo Conversación (Voz ↔ Señas)'),
                onTap: () {
                  Navigator.pop(ctx);
                  _openConversationScreen();
                },
              ),
              ListTile(
                leading: const Icon(Icons.translate_rounded),
                title: const Text('Escribir texto → Muñeco 3D LSC'),
                onTap: () {
                  Navigator.pop(ctx);
                  _openSpanishToLscSheet();
                },
              ),
              ListTile(
                leading: const Icon(Icons.tune_rounded),
                title: Text('Contexto: ${_activeContext.name}'),
                onTap: () {
                  Navigator.pop(ctx);
                  _openContextSheet();
                },
              ),
              ListTile(
                leading: const Icon(Icons.layers_rounded),
                title: const Text('Capas visuales y ajustes de lectura'),
                onTap: () {
                  Navigator.pop(ctx);
                  _openLayersSheet();
                },
              ),
              ListTile(
                leading: const Icon(Icons.menu_book_rounded),
                title: const Text('Guía de señas LSC'),
                onTap: () {
                  Navigator.pop(ctx);
                  _openGuideSheet();
                },
              ),
              ListTile(
                leading: const Icon(Icons.history_rounded),
                title: const Text('Historial de sesión'),
                onTap: () {
                  Navigator.pop(ctx);
                  _openHistorySheet();
                },
              ),
              ListTile(
                leading: Icon(
                  widget.themeMode == ThemeMode.dark
                      ? Icons.light_mode_rounded
                      : Icons.dark_mode_rounded,
                ),
                title: Text(
                  widget.themeMode == ThemeMode.dark
                      ? 'Cambiar a tema claro'
                      : 'Cambiar a tema oscuro',
                ),
                onTap: () {
                  Navigator.pop(ctx);
                  widget.onToggleTheme();
                },
              ),
              ListTile(
                leading: const Icon(Icons.analytics_outlined),
                title: Text(_showDiagnostics
                    ? 'Ocultar diagnóstico técnico'
                    : 'Mostrar diagnóstico técnico'),
                onTap: () {
                  Navigator.pop(ctx);
                  setState(() => _showDiagnostics = !_showDiagnostics);
                },
              ),
              ListTile(
                leading: const Icon(Icons.dataset_outlined),
                title: const Text('Modo captura (desarrollo)'),
                onTap: () {
                  Navigator.pop(ctx);
                  _openCaptureModeProtected();
                },
              ),
            ],
          ),
        );
      },
    );
  }

  Future<void> _onHolisticFrame(
    HolisticFrame frame, {
    bool alreadyIngested = false,
  }) async {
    final rec = _recognizer;
    if (!mounted || rec == null || !_shouldProcessFrames || _reviewing) return;
    // Paint immediately. Avoid building the full 3D avatar pose when the avatar
    // is hidden and no face landmarks need RNM analysis.
    if (!identical(frame, _latestFrame)) {
      final needsPose = _avatarMode > 0 || frame.hasFace;
      setState(() {
        _latestFrame = frame;
        _livePose = needsPose ? AvatarPose3D.fromHolisticFrame(frame) : null;
      });
    }
    if (_frameInFlight) {
      // Keep every intermediate trajectory frame inside the recognizer window
      // while async TFLite runs so fast signs never lose peak motion frames.
      rec.ingestFrame(frame);
      _hasPendingFrame = true;
      _latestFrameIngested = true;
      return;
    }
    _watchTracking();
    _frameInFlight = true;
    try {
      final rnmCue = _rnmDetector.updateFromFrame(frame, pose: _livePose);
      if (rnmCue != RnmCue.neutral) {
        _activeRnmCue = rnmCue;
        _lastRnmActiveMs = frame.timestampMs;
      } else if (_activeRnmCue != RnmCue.neutral &&
          _phraseWords.isEmpty &&
          frame.timestampMs - _lastRnmActiveMs > 2400) {
        _activeRnmCue = RnmCue.neutral;
      }
      final snap = await rec.processFrame(
        frame,
        alreadyIngested: alreadyIngested,
      );
      if (!mounted || !_shouldProcessFrames || _reviewing ||
          rec != _recognizer) {
        return;
      }

      final emitted = snap.newlyRecognizedSign;
      if (emitted != null && emitted.isNotEmpty) {
        _onSignRecognized(emitted);
        _dismissSuggestions();
        _dismissUnrecognizedPrompt();
      } else if (snap.suggestions.isNotEmpty) {
        _suggestions = snap.suggestions;
        _dismissConfirmQuestion();
        _dismissUnrecognizedPrompt();
        _suggestionTimer?.cancel();
        _suggestionTimer = Timer(const Duration(seconds: 4), () {
          if (mounted) setState(_dismissSuggestions);
        });
      } else if (snap.unrecognizedGestureDetected &&
          _interactiveLearningMode &&
          _suggestions.isEmpty &&
          _confirmQuestionWord == null) {
        _unrecognizedClip = rec.lastUnrecognizedClip;
        _unrecognizedRawFrames = rec.lastUnrecognizedRawFrames;
        _unrecognizedEmbedding = rec.lastUnrecognizedEmbedding;
        if (_unrecognizedEmbedding != null) {
          _unrecognizedPromptVisible = true;
          _unrecognizedPromptTimer?.cancel();
          _unrecognizedPromptTimer = Timer(const Duration(seconds: 7), () {
            if (mounted) setState(_dismissUnrecognizedPrompt);
          });
        }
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
        if (_isModelReady) _localStatusError = null;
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
    } on PlatformException catch (e) {
      if (e.code != 'TFLITE_BUSY' && mounted) {
        setState(() {
          _localStatusError = 'IA: ${e.message ?? e.code}';
        });
      }
    } catch (e) {
      if (mounted) {
        setState(() {
          _localStatusError = 'IA: $e';
        });
      }
    } finally {
      _frameInFlight = false;
      final next = _hasPendingFrame ? _latestFrame : null;
      final nextIngested = _latestFrameIngested;
      _hasPendingFrame = false;
      _latestFrameIngested = false;
      if (next != null && mounted && _shouldProcessFrames) {
        unawaited(_onHolisticFrame(next, alreadyIngested: nextIngested));
      }
    }
  }

  void _dismissSuggestions() {
    _suggestionTimer?.cancel();
    _suggestions = const [];
  }

  void _dismissConfirmQuestion() {
    _confirmQuestionTimer?.cancel();
    _confirmQuestionWord = null;
  }

  void _dismissUnrecognizedPrompt() {
    _unrecognizedPromptTimer?.cancel();
    _unrecognizedPromptVisible = false;
  }

  void _dismissActiveQuestions() {
    _dismissConfirmQuestion();
    _dismissUnrecognizedPrompt();
  }

  void _showLearningFeedback(String message) {
    _learningFeedbackTimer?.cancel();
    setState(() => _learningFeedbackBanner = message);
    _learningFeedbackTimer = Timer(const Duration(seconds: 3), () {
      if (mounted) setState(() => _learningFeedbackBanner = null);
    });
  }

  Future<void> _sendFeedbackToDevelopment() async {
    final res = await _selfLearningEngine.exportAndSendToDevelopment(
      openShareSheet: true,
    );
    if (!mounted) return;
    if (res.totalSamples == 0) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text(
            'Aún no hay muestras guardadas. Confirma, corrige o enseña señas primero.',
          ),
        ),
      );
      return;
    }
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(
          '${res.totalSamples} muestras listas en ${res.savedLocation ?? "Descargas/Signia"}',
        ),
      ),
    );
  }

  Future<void> _confirmQuestionYes() async {
    final word = _confirmQuestionWord;
    if (word == null || word.isEmpty) return;
    final emb = _acceptedEmbedding;
    final clip = _acceptedClip;
    final raw = _acceptedRawFrames;
    setState(_dismissConfirmQuestion);
    final res = await _selfLearningEngine.confirmOrCorrectSign(
      confirmedLabel: word,
      predictedLabel: word,
      embedding: emb,
      capturedClip: clip,
      rawFrames: raw,
      feedbackType: 'confirmed',
    );
    widget.onPendingChanged?.call();
    if (!mounted) return;
    HapticFeedback.selectionClick();
    _showLearningFeedback(
      'IA aprendió «${res.label}» · ${res.totalSamples} reps',
    );
  }

  Future<void> _acceptSuggestionAndLearn(ClassScore sug) async {
    final rec = _recognizer;
    final emb = rec?.lastCapturedEmbedding;
    final clip = rec?.lastCapturedClip;
    final raw = rec?.lastCapturedRawFrames;
    final pred = rec?.lastCapturedPredictedLabel;
    setState(() {
      _dismissSuggestions();
      _dismissActiveQuestions();
      _onSignRecognized(sug.label, askConfirmation: false);
      _rebuildRecognizer();
      if (_latestFrame?.hasAnyHand == true) {
        _recognizer?.markPhrasePending(_latestFrame!.timestampMs);
      } else {
        _finalizeActiveClauseOnPause();
      }
    });
    if (emb != null) {
      final res = await _selfLearningEngine.confirmOrCorrectSign(
        confirmedLabel: sug.label,
        predictedLabel: pred,
        embedding: emb,
        capturedClip: clip,
        rawFrames: raw,
        feedbackType: 'confirmed',
      );
      widget.onPendingChanged?.call();
      if (mounted) {
        _showLearningFeedback(
          'IA aprendió «${res.label}» · ${res.totalSamples} reps',
        );
      }
    }
  }

  Future<void> _openTeachUnknownSheet({
    AvatarClip3D? clip,
    List<HolisticFrame>? rawFrames,
    List<double>? embedding,
  }) async {
    if (_reviewing) return;
    _reviewing = true;
    _trackingTimeout?.cancel();
    _ttsService.stop();
    _dismissSuggestions();
    _dismissActiveQuestions();
    await showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      showDragHandle: true,
      builder: (_) => AvatarConfirmSheet(
        predictedLabel: '',
        capturedClip: clip,
        capturedRawFrames: rawFrames,
        capturedEmbedding: embedding,
        currentPhraseGlosses: const [],
        currentComposedPhrase: '',
        vocabulary: _vocabulary,
        selfLearningEngine: _selfLearningEngine,
        isUnknownGesture: true,
        onLearnedChanged: widget.onPendingChanged,
        onLabelCorrected: (taughtLabel) {
          if (!mounted) return;
          setState(() {
            _onSignRecognized(taughtLabel, askConfirmation: false);
          });
          final reps = _selfLearningEngine.repetitionCountFor(taughtLabel);
          _showLearningFeedback('IA aprendió «$taughtLabel» · $reps reps');
        },
      ),
    );
    if (!mounted) return;
    setState(() {
      _reviewing = false;
      _dismissSuggestions();
      _dismissActiveQuestions();
      _rebuildRecognizer();
      if (_phraseWords.isNotEmpty && _latestFrame != null) {
        _recognizer?.markPhrasePending(_latestFrame!.timestampMs);
      }
    });
    _watchTracking();
  }

  String _trackingHint() {
    final f = _latestFrame;
    if (!_cameraGranted) return 'Activa la cámara para empezar';
    if (_errorMsg != null) return 'No se pudo leer la seña';
    if (f == null) return 'Preparando la cámara…';
    if (_suggestions.isNotEmpty) return 'Elige una opción o repite la seña';
    if (!f.hasAnyHand) return 'Levanta una mano para empezar';
    if (!f.hasPose && !f.hasFace) {
      return 'Aléjate un poco para mostrar el rostro y los hombros';
    }
    return 'Prueba «Hola» con la mano abierta junto a la sien';
  }

  void _onSignRecognized(String word, {bool askConfirmation = true}) {
    final nowMs = DateTime.now().millisecondsSinceEpoch;
    // Short UI safety debounce only; SignDecisionEngine owns neutral-dip and
    // repeat-cooldown logic so intentional repeats after lowering hands work.
    if (_lastRecognizedWord.isNotEmpty &&
        word.trim().toLowerCase() == _lastRecognizedWord.trim().toLowerCase() &&
        nowMs - _lastAcceptedWordMs < 400) {
      return;
    }
    final rec = _recognizer;
    // Preserve the accepted sample even if a later guess replaces the live clip.
    _acceptedClip = rec?.lastCapturedClip;
    _acceptedRawFrames = rec?.lastCapturedRawFrames;
    _acceptedEmbedding = rec?.lastCapturedEmbedding;
    _lastRecognizedWord = word;
    _lastAcceptedWordMs = nowMs;
    _phraseWords.add(word);
    _lastClauseGlosses = List<String>.unmodifiable(_phraseWords);
    _syncPhraseController();
    if (askConfirmation && _interactiveLearningMode) {
      _confirmQuestionWord = word;
      _confirmQuestionTimer?.cancel();
      _confirmQuestionTimer = Timer(const Duration(seconds: 8), () {
        if (mounted) setState(_dismissConfirmQuestion);
      });
    } else {
      _dismissConfirmQuestion();
    }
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
    _prefixBeforeLastClause = _committedPrefixText;
    _lastClauseCue = _activeRnmCue;
    _committedPrefixText = _joinClauses(_committedPrefixText, clauseText);
    _phraseWords.clear();
    _activeRnmCue = RnmCue.neutral;
    _rnmDetector.reset();
    _syncPhraseController();

    if (_autoReadCompletePhrase && clauseText.isNotEmpty) {
      _ttsService.speak(clauseText, flush: true);
    }
    if (clauseText.isNotEmpty) {
      _recentTurns.add((fromVoice: false, text: clauseText));
      if (_recentTurns.length > 2) _recentTurns.removeAt(0);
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
    _lastRecognizedWord = '';
    _lastClauseGlosses = const [];
    _acceptedClip = null;
    _acceptedEmbedding = null;
    _phraseWords.clear();
    _activeRnmCue = RnmCue.neutral;
    setState(() {});
  }

  String _composeActiveClauseText() => _composeGlosses(_phraseWords);

  String _composeGlosses(List<String> words, {RnmCue? cue}) {
    if (words.isEmpty) return '';
    return _naturalSpanishMode
        ? LscSpanishNormalizer.normalize(
            words,
            learnedPhrases: _selfLearningEngine.learnedPhrases,
            rnmCue: cue ?? _activeRnmCue,
          )
        : words.join(' ');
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

  void _clearPhrase() {
    final current = _phraseController.text.trim();
    setState(() {
      if (current.isNotEmpty &&
          (_sessionHistory.isEmpty || _sessionHistory.first != current)) {
        _sessionHistory.insert(0, current);
      }
      _committedPrefixText = '';
      _prefixBeforeLastClause = '';
      _acceptedClip = null;
      _acceptedEmbedding = null;
      _recentTurns.clear();
      _resetTransientBuffersOnResume();
      _rebuildRecognizer();
      _ttsService.stop();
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
      _resetTransientBuffersOnResume();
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
                    title: const Text('Aprendizaje activo (la IA pregunta)'),
                    subtitle: const Text(
                      'Pregunta si acertó o qué seña hiciste para aprender en cada repetición',
                    ),
                    value: _interactiveLearningMode,
                    onChanged: (v) {
                      setState(() {
                        _interactiveLearningMode = v;
                        if (!v) _dismissActiveQuestions();
                      });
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

  Future<void> _openAvatarConfirmSheet() async {
    if (_reviewing || _lastRecognizedWord.isEmpty) return;
    _reviewing = true;
    _trackingTimeout?.cancel();
    _ttsService.stop();
    final label = _lastRecognizedWord;
    final activeGlosses = _phraseWords.isNotEmpty
        ? List<String>.from(_phraseWords)
        : List<String>.from(_lastClauseGlosses);
    await showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      showDragHandle: true,
      builder: (_) => AvatarConfirmSheet(
        predictedLabel: label,
        capturedClip: _acceptedClip,
        capturedRawFrames: _acceptedRawFrames,
        capturedEmbedding: _acceptedEmbedding,
        currentPhraseGlosses: activeGlosses,
        currentComposedPhrase: _phraseWords.isEmpty
            ? _composeGlosses(activeGlosses, cue: _lastClauseCue)
            : _composeActiveClauseText(),
        vocabulary: _vocabulary,
        selfLearningEngine: _selfLearningEngine,
        onLearnedChanged: widget.onPendingChanged,
        onLabelCorrected: (actual) {
          if (!mounted) return;
          setState(() {
            _dismissActiveQuestions();
            _lastRecognizedWord = actual;
            final updated = List<String>.of(activeGlosses)..last = actual;
            _lastClauseGlosses = updated;
            if (_phraseWords.isNotEmpty) {
              _phraseWords.last = actual;
              _syncPhraseController();
            } else {
              _replaceCommittedClause(_composeGlosses(updated, cue: _lastClauseCue));
            }
          });
          final reps = _selfLearningEngine.repetitionCountFor(actual);
          _showLearningFeedback('IA aprendió «$actual» · $reps reps');
        },
        onPhraseLearned: (meaning) {
          if (!mounted) return;
          setState(() {
            if (_phraseWords.isEmpty) {
              _replaceCommittedClause(meaning);
            } else {
              _syncPhraseController();
            }
          });
        },
      ),
    );
    if (!mounted) return;
    setState(() {
      _reviewing = false;
      _dismissSuggestions();
      _rebuildRecognizer();
      if (_phraseWords.isNotEmpty && _latestFrame != null) {
        _recognizer?.markPhrasePending(_latestFrame!.timestampMs);
      }
    });
    _watchTracking();
  }

  void _replaceCommittedClause(String text) {
    final old = _committedPrefixText;
    _committedPrefixText = _joinClauses(_prefixBeforeLastClause, text);
    if (_sessionHistory.isNotEmpty && _sessionHistory.first == old) {
      _sessionHistory[0] = _committedPrefixText;
    }
    final index = _recentTurns.lastIndexWhere((turn) => !turn.fromVoice);
    if (index >= 0) _recentTurns[index] = (fromVoice: false, text: text);
    _syncPhraseController();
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
    final framing = _latestFrame?.evaluateFraming();
    final phraseText = _phraseController.text.trim();
    final hasSuggestions = _suggestions.isNotEmpty && _voiceReplyClip == null;
    final isReplyingInLsc = _voiceReplyClip != null;
    // In live mode, ALWAYS stay in mirror/idle posture (never loop "Hola" when camera has no pose yet!)
    final liveAvatarPose = isReplyingInLsc
        ? null
        : _livePose ?? AvatarPose3D.neutral();

    final String statusLabel;
    final Color statusColor;
    final leftReach = _snapshot?.leftReach ?? 0.0;
    final rightReach = _snapshot?.rightReach ?? 0.0;
    final reach = leftReach.abs() > rightReach.abs() ? leftReach : rightReach;
    if (_isListeningVoice) {
      statusLabel = 'Escuchando voz...';
      statusColor = Colors.redAccent;
    } else if (isReplyingInLsc) {
      statusLabel = 'Respondiendo en señas';
      statusColor = scheme.primary;
    } else if (_errorMsg != null) {
      statusLabel = 'Revisar captura';
      statusColor = Colors.redAccent;
    } else if (!_isModelReady) {
      statusLabel = 'Cargando modelo...';
      statusColor = Colors.amber;
    } else if (_latestFrame == null) {
      statusLabel = 'Iniciando cámara';
      statusColor = Colors.amber;
    } else if (!_latestFrame!.hasAnyHand) {
      statusLabel = 'Buscando manos';
      statusColor = Colors.amber;
    } else if (phase == RecognizerPhase.recognized) {
      statusLabel = 'Entendido';
      statusColor = Colors.greenAccent;
    } else if (reach.abs() >= 0.14) {
      statusLabel = leftReach * rightReach < 0 &&
              leftReach.abs() >= 0.14 && rightReach.abs() >= 0.14
          ? 'Manos en sentidos opuestos'
          : reach < 0 ? 'Hacia la cámara' : 'Se aleja de la cámara';
      statusColor = Colors.cyanAccent;
    } else if (phase == RecognizerPhase.reading) {
      statusLabel = 'Leyendo seña...';
      statusColor = Colors.cyanAccent;
    } else {
      statusLabel = _latestFrame!.hasLeftHand && _latestFrame!.hasRightHand
          ? 'Ambas manos (I · D)'
          : (_latestFrame!.hasLeftHand ? 'Mano izquierda (I)' : 'Mano derecha (D)');
      statusColor = _latestFrame!.hasLeftHand && _latestFrame!.hasRightHand
          ? Colors.tealAccent
          : (_latestFrame!.hasLeftHand
              ? const Color(0xFF00E5FF)
              : const Color(0xFFFF9F1C));
    }

    return SafeArea(
      child: Stack(
        fit: StackFit.expand,
        children: [
          // 1. FULL-BLEED LARGE CAMERA VIEWPORT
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
              padding: const EdgeInsets.all(24),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Icon(Icons.videocam_off_rounded,
                      size: 48, color: scheme.outline),
                  const SizedBox(height: 12),
                  Text(
                    _errorMsg ??
                        'Activa la cámara para traducir tus señas a texto.',
                    textAlign: TextAlign.center,
                    style: Theme.of(context).textTheme.bodyLarge,
                  ),
                  const SizedBox(height: 14),
                  FilledButton.icon(
                    onPressed: widget.onRequestCameraPermission ??
                        _initCameraStandalone,
                    icon: const Icon(Icons.camera_alt_rounded),
                    label: const Text('Activar cámara'),
                  ),
                ],
              ),
            ),

          // Subtle holistic skeleton overlay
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

          // Subtle top & bottom gradient scrims for crisp legibility over video
          Positioned(
            top: 0,
            left: 0,
            right: 0,
            height: 88,
            child: IgnorePointer(
              child: DecoratedBox(
                decoration: BoxDecoration(
                  gradient: LinearGradient(
                    begin: Alignment.topCenter,
                    end: Alignment.bottomCenter,
                    colors: [
                      Colors.black.withValues(alpha: 0.48),
                      Colors.transparent,
                    ],
                  ),
                ),
              ),
            ),
          ),
          Positioned(
            bottom: 0,
            left: 0,
            right: 0,
            height: 190,
            child: IgnorePointer(
              child: DecoratedBox(
                decoration: BoxDecoration(
                  gradient: LinearGradient(
                    begin: Alignment.bottomCenter,
                    end: Alignment.topCenter,
                    colors: [
                      Colors.black.withValues(alpha: 0.68),
                      Colors.transparent,
                    ],
                  ),
                ),
              ),
            ),
          ),

          // 2. MINIMAL FLOATING GLASS TOP BAR (Brand + Live Status + Flip Camera + Menu)
          Positioned(
            top: 10,
            left: 14,
            right: 14,
            child: Row(
              children: [
                Flexible(
                  child: ClipRRect(
                    borderRadius: BorderRadius.circular(24),
                    child: BackdropFilter(
                      filter: ImageFilter.blur(sigmaX: 12, sigmaY: 12),
                      child: Container(
                        padding: const EdgeInsets.symmetric(
                            horizontal: 13, vertical: 8),
                        decoration: BoxDecoration(
                          color: const Color(0xFF0B1120).withValues(alpha: 0.62),
                          borderRadius: BorderRadius.circular(24),
                          border: Border.all(
                            color: Colors.white.withValues(alpha: 0.16),
                          ),
                        ),
                        child: Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Container(
                              width: 8,
                              height: 8,
                              decoration: BoxDecoration(
                                color: statusColor,
                                shape: BoxShape.circle,
                                boxShadow: [
                                  BoxShadow(
                                    color: statusColor.withValues(alpha: 0.7),
                                    blurRadius: 6,
                                  ),
                                ],
                              ),
                            ),
                            const SizedBox(width: 8),
                            const Text(
                              'Signia LSC',
                              style: TextStyle(
                                color: Colors.white,
                                fontSize: 13,
                                fontWeight: FontWeight.w800,
                                letterSpacing: -0.2,
                              ),
                            ),
                            const SizedBox(width: 6),
                            Flexible(
                              child: Text(
                                '· $statusLabel',
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: const TextStyle(
                                  color: Colors.white70,
                                  fontSize: 12,
                                  fontWeight: FontWeight.w600,
                                ),
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),
                  ),
                ),
                const SizedBox(width: 8),
                _GlassCircleButton(
                  icon: Icons.cameraswitch_rounded,
                  tooltip: 'Cambiar cámara',
                  onTap: _switchCamera,
                ),
                const SizedBox(width: 8),
                _GlassCircleButton(
                  icon: Icons.more_vert_rounded,
                  tooltip: 'Más opciones',
                  onTap: _openMoreOptionsSheet,
                ),
              ],
            ),
          ),

          // 3. FLOATING LIVE 3D HUMANOID AVATAR (follows your movements live OR replies in LSC to voice!)
          if (_avatarMode > 0)
            Positioned(
              top: 62,
              right: 12,
              child: AnimatedContainer(
                duration: const Duration(milliseconds: 240),
                curve: Curves.easeOutCubic,
                width: _avatarMode == 2 ? 236 : 138,
                height: _avatarMode == 2 ? 304 : 186,
                decoration: BoxDecoration(
                  borderRadius: BorderRadius.circular(22),
                  boxShadow: [
                    BoxShadow(
                      color: Colors.black.withValues(alpha: 0.34),
                      blurRadius: 16,
                      offset: const Offset(0, 6),
                    ),
                  ],
                ),
                child: Stack(
                  children: [
                    HumanoidAvatar3D(
                      clips: isReplyingInLsc
                          ? [_voiceReplyClip!]
                          : _selfLearningEngine.referenceClipsFor(
                              _lastRecognizedWord.isNotEmpty
                                  ? _lastRecognizedWord
                                  : 'Hola',
                            ),
                      livePose: liveAvatarPose,
                      height: _avatarMode == 2 ? 304 : 186,
                      showControls: false,
                      compact: true,
                    ),
                    // Top-left live pill on avatar
                    Positioned(
                      top: 6,
                      left: 6,
                      child: Container(
                        padding: const EdgeInsets.symmetric(
                            horizontal: 7, vertical: 3),
                        decoration: BoxDecoration(
                          color: (isReplyingInLsc
                                  ? scheme.primary
                                  : Colors.black)
                              .withValues(alpha: 0.65),
                          borderRadius: BorderRadius.circular(12),
                        ),
                        child: Text(
                          isReplyingInLsc ? 'LSC' : 'En vivo',
                          style: const TextStyle(
                            color: Colors.white,
                            fontSize: 10,
                            fontWeight: FontWeight.w700,
                          ),
                        ),
                      ),
                    ),
                    // Top-right expand / collapse button
                    Positioned(
                      top: 4,
                      right: 4,
                      child: InkWell(
                        borderRadius: BorderRadius.circular(14),
                        onTap: () => setState(
                          () => _avatarMode = _avatarMode == 2 ? 1 : 2,
                        ),
                        child: Container(
                          padding: const EdgeInsets.all(4),
                          decoration: BoxDecoration(
                            color: Colors.black.withValues(alpha: 0.45),
                            shape: BoxShape.circle,
                          ),
                          child: Icon(
                            _avatarMode == 2
                                ? Icons.close_fullscreen_rounded
                                : Icons.open_in_full_rounded,
                            size: 14,
                            color: Colors.white,
                          ),
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),

          // Subtle framing advice banner (left side so it never collides with PiP avatar)
          if (framing != null && framing.message != null)
            Positioned(
              top: 62,
              left: 12,
              right: _avatarMode > 0 ? 160 : 12,
              child: Container(
                padding:
                    const EdgeInsets.symmetric(horizontal: 12, vertical: 7),
                decoration: BoxDecoration(
                  color: Colors.black.withValues(alpha: 0.56),
                  borderRadius: BorderRadius.circular(16),
                ),
                child: Text(
                  framing.message!,
                  style: const TextStyle(
                    color: Colors.white,
                    fontSize: 12,
                    fontWeight: FontWeight.w500,
                  ),
                ),
              ),
            ),

          if (_showDiagnostics)
            Positioned(
              top: 112,
              left: 12,
              child: _DiagnosticHud(snapshot: _snapshot),
            ),

          if (_showTtsWarning && framing?.message == null && !_showDiagnostics)
            Positioned(
              top: 62,
              left: 12,
              child: ActionChip(
                avatar: const Icon(Icons.record_voice_over_rounded, size: 15),
                label: const Text('Activar voz es-CO'),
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

          // 4. CLEAN FLOATING BOTTOM DOCK (Caption + 3 primary human buttons)
          Positioned(
            bottom: 12,
            left: 12,
            right: 12,
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                // Subtle learning confirmation toast pill
                if (_learningFeedbackBanner != null && !isReplyingInLsc) ...[
                  Align(
                    alignment: Alignment.centerLeft,
                    child: Container(
                      padding: const EdgeInsets.symmetric(
                          horizontal: 12, vertical: 6),
                      decoration: BoxDecoration(
                        color: const Color(0xFF064E3B).withValues(alpha: 0.88),
                        borderRadius: BorderRadius.circular(18),
                        border: Border.all(
                          color: Colors.tealAccent.withValues(alpha: 0.55),
                        ),
                      ),
                      child: Row(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          const Icon(Icons.psychology_rounded,
                              size: 15, color: Colors.tealAccent),
                          const SizedBox(width: 6),
                          Flexible(
                            child: Text(
                              _learningFeedbackBanner!,
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: const TextStyle(
                                color: Colors.white,
                                fontSize: 12,
                                fontWeight: FontWeight.w700,
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                  const SizedBox(height: 8),
                ],

                // Active-learning confirmation prompt after recognition: "¿Fue «X»? [Sí] [No]"
                if (_interactiveLearningMode &&
                    _confirmQuestionWord != null &&
                    !hasSuggestions &&
                    !isReplyingInLsc) ...[
                  Container(
                    padding: const EdgeInsets.symmetric(
                        horizontal: 12, vertical: 7),
                    decoration: BoxDecoration(
                      color: const Color(0xFF0B1120).withValues(alpha: 0.82),
                      borderRadius: BorderRadius.circular(18),
                      border: Border.all(
                        color: Colors.tealAccent.withValues(alpha: 0.38),
                      ),
                    ),
                    child: Wrap(
                      alignment: WrapAlignment.spaceBetween,
                      crossAxisAlignment: WrapCrossAlignment.center,
                      spacing: 8,
                      runSpacing: 6,
                      children: [
                        Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            const Icon(Icons.psychology_alt_rounded,
                                size: 16, color: Colors.tealAccent),
                            const SizedBox(width: 6),
                            const Text(
                              '¿Es correcto?',
                              style: TextStyle(
                                color: Colors.white,
                                fontSize: 12.5,
                                fontWeight: FontWeight.w700,
                              ),
                            ),
                          ],
                        ),
                        Wrap(
                          spacing: 6,
                          children: [
                            FilledButton.tonalIcon(
                              style: FilledButton.styleFrom(
                                visualDensity: VisualDensity.compact,
                                padding: const EdgeInsets.symmetric(
                                    horizontal: 10, vertical: 4),
                                backgroundColor: const Color(0xFF0F766E),
                                foregroundColor: Colors.white,
                              ),
                              onPressed: _confirmQuestionYes,
                              icon: const Icon(Icons.check_rounded, size: 15),
                              label: const Text('Sí'),
                            ),
                            OutlinedButton.icon(
                              style: OutlinedButton.styleFrom(
                                visualDensity: VisualDensity.compact,
                                padding: const EdgeInsets.symmetric(
                                    horizontal: 10, vertical: 4),
                                foregroundColor: Colors.white,
                                side: BorderSide(
                                  color: Colors.white.withValues(alpha: 0.35),
                                ),
                              ),
                              onPressed: () {
                                setState(_dismissConfirmQuestion);
                                _openAvatarConfirmSheet();
                              },
                              icon: const Icon(Icons.edit_rounded, size: 14),
                              label: const Text('No'),
                            ),
                          ],
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(height: 8),
                ],

                // Active-learning prompt when a clear gesture wasn't recognized
                if (_interactiveLearningMode &&
                    _unrecognizedPromptVisible &&
                    !hasSuggestions &&
                    _confirmQuestionWord == null &&
                    !isReplyingInLsc) ...[
                  Container(
                    padding: const EdgeInsets.symmetric(
                        horizontal: 12, vertical: 7),
                    decoration: BoxDecoration(
                      color: const Color(0xFF0B1120).withValues(alpha: 0.82),
                      borderRadius: BorderRadius.circular(18),
                      border: Border.all(
                        color: Colors.amberAccent.withValues(alpha: 0.45),
                      ),
                    ),
                    child: Wrap(
                      alignment: WrapAlignment.spaceBetween,
                      crossAxisAlignment: WrapCrossAlignment.center,
                      spacing: 8,
                      runSpacing: 6,
                      children: [
                        const Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Icon(Icons.help_outline_rounded,
                                size: 16, color: Colors.amberAccent),
                            SizedBox(width: 6),
                            Text(
                              '¿Qué seña hiciste?',
                              style: TextStyle(
                                color: Colors.white,
                                fontSize: 12.5,
                                fontWeight: FontWeight.w700,
                              ),
                            ),
                          ],
                        ),
                        Wrap(
                          spacing: 6,
                          children: [
                            FilledButton.tonalIcon(
                              style: FilledButton.styleFrom(
                                visualDensity: VisualDensity.compact,
                                padding: const EdgeInsets.symmetric(
                                    horizontal: 10, vertical: 4),
                                backgroundColor: const Color(0xFFB45309),
                                foregroundColor: Colors.white,
                              ),
                              onPressed: () => _openTeachUnknownSheet(
                                clip: _unrecognizedClip,
                                rawFrames: _unrecognizedRawFrames,
                                embedding: _unrecognizedEmbedding,
                              ),
                              icon: const Icon(Icons.school_rounded, size: 15),
                              label: const Text('Enseñar'),
                            ),
                            IconButton(
                              visualDensity: VisualDensity.compact,
                              padding: EdgeInsets.zero,
                              constraints: const BoxConstraints(
                                  minWidth: 28, minHeight: 28),
                              icon: const Icon(Icons.close_rounded,
                                  size: 16, color: Colors.white70),
                              onPressed: () =>
                                  setState(_dismissUnrecognizedPrompt),
                            ),
                          ],
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(height: 8),
                ],

                // Quick "¿Quisiste decir...?" chips that learn immediately on tap
                if (hasSuggestions) ...[
                  Wrap(
                    spacing: 8,
                    runSpacing: 6,
                    crossAxisAlignment: WrapCrossAlignment.center,
                    children: [
                      for (final sug in _suggestions)
                        ActionChip(
                          backgroundColor: Colors.black.withValues(alpha: 0.72),
                          side: BorderSide(
                              color: Colors.white.withValues(alpha: 0.2)),
                          labelStyle: const TextStyle(
                              color: Colors.white,
                              fontWeight: FontWeight.w600),
                          avatar: const Icon(Icons.auto_awesome_rounded,
                              size: 14, color: Colors.tealAccent),
                          label: Text('¿${sug.label}?'),
                          onPressed: () => _acceptSuggestionAndLearn(sug),
                        ),
                      if (_interactiveLearningMode)
                        ActionChip(
                          backgroundColor: Colors.black.withValues(alpha: 0.65),
                          side: BorderSide(
                              color: Colors.amberAccent.withValues(alpha: 0.35)),
                          labelStyle: const TextStyle(
                              color: Colors.amberAccent,
                              fontWeight: FontWeight.w600),
                          avatar: const Icon(Icons.edit_rounded,
                              size: 14, color: Colors.amberAccent),
                          label: const Text('Otra…'),
                          onPressed: () => _openTeachUnknownSheet(
                            clip: _recognizer?.lastCapturedClip,
                            rawFrames: _recognizer?.lastCapturedRawFrames,
                            embedding: _recognizer?.lastCapturedEmbedding,
                          ),
                        ),
                    ],
                  ),
                  const SizedBox(height: 8),
                ],

                // Subtle 2-turn floating conversation bubbles (Señas <-> Voz) right over camera
                if (_recentTurns.any((turn) => turn.fromVoice)) ...[
                  Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      for (final turn in _recentTurns)
                        Align(
                          alignment: turn.fromVoice
                              ? Alignment.centerRight
                              : Alignment.centerLeft,
                          child: Padding(
                            padding: const EdgeInsets.only(bottom: 6),
                            child: InkWell(
                              borderRadius: BorderRadius.circular(16),
                              onTap: () {
                                if (turn.fromVoice) {
                                  _playVoiceReplyInLsc(turn.text);
                                } else {
                                  _ttsService.speak(turn.text,
                                      flush: true, ignoreMute: true);
                                }
                              },
                              child: Container(
                                constraints:
                                    const BoxConstraints(maxWidth: 250),
                                padding: const EdgeInsets.symmetric(
                                    horizontal: 12, vertical: 7),
                                decoration: BoxDecoration(
                                  color: (turn.fromVoice
                                          ? const Color(0xFF0C4A6E)
                                          : const Color(0xFF0F2928))
                                      .withValues(alpha: 0.78),
                                  borderRadius: BorderRadius.circular(16),
                                  border: Border.all(
                                    color: (turn.fromVoice
                                            ? const Color(0xFF38BDF8)
                                            : const Color(0xFF14B8A6))
                                        .withValues(alpha: 0.45),
                                  ),
                                ),
                                child: Row(
                                  mainAxisSize: MainAxisSize.min,
                                  children: [
                                    Icon(
                                      turn.fromVoice
                                          ? Icons.mic_rounded
                                          : Icons.sign_language_rounded,
                                      size: 13,
                                      color: turn.fromVoice
                                          ? const Color(0xFF7DD3FC)
                                          : const Color(0xFF5EEAD4),
                                    ),
                                    const SizedBox(width: 6),
                                    Flexible(
                                      child: Text(
                                        turn.text,
                                        maxLines: 1,
                                        overflow: TextOverflow.ellipsis,
                                        style: const TextStyle(
                                          color: Colors.white,
                                          fontSize: 12.5,
                                          fontWeight: FontWeight.w600,
                                        ),
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                            ),
                          ),
                        ),
                    ],
                  ),
                ],

                // Always-visible frosted glass live translation card (so you ALWAYS see
                // what signs you are saying, live reading state, or voice reply!)
                ClipRRect(
                  borderRadius: BorderRadius.circular(22),
                  child: BackdropFilter(
                    filter: ImageFilter.blur(sigmaX: 14, sigmaY: 14),
                    child: Container(
                      padding: const EdgeInsets.fromLTRB(16, 11, 8, 11),
                      decoration: BoxDecoration(
                        color: const Color(0xFF0B1120).withValues(alpha: 0.72),
                        borderRadius: BorderRadius.circular(22),
                        border: Border.all(
                          color: (phraseText.isNotEmpty || _voiceReplyText.isNotEmpty)
                              ? scheme.primary.withValues(alpha: 0.55)
                              : Colors.white.withValues(alpha: 0.14),
                        ),
                      ),
                      child: Column(
                        mainAxisSize: MainAxisSize.min,
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          Row(
                            children: [
                              Container(
                                width: 3.5,
                                height: 28,
                                margin: const EdgeInsets.only(right: 12),
                                decoration: BoxDecoration(
                                  color: _voiceReplyText.isNotEmpty
                                      ? Colors.tealAccent
                                      : (phraseText.isNotEmpty
                                          ? scheme.primary
                                          : Colors.white24),
                                  borderRadius: BorderRadius.circular(4),
                                ),
                              ),
                              Expanded(
                                child: Column(
                                  crossAxisAlignment: CrossAxisAlignment.start,
                                  mainAxisSize: MainAxisSize.min,
                                  children: [
                                    Text(
                                      _errorMsg ?? (_voiceReplyText.isNotEmpty
                                          ? 'Respuesta en señas'
                                          : phraseText.isNotEmpty
                                              ? 'Traducción'
                                              : 'Señas a texto'),
                                      maxLines: 1,
                                      overflow: TextOverflow.ellipsis,
                                      style: TextStyle(
                                        color: _errorMsg != null
                                            ? Colors.redAccent
                                            : Colors.tealAccent.shade200,
                                        fontSize: 11,
                                        fontWeight: FontWeight.w700,
                                      ),
                                    ),
                                    const SizedBox(height: 2),
                                    if (phraseText.isEmpty || isReplyingInLsc)
                                      Text(
                                        isReplyingInLsc ? _voiceReplyText : _trackingHint(),
                                        maxLines: 3,
                                        overflow: TextOverflow.ellipsis,
                                        style: TextStyle(
                                          color: isReplyingInLsc ? Colors.white : Colors.white70,
                                          fontSize: isReplyingInLsc ? 17 : 14,
                                          fontWeight: FontWeight.w600,
                                        ),
                                      ),
                                  ],
                                ),
                              ),
                              if (_errorMsg != null && _isModelReady && _cameraGranted)
                                IconButton(
                                  tooltip: 'Reiniciar cámara',
                                  icon: const Icon(Icons.refresh, color: Colors.white),
                                  onPressed: () async {
                                    _resetTransientBuffersOnResume();
                                    _watchTracking();
                                    await (widget.onRequestCameraPermission ??
                                        _initCameraStandalone)();
                                  },
                                ),
                              if (phraseText.isNotEmpty && !isReplyingInLsc) ...[
                                if (_lastRecognizedWord.isNotEmpty)
                                  TextButton(
                                    style: TextButton.styleFrom(
                                      foregroundColor: Colors.tealAccent,
                                      padding: const EdgeInsets.symmetric(horizontal: 6),
                                    ),
                                    onPressed: _openAvatarConfirmSheet,
                                    child: const Text('Corregir'),
                                  ),
                                IconButton(
                                  visualDensity: VisualDensity.compact,
                                  tooltip: 'Leer en voz alta',
                                  icon: const Icon(Icons.volume_up_rounded,
                                      color: Colors.white, size: 20),
                                  onPressed: _speakFullPhrase,
                                ),
                                IconButton(
                                  visualDensity: VisualDensity.compact,
                                  tooltip: 'Limpiar',
                                  icon: const Icon(Icons.close_rounded,
                                      color: Colors.white70, size: 20),
                                  onPressed: _clearPhrase,
                                ),
                              ],
                            ],
                          ),
                          if (phraseText.isNotEmpty && !isReplyingInLsc)
                            ConstrainedBox(
                              constraints: const BoxConstraints(maxHeight: 76),
                              child: SingleChildScrollView(
                                reverse: true,
                                child: Text(
                                  phraseText,
                                  style: const TextStyle(
                                    color: Colors.white,
                                    fontSize: 17,
                                    fontWeight: FontWeight.w800,
                                  ),
                                ),
                              ),
                            ),
                        ],
                      ),
                    ),
                  ),
                ),
                const SizedBox(height: 10),

                // Clean 3-button frosted glass floating dock: Hablar (Voice->LSC), Muñeca, Voz
                Row(
                  children: [
                    Expanded(
                      flex: 2,
                      child: DecoratedBox(
                        decoration: BoxDecoration(
                          gradient: LinearGradient(
                            colors: _isListeningVoice
                                ? const [Color(0xFFEF4444), Color(0xFFF97316)]
                                : const [Color(0xFF0D9488), Color(0xFF14B8A6)],
                          ),
                          borderRadius: BorderRadius.circular(28),
                          boxShadow: [
                            BoxShadow(
                              color: (_isListeningVoice
                                      ? const Color(0xFFEF4444)
                                      : const Color(0xFF14B8A6))
                                  .withValues(alpha: 0.42),
                              blurRadius: 14,
                              offset: const Offset(0, 4),
                            ),
                          ],
                        ),
                        child: FilledButton.icon(
                          style: FilledButton.styleFrom(
                            backgroundColor: Colors.transparent,
                            shadowColor: Colors.transparent,
                            foregroundColor: Colors.white,
                            padding: const EdgeInsets.symmetric(vertical: 14),
                            shape: RoundedRectangleBorder(
                              borderRadius: BorderRadius.circular(28),
                            ),
                          ),
                          onPressed: _handleVoiceListen,
                          icon: Icon(
                            _isListeningVoice
                                ? Icons.stop_rounded
                                : Icons.mic_rounded,
                            size: 20,
                          ),
                          label: Text(
                            _isListeningVoice ? 'Escuchando...' : 'Hablar',
                            style: const TextStyle(
                              fontWeight: FontWeight.w800,
                              fontSize: 14.5,
                              letterSpacing: 0.1,
                            ),
                          ),
                        ),
                      ),
                    ),
                    const SizedBox(width: 10),
                    _DockPillButton(
                      icon: Icons.accessibility_new_rounded,
                      label: 'Muñeca',
                      active: _avatarMode > 0,
                      onTap: () =>
                          setState(() => _avatarMode = _avatarMode == 0 ? 1 : 0),
                    ),
                    const SizedBox(width: 8),
                    _DockPillButton(
                      icon: _isMuted
                          ? Icons.volume_off_rounded
                          : Icons.volume_up_rounded,
                      label: _isMuted ? 'Mudo' : 'Voz',
                      active: !_isMuted,
                      onTap: () {
                        setState(() {
                          _isMuted = !_isMuted;
                          _ttsService.setMuted(_isMuted);
                        });
                      },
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

class _GlassCircleButton extends StatelessWidget {
  final IconData icon;
  final String tooltip;
  final VoidCallback onTap;

  const _GlassCircleButton({
    required this.icon,
    required this.tooltip,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return Tooltip(
      message: tooltip,
      child: InkWell(
        borderRadius: BorderRadius.circular(24),
        onTap: onTap,
        child: Container(
          width: 40,
          height: 40,
          decoration: BoxDecoration(
            color: Colors.black.withValues(alpha: 0.50),
            shape: BoxShape.circle,
            border: Border.all(color: Colors.white.withValues(alpha: 0.16)),
          ),
          child: Icon(icon, color: Colors.white, size: 20),
        ),
      ),
    );
  }
}

class _DockPillButton extends StatelessWidget {
  final IconData icon;
  final String label;
  final bool active;
  final VoidCallback onTap;

  const _DockPillButton({
    required this.icon,
    required this.label,
    required this.active,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return InkWell(
      borderRadius: BorderRadius.circular(28),
      onTap: onTap,
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 12),
        decoration: BoxDecoration(
          color: active
              ? Colors.white.withValues(alpha: 0.92)
              : Colors.black.withValues(alpha: 0.56),
          borderRadius: BorderRadius.circular(28),
          border: Border.all(
            color: Colors.white.withValues(alpha: active ? 0.9 : 0.2),
          ),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(
              icon,
              size: 19,
              color: active ? Colors.black87 : Colors.white,
            ),
            const SizedBox(width: 6),
            Text(
              label,
              style: TextStyle(
                color: active ? Colors.black87 : Colors.white,
                fontSize: 13,
                fontWeight: FontWeight.w700,
              ),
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
