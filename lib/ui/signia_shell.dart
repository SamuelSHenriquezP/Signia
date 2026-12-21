import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';

import '../camera/camera_service.dart';
import '../learning/learning_progress_store.dart';
import '../ml/lsc_reference_clips_store.dart';
import '../ml/prototype_store.dart';
import '../ml/self_learning_engine.dart';
import '../ml/sign_vocabulary.dart';
import '../ml/tflite_backend.dart';
import '../speech/offline_tts_service.dart';
import 'learn_screen.dart';
import 'personal_calibration_screen.dart';
import 'translator_screen.dart';

/// Top-level 3-tab application shell coordinating shared offline services:
/// 0: Traducir (continuous multi-sign LSC -> natural Spanish & 3D confirmation)
/// 1: Aprender (structured lessons, 53 guides, 3D humanoid reference & live practice)
/// 2: Calibrar (on-device Few-Shot multi-variant teaching & 3D inspection)
class SigniaShell extends StatefulWidget {
  final ThemeMode themeMode;
  final VoidCallback onToggleTheme;

  const SigniaShell({
    super.key,
    required this.themeMode,
    required this.onToggleTheme,
  });

  @override
  State<SigniaShell> createState() => _SigniaShellState();
}

class _SigniaShellState extends State<SigniaShell> with WidgetsBindingObserver {
  final CameraService _cameraService = CameraService();
  final OfflineTtsService _ttsService = OfflineTtsService();
  final AndroidTfliteBackend _tfliteBackend = AndroidTfliteBackend();
  final PrototypeStore _prototypeStore = PrototypeStore();
  late final SelfLearningEngine _selfLearningEngine;
  final LearningProgressStore _progressStore = LearningProgressStore();

  SignVocabulary _vocabulary = SignVocabulary.fallbackDefault;
  bool _cameraPermissionGranted = false;
  bool _isFrontCamera = true;
  bool _modelReady = false;
  bool _ttsWarningVisible = false;
  bool _practiceModalOpen = false;
  String? _statusError;

  int _tabIndex = 0;
  int _resumeEpoch = 0;
  String? _calibrationInitialSign;

  @override
  void initState() {
    super.initState();
    _selfLearningEngine = SelfLearningEngine(prototypeStore: _prototypeStore);
    WidgetsBinding.instance.addObserver(this);
    _bootstrap();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.paused ||
        state == AppLifecycleState.inactive) {
      _ttsService.stop();
    } else if (state == AppLifecycleState.resumed && mounted) {
      setState(() => _resumeEpoch++);
    }
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _cameraService.stopCamera();
    _tfliteBackend.close();
    _ttsService.stop();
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

    await LscReferenceClipsStore.loadFromAssets();
    await _prototypeStore.loadFromDisk();
    await _selfLearningEngine.loadFromDisk();
    await _progressStore.loadFromDisk();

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
    } catch (e) {
      if (mounted) {
        setState(() => _statusError = 'Error al iniciar cámara: $e');
      }
    }
  }

  Future<void> _switchCamera() async {
    try {
      await _cameraService.switchCamera();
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

  void _jumpToCalibration([String? sign]) {
    setState(() {
      _calibrationInitialSign = sign;
      _tabIndex = 2;
    });
  }

  @override
  Widget build(BuildContext context) {
    final Widget body = switch (_tabIndex) {
      0 => TranslatorScreen(
          themeMode: widget.themeMode,
          onToggleTheme: widget.onToggleTheme,
          cameraService: _cameraService,
          ttsService: _ttsService,
          tfliteBackend: _tfliteBackend,
          prototypeStore: _prototypeStore,
          selfLearningEngine: _selfLearningEngine,
          vocabulary: _vocabulary,
          cameraPermissionGranted: _cameraPermissionGranted,
          modelReady: _modelReady,
          ttsWarningVisible: _ttsWarningVisible,
          statusError: _statusError,
          isActive: _tabIndex == 0 && !_practiceModalOpen,
          resumeEpoch: _resumeEpoch,
          onRequestCameraPermission: _initCameraWithPermission,
          onSwitchCamera: _switchCamera,
          onDismissTtsWarning: () => setState(() => _ttsWarningVisible = false),
          onOpenCalibrationTab: _jumpToCalibration,
          onPendingChanged: () {
            if (mounted) setState(() {});
          },
        ),
      1 => LearnScreen(
          cameraService: _cameraService,
          backend: _tfliteBackend,
          vocabulary: _vocabulary,
          prototypeStore: _prototypeStore,
          selfLearningEngine: _selfLearningEngine,
          progressStore: _progressStore,
          ttsService: _ttsService,
          cameraPermissionGranted: _cameraPermissionGranted,
          onStartPractice: () => setState(() => _practiceModalOpen = true),
          onEndPractice: () => setState(() => _practiceModalOpen = false),
          onPendingChanged: () {
            if (mounted) setState(() {});
          },
        ),
      _ => PersonalCalibrationScreen(
          cameraService: _cameraService,
          vocabulary: _vocabulary,
          prototypeStore: _prototypeStore,
          selfLearningEngine: _selfLearningEngine,
          isActive: _tabIndex == 2 && !_practiceModalOpen,
          cameraPermissionGranted: _cameraPermissionGranted,
          initialSign: _calibrationInitialSign,
          showAppBar: false,
          onPrototypesChanged: () => setState(() {}),
        ),
    };

    return Scaffold(
      body: body,
      bottomNavigationBar: NavigationBar(
        selectedIndex: _tabIndex,
        onDestinationSelected: (idx) {
          _ttsService.stop();
          setState(() => _tabIndex = idx);
        },
        destinations: [
          const NavigationDestination(
            icon: Icon(Icons.sign_language_outlined),
            selectedIcon: Icon(Icons.sign_language_rounded),
            label: 'Traducir',
          ),
          const NavigationDestination(
            icon: Icon(Icons.school_outlined),
            selectedIcon: Icon(Icons.school_rounded),
            label: 'Aprender',
          ),
          NavigationDestination(
            icon: Badge(
              isLabelVisible: !_prototypeStore.isEmpty ||
                  _selfLearningEngine.pendingCount > 0,
              label: Text(
                _selfLearningEngine.pendingCount > 0
                    ? '+${_selfLearningEngine.pendingCount}'
                    : '${_prototypeStore.all.length}',
              ),
              child: const Icon(Icons.auto_fix_high_outlined),
            ),
            selectedIcon: Badge(
              isLabelVisible: !_prototypeStore.isEmpty ||
                  _selfLearningEngine.pendingCount > 0,
              label: Text(
                _selfLearningEngine.pendingCount > 0
                    ? '+${_selfLearningEngine.pendingCount}'
                    : '${_prototypeStore.all.length}',
              ),
              child: const Icon(Icons.auto_fix_high_rounded),
            ),
            label: 'Calibrar',
          ),
        ],
      ),
    );
  }
}
