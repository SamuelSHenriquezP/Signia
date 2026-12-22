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
    if (mounted) setState(() {});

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
      if (mounted && _modelReady && _statusError != null) {
        setState(() => _statusError = null);
      }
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

    final isDark = Theme.of(context).brightness == Brightness.dark;
    final scheme = Theme.of(context).colorScheme;
    final badgeCount = _selfLearningEngine.pendingCount > 0
        ? '+${_selfLearningEngine.pendingCount}'
        : (!_prototypeStore.isEmpty ? '${_prototypeStore.all.length}' : null);

    return Scaffold(
      body: body,
      bottomNavigationBar: SafeArea(
        top: false,
        child: Container(
          margin: const EdgeInsets.fromLTRB(16, 4, 16, 10),
          padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 6),
          decoration: BoxDecoration(
            color: isDark
                ? const Color(0xFF0F172A).withValues(alpha: 0.96)
                : Colors.white.withValues(alpha: 0.96),
            borderRadius: BorderRadius.circular(28),
            border: Border.all(
              color: isDark
                  ? Colors.white.withValues(alpha: 0.10)
                  : Colors.black.withValues(alpha: 0.08),
            ),
            boxShadow: [
              BoxShadow(
                color: Colors.black.withValues(alpha: isDark ? 0.42 : 0.10),
                blurRadius: 18,
                offset: const Offset(0, 6),
              ),
            ],
          ),
          child: Row(
            children: [
              _PillNavItem(
                icon: Icons.sign_language_outlined,
                selectedIcon: Icons.sign_language_rounded,
                label: 'Traducir',
                selected: _tabIndex == 0,
                primary: scheme.primary,
                onTap: () {
                  _ttsService.stop();
                  setState(() => _tabIndex = 0);
                },
              ),
              _PillNavItem(
                icon: Icons.school_outlined,
                selectedIcon: Icons.school_rounded,
                label: 'Aprender',
                selected: _tabIndex == 1,
                primary: scheme.primary,
                onTap: () {
                  _ttsService.stop();
                  setState(() => _tabIndex = 1);
                },
              ),
              _PillNavItem(
                icon: Icons.auto_fix_high_outlined,
                selectedIcon: Icons.auto_fix_high_rounded,
                label: 'Calibrar',
                badge: badgeCount,
                selected: _tabIndex == 2,
                primary: scheme.primary,
                onTap: () {
                  _ttsService.stop();
                  setState(() => _tabIndex = 2);
                },
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _PillNavItem extends StatelessWidget {
  final IconData icon;
  final IconData selectedIcon;
  final String label;
  final String? badge;
  final bool selected;
  final Color primary;
  final VoidCallback onTap;

  const _PillNavItem({
    required this.icon,
    required this.selectedIcon,
    required this.label,
    this.badge,
    required this.selected,
    required this.primary,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final isDark = Theme.of(context).brightness == Brightness.dark;
    final fg = selected
        ? primary
        : (isDark ? Colors.white60 : Colors.black54);
    return Expanded(
      child: InkWell(
        borderRadius: BorderRadius.circular(22),
        onTap: onTap,
        child: AnimatedContainer(
          duration: const Duration(milliseconds: 200),
          curve: Curves.easeOutCubic,
          padding: const EdgeInsets.symmetric(vertical: 9),
          decoration: BoxDecoration(
            color: selected ? primary.withValues(alpha: 0.16) : Colors.transparent,
            borderRadius: BorderRadius.circular(22),
          ),
          child: Row(
            mainAxisAlignment: MainAxisAlignment.center,
            mainAxisSize: MainAxisSize.min,
            children: [
              Badge(
                isLabelVisible: badge != null,
                label: Text(badge ?? ''),
                child: Icon(selected ? selectedIcon : icon, size: 20, color: fg),
              ),
              const SizedBox(width: 6),
              Flexible(
                child: Text(
                  label,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    color: fg,
                    fontSize: 12.5,
                    fontWeight: selected ? FontWeight.w800 : FontWeight.w600,
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
