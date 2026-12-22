import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../camera/camera_service.dart';
import '../camera/holistic_frame.dart';
import '../learning/learning_progress_store.dart';
import '../ml/avatar_pose_3d.dart';
import '../ml/prototype_store.dart';
import '../ml/realtime_sign_recognizer.dart';
import '../ml/self_learning_engine.dart';
import '../ml/sign_vocabulary.dart';
import '../ml/tflite_backend.dart';
import '../speech/offline_tts_service.dart';
import 'holistic_overlay_painter.dart';
import 'humanoid_avatar_3d.dart';
import 'personal_calibration_screen.dart';

/// Live interactive camera practice session for learning LSC signs.
///
/// Focuses the recognition context on the lesson signs, displays step-by-step
/// execution + RNM cues, tracks real-time alignment toward the target sign,
/// and persists mastery in [LearningProgressStore].
class PracticeSessionScreen extends StatefulWidget {
  final String title;
  final List<String> signs;
  final CameraService cameraService;
  final SignInferenceBackend backend;
  final SignVocabulary vocabulary;
  final PrototypeStore prototypeStore;
  final SelfLearningEngine? selfLearningEngine;
  final LearningProgressStore progressStore;
  final OfflineTtsService ttsService;
  final bool cameraPermissionGranted;
  final VoidCallback? onPendingChanged;

  const PracticeSessionScreen({
    super.key,
    required this.title,
    required this.signs,
    required this.cameraService,
    required this.backend,
    required this.vocabulary,
    required this.prototypeStore,
    this.selfLearningEngine,
    required this.progressStore,
    required this.ttsService,
    this.cameraPermissionGranted = true,
    this.onPendingChanged,
  });

  @override
  State<PracticeSessionScreen> createState() => _PracticeSessionScreenState();
}

class _PracticeSessionScreenState extends State<PracticeSessionScreen> {
  late final RealtimeSignRecognizer _recognizer;
  StreamSubscription<HolisticFrame>? _sub;

  int _currentIndex = 0;
  bool _completedLesson = false;
  bool _signSucceeded = false;
  bool _showGuideExpanded = true;
  bool _showAvatar3D = false;
  bool _frameInFlight = false;
  bool _isPausedForCalibration = false;

  int _consecutiveHighHits = 0;
  double _liveProgress = 0.0;
  double _peakConfidence = 0.0;
  int _sessionSucceededCount = 0;
  final List<double> _sessionConfidences = [];

  HolisticFrame? _latestFrame;
  final List<Landmark3D> _leftWristTrail = [];
  final List<Landmark3D> _rightWristTrail = [];

  String get _currentSign =>
      widget.signs.isNotEmpty ? widget.signs[_currentIndex] : 'Hola';

  @override
  void initState() {
    super.initState();
    _recognizer = RealtimeSignRecognizer(
      backend: widget.backend,
      vocabulary: widget.vocabulary,
      prototypeStore: widget.prototypeStore,
      selfLearningEngine: widget.selfLearningEngine,
      minFramesToInfer: 6,
      inferStride: 2,
    );
    _configureForCurrentSign();
    _attachStream();
  }

  void _configureForCurrentSign() {
    // Evaluate against the full calibrated 54-class distribution so single-sign
    // practice never artificially inflates softmax probabilities via 6-class masking.
    _recognizer.reset();
    _recognizer.setActiveLabels(null);
    _recognizer.setPracticeTarget(_currentSign);
    _signSucceeded = false;
    _consecutiveHighHits = 0;
    _liveProgress = 0.0;
    _peakConfidence = 0.0;
  }

  void _attachStream() {
    _sub?.cancel();
    if (defaultTargetPlatform != TargetPlatform.android) return;
    _sub = widget.cameraService.holisticFrames.listen(_onFrame,
        onError: (Object error) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(content: Text('Se interrumpió el seguimiento de manos')),
        );
      }
    });
  }

  Future<void> _onFrame(HolisticFrame frame) async {
    if (!mounted ||
        _completedLesson ||
        _isPausedForCalibration ||
        _frameInFlight) {
      return;
    }
    _frameInFlight = true;
    try {
      final snap = await _recognizer.processFrame(frame);
      if (!mounted) return;

      double progress = snap.targetConfidence;
      bool achieved = false;

      if (!_signSucceeded) {
        if (snap.newlyRecognizedSign != null &&
            snap.newlyRecognizedSign!.toLowerCase() ==
                _currentSign.toLowerCase()) {
          achieved = true;
          progress = math.max(progress, snap.confidence);
        } else if (snap.targetConfidence >= 0.52) {
          _consecutiveHighHits++;
          if (_consecutiveHighHits >= 2) {
            achieved = true;
          }
        } else {
          _consecutiveHighHits = 0;
        }
      }

      _peakConfidence = math.max(_peakConfidence, progress);

      if (achieved && !_signSucceeded) {
        await _onTargetAchieved(progress);
      }

      setState(() {
        _latestFrame = frame;
        _liveProgress = _signSucceeded ? 1.0 : progress;
        if (frame.hasLeftHand) {
          _leftWristTrail.add(frame.leftHand[0]);
          if (_leftWristTrail.length > 14) _leftWristTrail.removeAt(0);
        } else {
          _leftWristTrail.clear();
        }
        if (frame.hasRightHand) {
          _rightWristTrail.add(frame.rightHand[0]);
          if (_rightWristTrail.length > 14) _rightWristTrail.removeAt(0);
        } else {
          _rightWristTrail.clear();
        }
      });
    } catch (_) {
      // Keep practice loop resilient.
    } finally {
      _frameInFlight = false;
    }
  }

  Future<void> _onTargetAchieved(double confidence) async {
    _signSucceeded = true;
    _sessionSucceededCount++;
    _sessionConfidences.add(confidence);

    widget.progressStore.recordAttempt(
      _currentSign,
      succeeded: true,
      confidence: confidence,
    );
    await widget.progressStore.saveToDisk();

    HapticFeedback.heavyImpact();
    widget.ttsService.speak('Muy bien. $_currentSign', flush: true);
  }

  void _nextSign({bool skipped = false}) {
    if (skipped && !_signSucceeded) {
      widget.progressStore.recordAttempt(
        _currentSign,
        succeeded: false,
        confidence: _peakConfidence,
      );
      widget.progressStore.saveToDisk();
    }

    if (_currentIndex + 1 >= widget.signs.length) {
      setState(() => _completedLesson = true);
      return;
    }

    setState(() {
      _currentIndex++;
      _configureForCurrentSign();
    });
  }

  void _repeatCurrentSign() {
    setState(() {
      _configureForCurrentSign();
    });
  }

  Future<void> _openCalibrateForCurrentSign() async {
    _isPausedForCalibration = true;
    _sub?.cancel();
    _sub = null;
    await Navigator.of(context).push(
      MaterialPageRoute<void>(
        builder: (_) => PersonalCalibrationScreen(
          cameraService: widget.cameraService,
          vocabulary: widget.vocabulary,
          prototypeStore: widget.prototypeStore,
          selfLearningEngine: widget.selfLearningEngine,
          cameraPermissionGranted: widget.cameraPermissionGranted,
          initialSign: _currentSign,
        ),
      ),
    );
    if (!mounted) return;
    _isPausedForCalibration = false;
    _configureForCurrentSign();
    _attachStream();
    setState(() {});
  }

  @override
  void dispose() {
    _sub?.cancel();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;

    if (_completedLesson) {
      return _buildSummaryScaffold(context, scheme);
    }

    final guide = SignVocabulary.guideFor(_currentSign);
    final framing = _latestFrame?.evaluateFraming();
    final stepFraction = (_currentIndex + (_signSucceeded ? 1 : 0)) /
        math.max(1, widget.signs.length);

    return Scaffold(
      appBar: AppBar(
        title: Text(widget.title),
        actions: [
          Center(
            child: Padding(
              padding: const EdgeInsets.only(right: 16),
              child: Text(
                '${_currentIndex + 1}/${widget.signs.length}',
                style: Theme.of(context)
                    .textTheme
                    .labelLarge
                    ?.copyWith(fontWeight: FontWeight.bold),
              ),
            ),
          ),
        ],
        bottom: PreferredSize(
          preferredSize: const Size.fromHeight(4),
          child: LinearProgressIndicator(value: stepFraction.clamp(0.0, 1.0)),
        ),
      ),
      body: SafeArea(
        child: Column(
          children: [
            // Live camera viewport
            Expanded(
              flex: 5,
              child: Padding(
                padding: const EdgeInsets.fromLTRB(12, 8, 12, 6),
                child: ClipRRect(
                  borderRadius: BorderRadius.circular(22),
                  child: Stack(
                    fit: StackFit.expand,
                    children: [
                      if (widget.cameraPermissionGranted &&
                          !_isPausedForCalibration &&
                          defaultTargetPlatform == TargetPlatform.android)
                        const AndroidView(
                          viewType: 'com.signia/camera_preview',
                          creationParamsCodec: StandardMessageCodec(),
                        )
                      else
                        Container(
                          color: scheme.surfaceContainerHighest,
                          alignment: Alignment.center,
                          child: Column(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              Icon(Icons.sign_language_rounded,
                                  size: 46, color: scheme.primary),
                              const SizedBox(height: 8),
                              const Text(
                                'Practica frente a la cámara en tu dispositivo Android',
                                textAlign: TextAlign.center,
                              ),
                            ],
                          ),
                        ),
                      IgnorePointer(
                        child: CustomPaint(
                          painter: HolisticOverlayPainter(
                            frame: _latestFrame,
                            layers: const OverlayLayerConfig(
                              showHands: true,
                              showBody: true,
                              showFace: false,
                              showMotionTrail: true,
                            ),
                            leftWristTrail: _leftWristTrail,
                            rightWristTrail: _rightWristTrail,
                          ),
                        ),
                      ),
                      if (framing != null &&
                          framing.message != null &&
                          !_signSucceeded)
                        Positioned(
                          top: 10,
                          left: 14,
                          right: 14,
                          child: Center(
                            child: Container(
                              padding: const EdgeInsets.symmetric(
                                horizontal: 12,
                                vertical: 6,
                              ),
                              decoration: BoxDecoration(
                                color: Colors.black.withValues(alpha: 0.65),
                                borderRadius: BorderRadius.circular(18),
                              ),
                              child: Text(
                                framing.message!,
                                textAlign: TextAlign.center,
                                style: const TextStyle(
                                  color: Colors.white,
                                  fontSize: 12,
                                  fontWeight: FontWeight.w500,
                                ),
                              ),
                            ),
                          ),
                        ),
                      if (_signSucceeded)
                        Positioned.fill(
                          child: Container(
                            color: Colors.green.shade700.withValues(alpha: 0.30),
                            alignment: Alignment.center,
                            child: Container(
                              padding: const EdgeInsets.symmetric(
                                horizontal: 20,
                                vertical: 14,
                              ),
                              decoration: BoxDecoration(
                                color: Colors.green.shade700,
                                borderRadius: BorderRadius.circular(20),
                              ),
                              child: Row(
                                mainAxisSize: MainAxisSize.min,
                                children: [
                                  const Icon(Icons.check_circle_rounded,
                                      color: Colors.white, size: 28),
                                  const SizedBox(width: 10),
                                  Text(
                                    '¡Excelente! «$_currentSign»',
                                    style: const TextStyle(
                                      color: Colors.white,
                                      fontSize: 18,
                                      fontWeight: FontWeight.w800,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                          ),
                        ),
                    ],
                  ),
                ),
              ),
            ),

            // Bottom interactive instruction & feedback card
            Expanded(
              flex: 5,
              child: Container(
                margin: const EdgeInsets.fromLTRB(12, 4, 12, 10),
                padding: const EdgeInsets.fromLTRB(16, 12, 16, 12),
                decoration: BoxDecoration(
                  color: scheme.surfaceContainerLow,
                  borderRadius: BorderRadius.circular(22),
                  border: Border.all(
                    color: _signSucceeded
                        ? Colors.green.shade600
                        : scheme.outlineVariant.withValues(alpha: 0.6),
                    width: _signSucceeded ? 2 : 1,
                  ),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    // Target sign header
                    Row(
                      children: [
                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text(
                                'Haz la seña:',
                                style: Theme.of(context)
                                    .textTheme
                                    .labelMedium
                                    ?.copyWith(color: scheme.onSurfaceVariant),
                              ),
                              Text(
                                _currentSign,
                                style: Theme.of(context)
                                    .textTheme
                                    .headlineSmall
                                    ?.copyWith(
                                      fontWeight: FontWeight.w800,
                                      color: scheme.primary,
                                    ),
                              ),
                            ],
                          ),
                        ),
                        IconButton.filledTonal(
                          tooltip: 'Escuchar palabra',
                          onPressed: () => widget.ttsService.speak(
                            _currentSign,
                            flush: true,
                            ignoreMute: true,
                          ),
                          icon: const Icon(Icons.volume_up_rounded),
                        ),
                        const SizedBox(width: 6),
                        IconButton.filledTonal(
                          tooltip: _showAvatar3D
                              ? 'Ver guía de texto'
                              : 'Ver referencia Muñeco 3D',
                          onPressed: () => setState(
                            () => _showAvatar3D = !_showAvatar3D,
                          ),
                          icon: Icon(
                            _showAvatar3D
                                ? Icons.menu_book_rounded
                                : Icons.view_in_ar_rounded,
                          ),
                        ),
                        const SizedBox(width: 6),
                        IconButton.outlined(
                          tooltip: _showGuideExpanded
                              ? 'Ocultar guía'
                              : 'Mostrar guía',
                          onPressed: () => setState(
                            () => _showGuideExpanded = !_showGuideExpanded,
                          ),
                          icon: Icon(
                            _showGuideExpanded
                                ? Icons.expand_more_rounded
                                : Icons.help_outline_rounded,
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 8),

                    // Live alignment bar
                    Row(
                      children: [
                        Text(
                          _signSucceeded ? 'Lograda' : 'Precisión en vivo',
                          style: Theme.of(context).textTheme.labelMedium,
                        ),
                        const SizedBox(width: 10),
                        Expanded(
                          child: ClipRRect(
                            borderRadius: BorderRadius.circular(6),
                            child: LinearProgressIndicator(
                              value: _liveProgress.clamp(0.0, 1.0),
                              minHeight: 8,
                              color: _signSucceeded
                                  ? Colors.green.shade600
                                  : scheme.primary,
                              backgroundColor: scheme.surfaceContainerHighest,
                            ),
                          ),
                        ),
                        const SizedBox(width: 8),
                        Text(
                          '${(_liveProgress * 100).round()}%',
                          style: Theme.of(context)
                              .textTheme
                              .labelMedium
                              ?.copyWith(fontWeight: FontWeight.bold),
                        ),
                      ],
                    ),
                    const SizedBox(height: 8),

                    // Interactive 3D Humanoid Reference OR scrollable step-by-step guide
                    if (_showAvatar3D)
                      Expanded(
                        child: HumanoidAvatar3D(
                          clips: widget.selfLearningEngine != null
                              ? widget.selfLearningEngine!
                                  .referenceClipsFor(_currentSign)
                              : [AvatarClip3D.proceduralForSign(_currentSign)],
                          height: 170,
                        ),
                      )
                    else if (_showGuideExpanded)
                      Expanded(
                        child: SingleChildScrollView(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text(
                                guide.description,
                                style: Theme.of(context).textTheme.bodyMedium,
                              ),
                              const SizedBox(height: 6),
                              Row(
                                crossAxisAlignment: CrossAxisAlignment.start,
                                children: [
                                  Icon(Icons.face_retouching_natural_rounded,
                                      size: 16, color: scheme.secondary),
                                  const SizedBox(width: 6),
                                  Expanded(
                                    child: Text(
                                      'RNM: ${guide.nonManualCue}',
                                      style: Theme.of(context)
                                          .textTheme
                                          .bodySmall
                                          ?.copyWith(color: scheme.secondary),
                                    ),
                                  ),
                                ],
                              ),
                              if (guide.tip.isNotEmpty) ...[
                                const SizedBox(height: 4),
                                Row(
                                  crossAxisAlignment: CrossAxisAlignment.start,
                                  children: [
                                    Icon(Icons.lightbulb_outline_rounded,
                                        size: 16, color: scheme.tertiary),
                                    const SizedBox(width: 6),
                                    Expanded(
                                      child: Text(
                                        'Tip: ${guide.tip}',
                                        style: Theme.of(context)
                                            .textTheme
                                            .bodySmall
                                            ?.copyWith(color: scheme.tertiary),
                                      ),
                                    ),
                                  ],
                                ),
                              ],
                            ],
                          ),
                        ),
                      )
                    else
                      const Spacer(),

                    const SizedBox(height: 8),

                    // Action buttons
                    Row(
                      children: [
                        if (_signSucceeded) ...[
                          OutlinedButton.icon(
                            onPressed: _repeatCurrentSign,
                            icon: const Icon(Icons.replay_rounded, size: 18),
                            label: const Text('Repetir'),
                          ),
                          const SizedBox(width: 8),
                          Expanded(
                            child: FilledButton.icon(
                              onPressed: () => _nextSign(skipped: false),
                              icon: const Icon(Icons.arrow_forward_rounded),
                              label: Text(
                                _currentIndex + 1 >= widget.signs.length
                                    ? 'Finalizar lección'
                                    : 'Siguiente seña',
                              ),
                            ),
                          ),
                        ] else ...[
                          TextButton.icon(
                            onPressed: () async {
                              if (widget.selfLearningEngine != null &&
                                  _recognizer.lastCapturedEmbedding != null) {
                                await widget.selfLearningEngine!
                                    .queuePendingVariant(
                                  label: _currentSign,
                                  embedding: _recognizer.lastCapturedEmbedding!,
                                  capturedClip: _recognizer.lastCapturedClip,
                                );
                                widget.onPendingChanged?.call();
                                await _onTargetAchieved(
                                  math.max(_liveProgress, 0.85),
                                );
                                if (context.mounted) {
                                  setState(() => _liveProgress = 1.0);
                                  ScaffoldMessenger.of(context).showSnackBar(
                                    SnackBar(
                                      content: Text(
                                        'Tu forma de «$_currentSign» quedó guardada en Calibrar para entrenarla después.',
                                      ),
                                    ),
                                  );
                                }
                              } else {
                                await _openCalibrateForCurrentSign();
                              }
                            },
                            icon: const Icon(Icons.bookmark_add_outlined,
                                size: 18),
                            label: const Text('Guardar mi forma'),
                          ),
                          const Spacer(),
                          OutlinedButton(
                            onPressed: () => _nextSign(skipped: true),
                            child: const Text('Saltar'),
                          ),
                        ],
                      ],
                    ),
                  ],
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildSummaryScaffold(BuildContext context, ColorScheme scheme) {
    final avgConf = _sessionConfidences.isEmpty
        ? 0.0
        : _sessionConfidences.reduce((a, b) => a + b) /
            _sessionConfidences.length;

    return Scaffold(
      appBar: AppBar(title: const Text('Resumen de práctica')),
      body: Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(
                Icons.emoji_events_rounded,
                size: 72,
                color: scheme.primary,
              ),
              const SizedBox(height: 16),
              Text(
                '¡Lección completada!',
                style: Theme.of(context)
                    .textTheme
                    .headlineSmall
                    ?.copyWith(fontWeight: FontWeight.w800),
              ),
              const SizedBox(height: 8),
              Text(
                widget.title,
                style: Theme.of(context)
                    .textTheme
                    .titleMedium
                    ?.copyWith(color: scheme.onSurfaceVariant),
              ),
              const SizedBox(height: 24),
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceEvenly,
                children: [
                  _SummaryMetric(
                    label: 'Logradas',
                    value: '$_sessionSucceededCount / ${widget.signs.length}',
                  ),
                  _SummaryMetric(
                    label: 'Precisión media',
                    value: '${(avgConf * 100).round()}%',
                  ),
                  _SummaryMetric(
                    label: 'Racha',
                    value: '${widget.progressStore.streakDays} d',
                  ),
                ],
              ),
              const SizedBox(height: 28),
              SizedBox(
                width: double.infinity,
                child: FilledButton.icon(
                  onPressed: () => Navigator.of(context).pop(),
                  icon: const Icon(Icons.check_rounded),
                  label: const Text('Volver a Aprender'),
                ),
              ),
              const SizedBox(height: 10),
              SizedBox(
                width: double.infinity,
                child: OutlinedButton.icon(
                  onPressed: () {
                    setState(() {
                      _completedLesson = false;
                      _currentIndex = 0;
                      _sessionSucceededCount = 0;
                      _sessionConfidences.clear();
                      _configureForCurrentSign();
                    });
                  },
                  icon: const Icon(Icons.replay_rounded),
                  label: const Text('Practicar de nuevo'),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _SummaryMetric extends StatelessWidget {
  final String label;
  final String value;

  const _SummaryMetric({required this.label, required this.value});

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Column(
      children: [
        Text(
          value,
          style: Theme.of(context).textTheme.titleLarge?.copyWith(
                fontWeight: FontWeight.w800,
                color: scheme.primary,
              ),
        ),
        const SizedBox(height: 2),
        Text(label, style: Theme.of(context).textTheme.bodySmall),
      ],
    );
  }
}
