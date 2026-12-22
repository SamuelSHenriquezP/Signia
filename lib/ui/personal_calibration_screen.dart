import 'dart:async';
import 'dart:collection';

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../camera/camera_service.dart';
import '../camera/holistic_frame.dart';
import '../features/holistic_feature_extractor.dart';
import '../ml/avatar_pose_3d.dart';
import '../ml/avatar_to_machine_trainer.dart';
import '../ml/prototype_store.dart';
import '../ml/self_learning_engine.dart';
import '../ml/sign_vocabulary.dart';
import 'holistic_overlay_painter.dart';
import 'humanoid_avatar_3d.dart';

/// On-device Few-Shot calibration & custom-sign teaching screen (100% offline).
///
/// Features:
/// - Live camera preview + holistic skeleton overlay
/// - Automatic 3-2-1 countdown so the user can position their hands
/// - Guided multi-repetition capture (recommended 3 reps per sign)
/// - Instant "Probar ahora" live matching mode to verify learned prototypes
class PersonalCalibrationScreen extends StatefulWidget {
  final CameraService cameraService;
  final SignVocabulary vocabulary;
  final PrototypeStore prototypeStore;
  final SelfLearningEngine? selfLearningEngine;
  final bool isActive;
  final bool cameraPermissionGranted;
  final String? initialSign;
  final bool showAppBar;
  final VoidCallback? onPrototypesChanged;

  const PersonalCalibrationScreen({
    super.key,
    required this.cameraService,
    required this.vocabulary,
    required this.prototypeStore,
    this.selfLearningEngine,
    this.isActive = true,
    this.cameraPermissionGranted = true,
    this.initialSign,
    this.showAppBar = true,
    this.onPrototypesChanged,
  });

  @override
  State<PersonalCalibrationScreen> createState() =>
      _PersonalCalibrationScreenState();
}

class _PersonalCalibrationScreenState extends State<PersonalCalibrationScreen> {
  static const int _targetFrames = 56;
  static const int _recommendedReps = 3;

  final _customCtrl = TextEditingController();
  late HolisticFeatureExtractor _extractor;

  String _selectedSign = 'Gracias';
  bool _isRecording = false;
  bool _isTestingLive = false;
  bool _liveMirrorAvatar = false;
  bool _mirrorBothHands = true;
  int _countdown = 0;
  Timer? _countdownTimer;

  HolisticFrame? _latestFrame;
  final List<Float32List> _recordedFeatures = [];
  final List<HolisticFrame> _recordedRawFrames = [];
  final ListQueue<Float32List> _liveTestWindow = ListQueue<Float32List>();
  int _testStrideCounter = 0;
  PrototypeMatch? _liveMatch;

  StreamSubscription<HolisticFrame>? _sub;

  @override
  void initState() {
    super.initState();
    _extractor = HolisticFeatureExtractor(
      useFaceFeatures: widget.vocabulary.useFaceFeatures,
    );
    final signs = widget.vocabulary.signEntries.map((e) => e.name).toList();
    if (widget.initialSign != null && signs.contains(widget.initialSign)) {
      _selectedSign = widget.initialSign!;
    } else if (signs.isNotEmpty) {
      _selectedSign = signs.first;
    }
    if (widget.isActive) {
      _attachStream();
    }
  }

  @override
  void didUpdateWidget(covariant PersonalCalibrationScreen oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.vocabulary.useFaceFeatures !=
        widget.vocabulary.useFaceFeatures) {
      _extractor = HolisticFeatureExtractor(
        useFaceFeatures: widget.vocabulary.useFaceFeatures,
      );
    }
    if (oldWidget.vocabulary != widget.vocabulary) {
      final signs = widget.vocabulary.signEntries.map((e) => e.name).toList();
      if (signs.isNotEmpty && !signs.contains(_selectedSign)) {
        _selectedSign = signs.first;
      }
    }
    if (oldWidget.isActive != widget.isActive) {
      if (widget.isActive) {
        _attachStream();
      } else {
        _detachStream();
      }
    }
    if (widget.initialSign != null &&
        widget.initialSign != oldWidget.initialSign) {
      final signs = widget.vocabulary.signEntries.map((e) => e.name).toList();
      if (signs.contains(widget.initialSign)) {
        _selectedSign = widget.initialSign!;
      }
    }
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

  void _detachStream() {
    _countdownTimer?.cancel();
    _countdownTimer = null;
    _countdown = 0;
    _isRecording = false;
    _sub?.cancel();
    _sub = null;
  }

  void _onFrame(HolisticFrame frame) {
    if (!mounted || !widget.isActive) return;

    if (_isRecording) {
      if (frame.hasAnyHand) {
        _recordedFeatures.add(_extractor.extract(frame));
        _recordedRawFrames.add(frame);
        if (_recordedFeatures.length >= _targetFrames) {
          _finishRecording();
        }
      }
    } else if (_isTestingLive && !widget.prototypeStore.isEmpty) {
      if (frame.hasAnyHand) {
        _liveTestWindow.addLast(_extractor.extract(frame));
        while (_liveTestWindow.length > 36) {
          _liveTestWindow.removeFirst();
        }
        _testStrideCounter++;
        if (_liveTestWindow.length >= 12 && _testStrideCounter >= 3) {
          _testStrideCounter = 0;
          final resampled = HolisticFeatureExtractor.resampleSequence(
            _liveTestWindow.toList(growable: false),
            targetLength: widget.vocabulary.sequenceLength,
          );
          final emb = PrototypeStore.computeEmbedding(resampled);
          _liveMatch = widget.prototypeStore.match(emb);
        }
      } else {
        _liveTestWindow.clear();
        _liveMatch = null;
      }
    }

    setState(() {
      _latestFrame = frame;
    });
  }

  @override
  void dispose() {
    _detachStream();
    _customCtrl.dispose();
    super.dispose();
  }

  String get _targetLabel {
    final custom = _customCtrl.text.trim();
    return custom.isNotEmpty ? custom : _selectedSign;
  }

  int get _currentTargetReps =>
      widget.prototypeStore.getByLabel(_targetLabel)?.sampleCount ?? 0;

  void _startCountdownAndRecord() {
    if (_isRecording || _countdown > 0) return;
    _isTestingLive = false;
    _liveMatch = null;
    _liveTestWindow.clear();

    setState(() => _countdown = 3);
    HapticFeedback.selectionClick();

    _countdownTimer?.cancel();
    _countdownTimer = Timer.periodic(const Duration(seconds: 1), (timer) {
      if (!mounted) {
        timer.cancel();
        return;
      }
      if (_countdown > 1) {
        setState(() => _countdown--);
        HapticFeedback.selectionClick();
      } else {
        timer.cancel();
        _countdownTimer = null;
        _beginCapture();
      }
    });
  }

  void _cancelCountdownOrRecording() {
    _countdownTimer?.cancel();
    _countdownTimer = null;
    if (_isRecording) {
      _finishRecording();
    } else {
      setState(() => _countdown = 0);
    }
  }

  void _beginCapture() {
    _extractor.reset();
    _recordedFeatures.clear();
    _recordedRawFrames.clear();
    HapticFeedback.mediumImpact();
    setState(() {
      _countdown = 0;
      _isRecording = true;
    });
  }

  Future<void> _trainMachineFromAvatar(AvatarClip3D clip) async {
    final report = await AvatarToMachineTrainer.trainFromAvatarClip(
      clip: clip,
      prototypeStore: widget.prototypeStore,
      useFaceFeatures: widget.vocabulary.useFaceFeatures,
      includeMirroredHand: _mirrorBothHands,
      targetLength: widget.vocabulary.sequenceLength,
    );
    widget.onPrototypesChanged?.call();
    if (!mounted) return;
    setState(() {});
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(
          '¡Muñeco 3D entrenó a la IA! +${report.generatedVariants} variantes para «${report.label}» en ${report.computeMs} ms.',
        ),
      ),
    );
  }

  Future<void> _finishRecording() async {
    if (!_isRecording) return;
    setState(() => _isRecording = false);

    if (_recordedFeatures.length < 8) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text(
              'Muestra muy corta: mantén tus manos visibles y haz la seña completa.',
            ),
          ),
        );
      }
      return;
    }

    final resampled = HolisticFeatureExtractor.resampleSequence(
      _recordedFeatures,
      targetLength: widget.vocabulary.sequenceLength,
    );
    final emb = PrototypeStore.computeEmbedding(resampled);
    final label = _targetLabel;
    if (widget.selfLearningEngine != null) {
      final clip = AvatarClip3D.fromHolisticFrames(
        label,
        _recordedRawFrames,
        sourceTag: 'Tu variante',
      );
      await widget.selfLearningEngine!.confirmOrCorrectSign(
        confirmedLabel: label,
        embedding: emb,
        capturedClip: clip,
        rawFrames: List<HolisticFrame>.of(_recordedRawFrames),
        feedbackType: 'calibration',
      );
    } else {
      widget.prototypeStore.addExample(label, emb);
      await widget.prototypeStore.saveToDisk();
    }
    widget.onPrototypesChanged?.call();
    HapticFeedback.heavyImpact();

    if (mounted) {
      final count = widget.prototypeStore.getByLabel(label)?.sampleCount ?? 1;
      setState(() {});
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(
            'Repetición #$count guardada para «$label» (${_recordedFeatures.length} cuadros).',
          ),
        ),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final signNames = widget.vocabulary.signEntries.map((e) => e.name).toList();
    final saved = widget.prototypeStore.all;
    final hasHands = _latestFrame?.hasAnyHand ?? false;
    final reps = _currentTargetReps;

    final body = ListView(
      padding: const EdgeInsets.fromLTRB(16, 12, 16, 24),
      children: [
        // Live camera viewport with skeleton & countdown overlay
        AspectRatio(
          aspectRatio: 4 / 3,
          child: ClipRRect(
            borderRadius: BorderRadius.circular(20),
            child: Stack(
              fit: StackFit.expand,
              children: [
                if (widget.isActive &&
                    widget.cameraPermissionGranted &&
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
                        Icon(Icons.videocam_rounded,
                            size: 40, color: scheme.outline),
                        const SizedBox(height: 8),
                        Text(
                          'Vista previa de cámara activa en Android',
                          style: Theme.of(context).textTheme.bodySmall,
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
                        showMotionTrail: false,
                      ),
                    ),
                  ),
                ),
                // Top-left hand readiness badge
                Positioned(
                  top: 10,
                  left: 10,
                  child: Container(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 10,
                      vertical: 5,
                    ),
                    decoration: BoxDecoration(
                      color: (hasHands ? Colors.green.shade700 : Colors.black87)
                          .withValues(alpha: 0.78),
                      borderRadius: BorderRadius.circular(20),
                    ),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Icon(
                          hasHands
                              ? Icons.check_circle_rounded
                              : Icons.pan_tool_alt_outlined,
                          size: 15,
                          color: Colors.white,
                        ),
                        const SizedBox(width: 6),
                        Text(
                          hasHands ? 'Manos detectadas' : 'Muestra tus manos',
                          style: const TextStyle(
                            color: Colors.white,
                            fontSize: 12,
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
                // Countdown overlay
                if (_countdown > 0)
                  Container(
                    color: Colors.black.withValues(alpha: 0.48),
                    alignment: Alignment.center,
                    child: Column(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Text(
                          '$_countdown',
                          style: const TextStyle(
                            color: Colors.white,
                            fontSize: 64,
                            fontWeight: FontWeight.w900,
                          ),
                        ),
                        Text(
                          'Prepárate para hacer «$_targetLabel»',
                          style: const TextStyle(
                            color: Colors.white,
                            fontSize: 14,
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                      ],
                    ),
                  ),
                // Recording progress bar overlay
                if (_isRecording)
                  Positioned(
                    bottom: 12,
                    left: 14,
                    right: 14,
                    child: Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 12,
                        vertical: 8,
                      ),
                      decoration: BoxDecoration(
                        color: scheme.error.withValues(alpha: 0.88),
                        borderRadius: BorderRadius.circular(14),
                      ),
                      child: Column(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          Row(
                            children: [
                              const Icon(Icons.fiber_manual_record_rounded,
                                  color: Colors.white, size: 16),
                              const SizedBox(width: 6),
                              Expanded(
                                child: Text(
                                  'Grabando «$_targetLabel» (${_recordedFeatures.length}/$_targetFrames)',
                                  style: const TextStyle(
                                    color: Colors.white,
                                    fontWeight: FontWeight.w700,
                                    fontSize: 12.5,
                                  ),
                                ),
                              ),
                            ],
                          ),
                          const SizedBox(height: 6),
                          LinearProgressIndicator(
                            value: (_recordedFeatures.length / _targetFrames)
                                .clamp(0.0, 1.0),
                            backgroundColor: Colors.white24,
                            color: Colors.white,
                          ),
                        ],
                      ),
                    ),
                  ),
                // Live test overlay
                if (_isTestingLive && !_isRecording && _countdown == 0)
                  Positioned(
                    bottom: 12,
                    left: 14,
                    right: 14,
                    child: Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 12,
                        vertical: 8,
                      ),
                      decoration: BoxDecoration(
                        color: Colors.black.withValues(alpha: 0.78),
                        borderRadius: BorderRadius.circular(14),
                      ),
                      child: Row(
                        children: [
                          Icon(Icons.radar_rounded,
                              color: scheme.primaryContainer, size: 18),
                          const SizedBox(width: 8),
                          Expanded(
                            child: Text(
                              _liveMatch == null
                                  ? 'Haz una seña calibrada para probarla...'
                                  : 'Coincidencia: ${_liveMatch!.label} (${(_liveMatch!.similarity * 100).round()}%)',
                              style: const TextStyle(
                                color: Colors.white,
                                fontWeight: FontWeight.w600,
                                fontSize: 13,
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 14),

        // Sign selector + custom input
        if (signNames.isNotEmpty)
          DropdownButtonFormField<String>(
            key: ValueKey(_selectedSign),
            initialValue: signNames.contains(_selectedSign)
                ? _selectedSign
                : signNames.first,
            decoration: InputDecoration(
              labelText: 'Calibrar seña existente de LSC',
              filled: true,
              fillColor: scheme.surfaceContainerHighest.withValues(alpha: 0.45),
              border: OutlineInputBorder(
                borderRadius: BorderRadius.circular(16),
                borderSide: BorderSide.none,
              ),
              isDense: true,
            ),
            items: signNames
                .map((s) => DropdownMenuItem(value: s, child: Text(s)))
                .toList(),
            onChanged: (v) {
              if (v != null) setState(() => _selectedSign = v);
            },
          ),
        const SizedBox(height: 10),
        TextField(
          controller: _customCtrl,
          decoration: InputDecoration(
            labelText: 'O enseña una seña nueva personalizada (opcional)',
            hintText: 'Ej.: Ayuda, Agua, Médico, Baño...',
            filled: true,
            fillColor: scheme.surfaceContainerHighest.withValues(alpha: 0.45),
            border: OutlineInputBorder(
              borderRadius: BorderRadius.circular(16),
              borderSide: BorderSide.none,
            ),
            isDense: true,
          ),
          onChanged: (_) => setState(() {}),
        ),
        const SizedBox(height: 12),

        // Guided 3-repetition progress
        Row(
          children: [
            Expanded(
              child: Text(
                'Repeticiones de «$_targetLabel»: $reps / $_recommendedReps recomendadas',
                style: Theme.of(context).textTheme.bodySmall?.copyWith(
                      fontWeight: FontWeight.w600,
                      color: reps >= _recommendedReps
                          ? Colors.green.shade700
                          : scheme.onSurfaceVariant,
                    ),
              ),
            ),
            if (reps >= _recommendedReps)
              Icon(Icons.verified_rounded,
                  size: 18, color: Colors.green.shade700),
          ],
        ),
        const SizedBox(height: 6),
        ClipRRect(
          borderRadius: BorderRadius.circular(6),
          child: LinearProgressIndicator(
            value: (reps / _recommendedReps).clamp(0.0, 1.0),
            minHeight: 6,
          ),
        ),
        const SizedBox(height: 14),

        // Primary record button + live test toggle
        Row(
          children: [
            Expanded(
              child: FilledButton.icon(
                onPressed: (_isRecording || _countdown > 0)
                    ? _cancelCountdownOrRecording
                    : _startCountdownAndRecord,
                style: FilledButton.styleFrom(
                  backgroundColor:
                      (_isRecording || _countdown > 0) ? scheme.error : scheme.primary,
                  padding: const EdgeInsets.symmetric(vertical: 14),
                ),
                icon: Icon(
                  (_isRecording || _countdown > 0)
                      ? Icons.stop_circle_rounded
                      : Icons.fiber_manual_record_rounded,
                ),
                label: Text(
                  _countdown > 0
                      ? 'Cancelar ($_countdown)'
                      : _isRecording
                          ? 'Detener y guardar'
                          : 'Grabar repetición',
                ),
              ),
            ),
            if (saved.isNotEmpty) ...[
              const SizedBox(width: 10),
              FilledButton.tonalIcon(
                onPressed: (_isRecording || _countdown > 0)
                    ? null
                    : () {
                        setState(() {
                          _isTestingLive = !_isTestingLive;
                          _liveTestWindow.clear();
                          _liveMatch = null;
                          _extractor.reset();
                        });
                      },
                style: FilledButton.styleFrom(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 14,
                    vertical: 14,
                  ),
                ),
                icon: Icon(
                  _isTestingLive ? Icons.stop_rounded : Icons.play_arrow_rounded,
                ),
                label: Text(_isTestingLive ? 'Parar' : 'Probar'),
              ),
            ],
          ],
        ),
        const SizedBox(height: 18),

        // 3D Humanoid bidirectional studio:
        // 1) We teach the Avatar (Live 3D Mirror mode, millisecond-accurate)
        // 2) The Avatar teaches the Machine (Avatar-to-IA 8 synthetic variants)
        Row(
          children: [
            Expanded(
              child: Text(
                'Estudio Muñeco 3D · «$_targetLabel»',
                style: Theme.of(context)
                    .textTheme
                    .titleMedium
                    ?.copyWith(fontWeight: FontWeight.bold),
              ),
            ),
            FilterChip(
              label: const Text('Espejo en vivo'),
              selected: _liveMirrorAvatar,
              onSelected: (v) => setState(() => _liveMirrorAvatar = v),
              visualDensity: VisualDensity.compact,
            ),
          ],
        ),
        const SizedBox(height: 8),
        HumanoidAvatar3D(
          clips: widget.selfLearningEngine != null
              ? widget.selfLearningEngine!.referenceClipsFor(_targetLabel)
              : [AvatarClip3D.proceduralForSign(_targetLabel)],
          livePose: (_liveMirrorAvatar || _isRecording) && _latestFrame != null
              ? AvatarPose3D.fromHolisticFrame(_latestFrame!)
              : null,
          height: 215,
          onTrainMachineFromClip: _trainMachineFromAvatar,
        ),
        CheckboxListTile(
          value: _mirrorBothHands,
          onChanged: (v) => setState(() => _mirrorBothHands = v ?? true),
          contentPadding: EdgeInsets.zero,
          dense: true,
          title: const Text(
            'Al entrenar desde el muñeco, generar variantes para mano izquierda y derecha',
            style: TextStyle(fontSize: 12.5),
          ),
        ),
        const SizedBox(height: 12),

        // Deferred self-learning inbox (items queued from "¿Intentaste decir...?")
        if (widget.selfLearningEngine != null &&
            widget.selfLearningEngine!.pendingQueue.isNotEmpty) ...[
          Card(
            elevation: 0,
            color: scheme.tertiaryContainer.withValues(alpha: 0.45),
            child: Padding(
              padding: const EdgeInsets.all(14),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    children: [
                      Icon(Icons.inbox_rounded,
                          size: 20, color: scheme.tertiary),
                      const SizedBox(width: 8),
                      Expanded(
                        child: Text(
                          'Pendientes por aprender (${widget.selfLearningEngine!.pendingCount})',
                          style: Theme.of(context)
                              .textTheme
                              .titleSmall
                              ?.copyWith(fontWeight: FontWeight.w800),
                        ),
                      ),
                      TextButton(
                        onPressed: () async {
                          final n = await widget.selfLearningEngine!
                              .approveAllPending();
                          widget.onPrototypesChanged?.call();
                          if (!context.mounted) return;
                          setState(() {});
                          ScaffoldMessenger.of(context).showSnackBar(
                            SnackBar(
                              content: Text(
                                '¡Listo! Se aprendieron $n variantes pendientes.',
                              ),
                            ),
                          );
                        },
                        child: const Text('Aprender todos'),
                      ),
                    ],
                  ),
                  const SizedBox(height: 4),
                  const Text(
                    'Gestos guardados mientras traducías para revisarlos y entrenarlos cuando quieras:',
                    style: TextStyle(fontSize: 12),
                  ),
                  const SizedBox(height: 8),
                  for (final item in widget.selfLearningEngine!.pendingQueue)
                    ListTile(
                      dense: true,
                      contentPadding: EdgeInsets.zero,
                      leading: const Icon(Icons.sign_language_rounded, size: 20),
                      title: Text(
                        item.label,
                        style: const TextStyle(fontWeight: FontWeight.w700),
                      ),
                      subtitle: Text(
                        item.predictedLabel != null &&
                                item.predictedLabel != item.label
                            ? 'Antes detectado como «${item.predictedLabel}»'
                            : 'Variante confirmada en frase',
                      ),
                      trailing: Row(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          IconButton(
                            tooltip: 'Aprender esta variante',
                            icon: Icon(Icons.check_circle_rounded,
                                color: Colors.green.shade700),
                            onPressed: () async {
                              await widget.selfLearningEngine!
                                  .approvePendingItem(item.id);
                              widget.onPrototypesChanged?.call();
                              if (mounted) setState(() {});
                            },
                          ),
                          IconButton(
                            tooltip: 'Descartar',
                            icon: const Icon(Icons.close_rounded),
                            onPressed: () async {
                              await widget.selfLearningEngine!
                                  .dismissPendingItem(item.id);
                              widget.onPrototypesChanged?.call();
                              if (mounted) setState(() {});
                            },
                          ),
                        ],
                      ),
                    ),
                ],
              ),
            ),
          ),
          const SizedBox(height: 14),
        ],

        // Saved prototypes list + JSONL export for permanent retraining
        Row(
          children: [
            Expanded(
              child: Text(
                'Señas calibradas en este teléfono (${saved.length})',
                style: Theme.of(context)
                    .textTheme
                    .titleMedium
                    ?.copyWith(fontWeight: FontWeight.bold),
              ),
            ),
            if (widget.selfLearningEngine != null &&
                (widget.selfLearningEngine!.totalReferenceClips > 0 ||
                    widget.selfLearningEngine!.savedDevFeedbackCount > 0))
              FilledButton.tonalIcon(
                onPressed: () async {
                  final res = await widget.selfLearningEngine!
                      .exportAndSendToDevelopment(openShareSheet: true);
                  if (!context.mounted) return;
                  ScaffoldMessenger.of(context).showSnackBar(
                    SnackBar(
                      content: Text(
                        res.totalSamples > 0
                            ? '${res.totalSamples} muestras guardadas en ${res.savedLocation ?? "Descargas/Signia"} para autoentrenamiento'
                            : 'No hay muestras nuevas para exportar.',
                      ),
                    ),
                  );
                },
                icon: const Icon(Icons.send_rounded, size: 17),
                label: const Text('Enviar a desarrollo'),
              ),
          ],
        ),
        const SizedBox(height: 8),
        if (saved.isEmpty)
          Card(
            elevation: 0,
            color: scheme.surfaceContainerLow,
            child: const Padding(
              padding: EdgeInsets.all(14),
              child: Text(
                'Graba 2 o 3 repeticiones naturales de cualquier seña que te cueste —o una seña nueva— para que Signia la reconozca mejor, 100% offline.',
              ),
            ),
          )
        else
          for (final proto in saved)
            Card(
              elevation: 0,
              color: scheme.surfaceContainerLow,
              child: ListTile(
                leading: CircleAvatar(
                  backgroundColor: scheme.primaryContainer,
                  child: Text(
                    '${proto.sampleCount}',
                    style: TextStyle(
                      color: scheme.onPrimaryContainer,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                ),
                title: Text(
                  proto.label,
                  style: const TextStyle(fontWeight: FontWeight.w600),
                ),
                subtitle: Text(
                  '${proto.samples.length} ejemplares activos · ${proto.sampleCount} grabaciones',
                ),
                trailing: IconButton(
                  tooltip: 'Eliminar prototipo',
                  icon: const Icon(Icons.delete_outline_rounded),
                  onPressed: () async {
                    if (widget.selfLearningEngine != null) {
                      await widget.selfLearningEngine!
                          .removeSignCompletely(proto.label);
                    } else {
                      widget.prototypeStore.removeLabel(proto.label);
                      await widget.prototypeStore.saveToDisk();
                    }
                    widget.onPrototypesChanged?.call();
                    if (mounted) setState(() {});
                  },
                ),
              ),
            ),
        if (widget.selfLearningEngine != null &&
            widget.selfLearningEngine!.learnedPhrases.isNotEmpty) ...[
          const SizedBox(height: 20),
          Text(
            'Frases compuestas aprendidas (${widget.selfLearningEngine!.learnedPhrases.length})',
            style: Theme.of(context)
                .textTheme
                .titleMedium
                ?.copyWith(fontWeight: FontWeight.bold),
          ),
          const SizedBox(height: 8),
          for (int i = 0;
              i < widget.selfLearningEngine!.learnedPhrases.length;
              i++)
            Card(
              elevation: 0,
              color: scheme.surfaceContainerLow,
              child: ListTile(
                leading: const Icon(Icons.auto_awesome_rounded),
                title: Text(
                  widget.selfLearningEngine!.learnedPhrases[i].meaning,
                  style: const TextStyle(fontWeight: FontWeight.w600),
                ),
                subtitle: Text(
                  widget.selfLearningEngine!.learnedPhrases[i].glosses
                      .join(' + '),
                ),
                trailing: IconButton(
                  tooltip: 'Eliminar frase aprendida',
                  icon: const Icon(Icons.delete_outline_rounded),
                  onPressed: () async {
                    await widget.selfLearningEngine!.removePhraseAt(i);
                    if (mounted) setState(() {});
                  },
                ),
              ),
            ),
        ],
        if (widget.selfLearningEngine != null) ...[
          const SizedBox(height: 20),
          Card(
            elevation: 0,
            color: scheme.secondaryContainer.withValues(alpha: 0.4),
            child: Padding(
              padding: const EdgeInsets.all(14),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    children: [
                      Icon(Icons.public_rounded,
                          size: 20, color: scheme.secondary),
                      const SizedBox(width: 8),
                      Expanded(
                        child: Text(
                          'Paquetes Regionales (.signia.json)',
                          style: Theme.of(context)
                              .textTheme
                              .titleSmall
                              ?.copyWith(fontWeight: FontWeight.w800),
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 6),
                  const Text(
                    'Comparte o importa dialectos y variantes regionales (Bogotá, Medellín, Cali, Costa) sin internet y sin borrar tu vocabulario actual.',
                    style: TextStyle(fontSize: 12.5),
                  ),
                  const SizedBox(height: 10),
                  Wrap(
                    spacing: 8,
                    runSpacing: 8,
                    children: [
                      FilledButton.tonalIcon(
                        onPressed: () async {
                          final path = await widget.selfLearningEngine!
                              .saveRegionalPackToDisk(
                            packName: 'Mi Dialecto LSC',
                            region: 'Colombia',
                          );
                          if (!context.mounted) return;
                          ScaffoldMessenger.of(context).showSnackBar(
                            SnackBar(
                              content: Text(
                                path != null
                                    ? 'Paquete regional guardado en $path'
                                    : 'No se pudo guardar el paquete regional.',
                              ),
                            ),
                          );
                        },
                        icon: const Icon(Icons.ios_share_rounded, size: 17),
                        label: const Text('Exportar paquete'),
                      ),
                      OutlinedButton.icon(
                        onPressed: () async {
                          final ctrl = TextEditingController();
                          final raw = await showDialog<String>(
                            context: context,
                            builder: (ctx) => AlertDialog(
                              title: const Text('Importar paquete .signia.json'),
                              content: TextField(
                                controller: ctrl,
                                maxLines: 5,
                                decoration: const InputDecoration(
                                  hintText:
                                      'Pega aquí el contenido del paquete .signia.json...',
                                  border: OutlineInputBorder(),
                                ),
                              ),
                              actions: [
                                TextButton(
                                  onPressed: () => Navigator.pop(ctx),
                                  child: const Text('Cancelar'),
                                ),
                                FilledButton(
                                  onPressed: () =>
                                      Navigator.pop(ctx, ctrl.text.trim()),
                                  child: const Text('Importar'),
                                ),
                              ],
                            ),
                          );
                          ctrl.dispose();
                          if (raw == null || raw.isEmpty) return;
                          try {
                            final res = await widget.selfLearningEngine!
                                .importRegionalPackJson(raw);
                            widget.onPrototypesChanged?.call();
                            if (!context.mounted) return;
                            setState(() {});
                            ScaffoldMessenger.of(context).showSnackBar(
                              SnackBar(
                                content: Text(
                                  'Importado «${res.packName}»: +${res.signsMerged} señas, +${res.clipsMerged} clips 3D, +${res.phrasesMerged} frases.',
                                ),
                              ),
                            );
                          } catch (_) {
                            if (!context.mounted) return;
                            ScaffoldMessenger.of(context).showSnackBar(
                              const SnackBar(
                                content: Text(
                                  'Formato de paquete .signia.json no válido.',
                                ),
                              ),
                            );
                          }
                        },
                        icon: const Icon(Icons.download_rounded, size: 17),
                        label: const Text('Importar paquete'),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
        ],
      ],
    );

    if (!widget.showAppBar) {
      return SafeArea(
        child: Column(
          children: [
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 10, 16, 4),
              child: Row(
                children: [
                  Icon(Icons.auto_fix_high_rounded,
                      color: scheme.primary, size: 22),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Text(
                      'Calibrar y Enseñar Señas',
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: Theme.of(context)
                          .textTheme
                          .titleMedium
                          ?.copyWith(fontWeight: FontWeight.w800),
                    ),
                  ),
                ],
              ),
            ),
            Expanded(child: body),
          ],
        ),
      );
    }

    return Scaffold(
      appBar: AppBar(
        title: const Text('Calibrar / Enseñar Seña'),
      ),
      body: body,
    );
  }
}
