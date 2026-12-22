import 'dart:async';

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
import '../ml/sign_vocabulary.dart';
import '../ml/tflite_backend.dart';
import '../speech/lsc_spanish_normalizer.dart';
import '../speech/offline_stt_service.dart';
import '../speech/offline_tts_service.dart';
import '../speech/spanish_to_lsc_translator.dart';
import 'holistic_overlay_painter.dart';
import 'humanoid_avatar_3d.dart';

class _ConversationMessage {
  final bool fromSigner; // true = Deaf signer (LSC -> ES), false = Hearing (Voice/Text -> LSC 3D)
  final String text;
  final List<String> glosses;
  final AvatarClip3D? avatarClip;

  const _ConversationMessage({
    required this.fromSigner,
    required this.text,
    this.glosses = const [],
    this.avatarClip,
  });
}

/// Live two-way Deaf <-> Hearing conversation screen:
/// - Deaf signer signs in LSC -> live Spanish message + TTS audio
/// - Hearing person speaks (Android STT) or types -> 3D Humanoid Avatar signs
///   the full LSC reply (with automatic A-Z fingerspelling for names/new words).
class ConversationScreen extends StatefulWidget {
  final CameraService cameraService;
  final SignInferenceBackend backend;
  final SignVocabulary vocabulary;
  final PrototypeStore prototypeStore;
  final SelfLearningEngine selfLearningEngine;
  final OfflineTtsService ttsService;
  final bool cameraPermissionGranted;

  const ConversationScreen({
    super.key,
    required this.cameraService,
    required this.backend,
    required this.vocabulary,
    required this.prototypeStore,
    required this.selfLearningEngine,
    required this.ttsService,
    this.cameraPermissionGranted = true,
  });

  @override
  State<ConversationScreen> createState() => _ConversationScreenState();
}

class _ConversationScreenState extends State<ConversationScreen> {
  final OfflineSttService _sttService = OfflineSttService();
  final TextEditingController _replyCtrl = TextEditingController();
  final RnmGrammarDetector _rnmDetector = RnmGrammarDetector();
  late final RealtimeSignRecognizer _recognizer;

  StreamSubscription<HolisticFrame>? _sub;
  HolisticFrame? _latestFrame;
  bool _frameInFlight = false;
  bool _showingAvatarReply = false;
  bool _isListeningVoice = false;

  final List<String> _liveGlosses = [];
  final List<_ConversationMessage> _messages = [];
  AvatarClip3D? _activeReplyClip;

  @override
  void initState() {
    super.initState();
    _recognizer = RealtimeSignRecognizer(
      backend: widget.backend,
      vocabulary: widget.vocabulary,
      prototypeStore: widget.prototypeStore,
      selfLearningEngine: widget.selfLearningEngine,
    );
    _attachStream();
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

  @override
  void dispose() {
    _sub?.cancel();
    _sttService.stop();
    _replyCtrl.dispose();
    super.dispose();
  }

  Future<void> _onFrame(HolisticFrame frame) async {
    if (!mounted || _showingAvatarReply || _frameInFlight) return;
    _frameInFlight = true;
    try {
      final cue = _rnmDetector.updateFromFrame(frame);
      final snap = await _recognizer.processFrame(frame);
      if (!mounted) return;

      if (snap.newlyRecognizedSign != null &&
          snap.newlyRecognizedSign!.isNotEmpty) {
        _liveGlosses.add(snap.newlyRecognizedSign!);
        HapticFeedback.lightImpact();
      }

      if (snap.phrasePauseDetected && _liveGlosses.isNotEmpty) {
        _commitSignerMessage(cue);
      }

      setState(() => _latestFrame = frame);
    } catch (_) {
      // Resilient live loop.
    } finally {
      _frameInFlight = false;
    }
  }

  void _commitSignerMessage(RnmCue cue) {
    if (_liveGlosses.isEmpty) return;
    final glossesCopy = List<String>.from(_liveGlosses);
    final composed = LscSpanishNormalizer.normalize(
      glossesCopy,
      learnedPhrases: widget.selfLearningEngine.learnedPhrases,
      rnmCue: cue,
    );
    _liveGlosses.clear();
    _rnmDetector.reset();
    _messages.insert(
      0,
      _ConversationMessage(
        fromSigner: true,
        text: composed,
        glosses: glossesCopy,
      ),
    );
    widget.ttsService.speak(composed, flush: true);
  }

  void _sendHearingReply(String text) {
    final trimmed = text.trim();
    if (trimmed.isEmpty) return;
    _replyCtrl.clear();

    final customLabels =
        widget.selfLearningEngine.prototypeStore.all.map((p) => p.label);
    final res = SpanishToLscTranslator.translate(
      trimmed,
      vocabulary: widget.vocabulary,
      learnedPhrases: widget.selfLearningEngine.learnedPhrases,
      customLabels: customLabels,
    );

    final clips = <AvatarClip3D>[];
    for (final tok in res.tokens) {
      if (tok.isFingerspelled) {
        clips.add(FingerspellingEngine.buildWordClip(tok.text));
      } else {
        final refs = widget.selfLearningEngine.referenceClipsFor(tok.text);
        clips.add(refs.length > 1 ? refs.last : refs.first);
      }
    }

    final merged = clips.isNotEmpty
        ? AvatarClip3D.concatenate(
            clips,
            label: trimmed,
            sourceTag: 'Respuesta 3D LSC',
          )
        : null;

    setState(() {
      _activeReplyClip = merged;
      _showingAvatarReply = merged != null;
      _messages.insert(
        0,
        _ConversationMessage(
          fromSigner: false,
          text: trimmed,
          glosses: res.tokens
              .map((t) => t.isFingerspelled ? 'Deletreo:${t.text}' : t.text)
              .toList(growable: false),
          avatarClip: merged,
        ),
      );
    });
  }

  Future<void> _listenVoiceAndReply() async {
    if (_isListeningVoice) {
      await _sttService.stop();
      setState(() => _isListeningVoice = false);
      return;
    }

    var granted = await _sttService.hasAudioPermission();
    if (!granted) {
      granted = await _sttService.requestAudioPermission();
    }
    if (!mounted) return;
    if (!granted) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Activa el permiso de micrófono para dictar por voz.'),
        ),
      );
      return;
    }

    setState(() => _isListeningVoice = true);
    try {
      final spoken = await _sttService.listenOnce();
      if (!mounted) return;
      setState(() => _isListeningVoice = false);
      if (spoken != null && spoken.trim().isNotEmpty) {
        _sendHearingReply(spoken);
      }
    } catch (e) {
      if (!mounted) return;
      setState(() => _isListeningVoice = false);
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Voz: $e')),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final livePreviewText = _liveGlosses.isEmpty
        ? ''
        : LscSpanishNormalizer.normalize(
            _liveGlosses,
            learnedPhrases: widget.selfLearningEngine.learnedPhrases,
            rnmCue: _rnmDetector.currentCue,
          );

    return Scaffold(
      appBar: AppBar(
        title: const Text('Conversación Sordo ↔ Oyente'),
        actions: [
          TextButton.icon(
            onPressed: () {
              setState(() => _showingAvatarReply = !_showingAvatarReply);
            },
            icon: Icon(
              _showingAvatarReply
                  ? Icons.videocam_rounded
                  : Icons.view_in_ar_rounded,
              size: 18,
            ),
            label: Text(_showingAvatarReply ? 'Cámara' : 'Muñeco 3D'),
          ),
        ],
      ),
      body: SafeArea(
        child: Column(
          children: [
            // Top stage: Live Camera (LSC -> ES) OR 3D Avatar Reply (Voice/Text -> LSC)
            Padding(
              padding: const EdgeInsets.fromLTRB(12, 6, 12, 6),
              child: SizedBox(
                height: 235,
                child: _showingAvatarReply && _activeReplyClip != null
                    ? HumanoidAvatar3D(
                        key: ValueKey(_activeReplyClip!.label),
                        clips: [_activeReplyClip!],
                        height: 235,
                      )
                    : ClipRRect(
                        borderRadius: BorderRadius.circular(20),
                        child: Stack(
                          fit: StackFit.expand,
                          children: [
                            if (widget.cameraPermissionGranted &&
                                defaultTargetPlatform == TargetPlatform.android)
                              const AndroidView(
                                viewType: 'com.signia/camera_preview',
                                creationParamsCodec: StandardMessageCodec(),
                              )
                            else
                              Container(
                                color: scheme.surfaceContainerHighest,
                                alignment: Alignment.center,
                                child: const Text(
                                  'Cámara LSC lista en dispositivo Android',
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
                                ),
                              ),
                            ),
                            if (livePreviewText.isNotEmpty)
                              Positioned(
                                bottom: 10,
                                left: 10,
                                right: 10,
                                child: Container(
                                  padding: const EdgeInsets.symmetric(
                                    horizontal: 12,
                                    vertical: 8,
                                  ),
                                  decoration: BoxDecoration(
                                    color: Colors.black.withValues(alpha: 0.72),
                                    borderRadius: BorderRadius.circular(14),
                                  ),
                                  child: Row(
                                    children: [
                                      Expanded(
                                        child: Text(
                                          livePreviewText,
                                          style: const TextStyle(
                                            color: Colors.white,
                                            fontWeight: FontWeight.w700,
                                          ),
                                        ),
                                      ),
                                      IconButton(
                                        visualDensity: VisualDensity.compact,
                                        tooltip: 'Borrar última seña',
                                        icon: const Icon(
                                            Icons.backspace_outlined,
                                            color: Colors.white70,
                                            size: 18),
                                        onPressed: () {
                                          setState(() {
                                            if (_liveGlosses.isNotEmpty) {
                                              _liveGlosses.removeLast();
                                            }
                                            if (_liveGlosses.isEmpty) {
                                              _rnmDetector.reset();
                                            }
                                          });
                                        },
                                      ),
                                      IconButton(
                                        visualDensity: VisualDensity.compact,
                                        tooltip: 'Enviar frase',
                                        icon: const Icon(Icons.send_rounded,
                                            color: Colors.white, size: 18),
                                        onPressed: () {
                                          setState(() => _commitSignerMessage(
                                              _rnmDetector.currentCue));
                                        },
                                      ),
                                    ],
                                  ),
                                ),
                              ),
                          ],
                        ),
                      ),
              ),
            ),

            // Shared dialogue chat thread
            Expanded(
              child: _messages.isEmpty
                  ? Center(
                      child: Padding(
                        padding: const EdgeInsets.all(24),
                        child: Text(
                          'Seña frente a la cámara o habla/escribe abajo para que el Muñeco 3D responda en LSC.',
                          textAlign: TextAlign.center,
                          style: Theme.of(context)
                              .textTheme
                              .bodyMedium
                              ?.copyWith(color: scheme.onSurfaceVariant),
                        ),
                      ),
                    )
                  : ListView.builder(
                      reverse: true,
                      padding: const EdgeInsets.symmetric(
                        horizontal: 12,
                        vertical: 6,
                      ),
                      itemCount: _messages.length,
                      itemBuilder: (ctx, i) {
                        final msg = _messages[i];
                        final align = msg.fromSigner
                            ? Alignment.centerLeft
                            : Alignment.centerRight;
                        final bg = msg.fromSigner
                            ? scheme.primaryContainer
                            : scheme.secondaryContainer;
                        return Align(
                          alignment: align,
                          child: Container(
                            margin: const EdgeInsets.symmetric(vertical: 4),
                            padding: const EdgeInsets.symmetric(
                              horizontal: 14,
                              vertical: 10,
                            ),
                            constraints: BoxConstraints(
                              maxWidth:
                                  MediaQuery.of(context).size.width * 0.78,
                            ),
                            decoration: BoxDecoration(
                              color: bg,
                              borderRadius: BorderRadius.circular(16),
                            ),
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Text(
                                  msg.fromSigner ? 'LSC → Español' : 'Oyente → LSC 3D',
                                  style: Theme.of(context)
                                      .textTheme
                                      .labelSmall
                                      ?.copyWith(fontWeight: FontWeight.w700),
                                ),
                                const SizedBox(height: 2),
                                Text(
                                  msg.text,
                                  style: Theme.of(context).textTheme.bodyLarge,
                                ),
                                if (msg.avatarClip != null) ...[
                                  const SizedBox(height: 4),
                                  InkWell(
                                    onTap: () {
                                      setState(() {
                                        _activeReplyClip = msg.avatarClip;
                                        _showingAvatarReply = true;
                                      });
                                    },
                                    child: Row(
                                      mainAxisSize: MainAxisSize.min,
                                      children: [
                                        Icon(Icons.play_circle_outline_rounded,
                                            size: 16, color: scheme.primary),
                                        const SizedBox(width: 4),
                                        Text(
                                          'Ver en Muñeco 3D',
                                          style: TextStyle(
                                            fontSize: 12,
                                            fontWeight: FontWeight.w700,
                                            color: scheme.primary,
                                          ),
                                        ),
                                      ],
                                    ),
                                  ),
                                ],
                              ],
                            ),
                          ),
                        );
                      },
                    ),
            ),

            // Hearing person reply bar: Microphone + Text input
            Container(
              padding: const EdgeInsets.fromLTRB(12, 8, 12, 10),
              decoration: BoxDecoration(
                color: scheme.surfaceContainerLow,
                border: Border(
                  top: BorderSide(
                    color: scheme.outlineVariant.withValues(alpha: 0.5),
                  ),
                ),
              ),
              child: Row(
                children: [
                  IconButton.filled(
                    tooltip: _isListeningVoice
                        ? 'Detener micrófono'
                        : 'Hablar para responder en LSC 3D',
                    style: IconButton.styleFrom(
                      backgroundColor:
                          _isListeningVoice ? scheme.error : scheme.primary,
                    ),
                    onPressed: _listenVoiceAndReply,
                    icon: Icon(
                      _isListeningVoice ? Icons.mic_off_rounded : Icons.mic_rounded,
                      color: Colors.white,
                    ),
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: TextField(
                      controller: _replyCtrl,
                      decoration: InputDecoration(
                        hintText: _isListeningVoice
                            ? 'Escuchando voz...'
                            : 'Escribe respuesta en español...',
                        isDense: true,
                        filled: true,
                        border: OutlineInputBorder(
                          borderRadius: BorderRadius.circular(20),
                          borderSide: BorderSide.none,
                        ),
                      ),
                      onSubmitted: _sendHearingReply,
                    ),
                  ),
                  const SizedBox(width: 6),
                  IconButton.filledTonal(
                    tooltip: 'Enviar al Muñeco 3D',
                    onPressed: () => _sendHearingReply(_replyCtrl.text),
                    icon: const Icon(Icons.send_rounded),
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
