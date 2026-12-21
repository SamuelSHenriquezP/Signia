import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:path_provider/path_provider.dart';

import '../camera/camera_service.dart';
import '../camera/holistic_frame.dart';
import '../ml/sign_vocabulary.dart';
import 'holistic_overlay_painter.dart';

/// Protected developer/data-collection screen to record multi-participant
/// full holistic sequences (pose 33 + full face 468 + hands 21) into JSONL.
class CaptureScreen extends StatefulWidget {
  final CameraService cameraService;
  final SignVocabulary vocabulary;

  const CaptureScreen({
    super.key,
    required this.cameraService,
    required this.vocabulary,
  });

  @override
  State<CaptureScreen> createState() => _CaptureScreenState();
}

class _CaptureScreenState extends State<CaptureScreen> {
  final _participantCtrl = TextEditingController(text: 'P01');
  final _customLabelCtrl = TextEditingController();
  String _selectedLabel = 'Buenos días';
  bool _consentAccepted = false;
  bool _isRecording = false;
  int _savedClips = 0;
  String? _lastSavedPath;

  final List<HolisticFrame> _buffer = [];
  HolisticFrame? _latestFrame;
  StreamSubscription<HolisticFrame>? _sub;

  @override
  void initState() {
    super.initState();
    final signs = widget.vocabulary.entries.map((e) => e.name).toList();
    if (signs.isNotEmpty) {
      _selectedLabel = signs.length > 1 ? signs[1] : signs.first;
    }
    widget.cameraService.setCaptureFullFace(true);
    if (defaultTargetPlatform == TargetPlatform.android) {
      _sub = widget.cameraService.holisticFrames.listen((frame) {
        if (!mounted) return;
        if (_isRecording) {
          _buffer.add(frame);
        }
        setState(() => _latestFrame = frame);
      });
    }
  }

  @override
  void dispose() {
    _sub?.cancel();
    widget.cameraService.setCaptureFullFace(false);
    _participantCtrl.dispose();
    _customLabelCtrl.dispose();
    super.dispose();
  }

  String get _activeLabel {
    final custom = _customLabelCtrl.text.trim();
    return custom.isNotEmpty ? custom : _selectedLabel;
  }

  Future<void> _toggleRecording() async {
    if (!_consentAccepted) return;

    if (!_isRecording) {
      _buffer.clear();
      setState(() => _isRecording = true);
      return;
    }

    setState(() => _isRecording = false);
    if (_buffer.isEmpty) return;

    final pid = _participantCtrl.text.trim().isEmpty
        ? 'P01'
        : _participantCtrl.text.trim();
    final dir = await getApplicationDocumentsDirectory();
    final file = File('${dir.path}/signia_captures_$pid.jsonl');
    final recordedAtIso = DateTime.now().toIso8601String();
    final firstTs = _buffer.first.timestampMs;
    final lastTs = _buffer.last.timestampMs;
    final clipId = _fnv1aHex('$pid|$_activeLabel|$recordedAtIso|${_buffer.length}|$firstTs|$lastTs');

    final record = {
      'clip_id': clipId,
      'participant_id': pid,
      'consent': _consentAccepted,
      'label': _activeLabel,
      'recorded_at_iso': recordedAtIso,
      'frame_count': _buffer.length,
      'frames': _buffer.map((f) => f.toJson(includeFullFace: true)).toList(),
    };
    await file.writeAsString('${jsonEncode(record)}\n', mode: FileMode.append);

    if (mounted) {
      setState(() {
        _savedClips++;
        _lastSavedPath = file.path;
      });
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(
            'Clip guardado (${_buffer.length} cuadros) para «$_activeLabel»',
          ),
        ),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final labels = widget.vocabulary.entries.map((e) => e.name).toList();

    return Scaffold(
      appBar: AppBar(
        title: const Text('Modo Captura Holística (JSONL)'),
      ),
      body: ListView(
        padding: const EdgeInsets.all(20),
        children: [
          AspectRatio(
            aspectRatio: 4 / 3,
            child: ClipRRect(
              borderRadius: BorderRadius.circular(18),
              child: Stack(
                fit: StackFit.expand,
                children: [
                  if (defaultTargetPlatform == TargetPlatform.android)
                    const AndroidView(
                      viewType: 'com.signia/camera_preview',
                      creationParamsCodec: StandardMessageCodec(),
                    )
                  else
                    Container(
                      color: scheme.surfaceContainerHighest,
                      alignment: Alignment.center,
                      child: const Text('Vista previa activa en Android'),
                    ),
                  IgnorePointer(
                    child: CustomPaint(
                      painter: HolisticOverlayPainter(
                        frame: _latestFrame,
                        layers: const OverlayLayerConfig(
                          showHands: true,
                          showBody: true,
                          showFace: true,
                          showMotionTrail: false,
                        ),
                      ),
                    ),
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: 14),
          Card(
            color: scheme.secondaryContainer.withValues(alpha: 0.45),
            elevation: 0,
            child: const Padding(
              padding: EdgeInsets.all(14),
              child: Text(
                'Graba ejemplos con cuerpo (33 pts), rostro completo (468 pts) y ambas manos (21 pts) en formato JSONL local para reentrenar y ampliar el vocabulario LSC.',
              ),
            ),
          ),
          const SizedBox(height: 16),
          TextField(
            controller: _participantCtrl,
            decoration: const InputDecoration(
              labelText: 'Código de participante (ej. P01, P02)',
              border: OutlineInputBorder(),
            ),
          ),
          const SizedBox(height: 14),
          DropdownButtonFormField<String>(
            initialValue: labels.contains(_selectedLabel) ? _selectedLabel : labels.first,
            decoration: const InputDecoration(
              labelText: 'Etiqueta existente (incluye NINGUNA)',
              border: OutlineInputBorder(),
            ),
            items: labels
                .map((l) => DropdownMenuItem(value: l, child: Text(l)))
                .toList(),
            onChanged: (v) {
              if (v != null) setState(() => _selectedLabel = v);
            },
          ),
          const SizedBox(height: 14),
          TextField(
            controller: _customLabelCtrl,
            decoration: const InputDecoration(
              labelText: 'O nueva etiqueta LSC (opcional)',
              hintText: 'Ej. Agua, Médico, Baño...',
              border: OutlineInputBorder(),
            ),
          ),
          const SizedBox(height: 12),
          CheckboxListTile(
            value: _consentAccepted,
            onChanged: (v) => setState(() => _consentAccepted = v ?? false),
            contentPadding: EdgeInsets.zero,
            title: const Text(
              'El participante autoriza guardar los puntos holísticos (sin video) para entrenamiento local.',
            ),
          ),
          const SizedBox(height: 16),
          FilledButton.icon(
            onPressed: _consentAccepted ? _toggleRecording : null,
            style: FilledButton.styleFrom(
              backgroundColor: _isRecording ? scheme.error : scheme.primary,
              padding: const EdgeInsets.symmetric(vertical: 16),
            ),
            icon: Icon(
              _isRecording ? Icons.stop_circle_rounded : Icons.fiber_manual_record_rounded,
            ),
            label: Text(
              _isRecording
                  ? 'Detener y guardar (${_buffer.length} cuadros)'
                  : 'Grabar ejemplo de «$_activeLabel»',
            ),
          ),
          const SizedBox(height: 18),
          if (_savedClips > 0)
            ListTile(
              leading: const Icon(Icons.check_circle_outline_rounded),
              title: Text('Clips guardados en esta sesión: $_savedClips'),
              subtitle: Text(_lastSavedPath ?? ''),
            ),
        ],
      ),
    );
  }

  static String _fnv1aHex(String sig) {
    int hash = 0x811c9dc5;
    for (int i = 0; i < sig.length; i++) {
      hash ^= sig.codeUnitAt(i);
      hash = (hash * 0x01000193) & 0xffffffff;
    }
    return hash.toRadixString(16).padLeft(8, '0');
  }
}
