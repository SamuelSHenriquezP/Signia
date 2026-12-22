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

/// Protected data-collection studio for recording clean, strictly separated
/// training (`refs`) vs evaluation (`test`) holistic LSC clips in JSONL format,
/// tagged with real-world smartphone conditions (close-up, far, 1-hand holding
/// phone, low light, etc.) and 1-tap export to Android `Downloads/Signia/`.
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
  static const MethodChannel _cameraChannel = MethodChannel('com.signia/camera');

  final _participantCtrl = TextEditingController(text: 'P01');
  final _customLabelCtrl = TextEditingController();
  String _selectedLabel = 'Hola';
  String _split = 'train_refs'; // 'train_refs' | 'test_eval'
  String _distanceTag = 'cerca'; // 'cerca' | 'normal' | 'lejos'
  final Set<String> _conditionTags = {'una_mano_telefono'};
  bool _consentAccepted = true;
  bool _isRecording = false;
  int _trainClips = 0;
  int _testClips = 0;
  String? _lastExportInfo;

  final List<HolisticFrame> _buffer = [];
  HolisticFrame? _latestFrame;
  StreamSubscription<HolisticFrame>? _sub;

  @override
  void initState() {
    super.initState();
    final signs = widget.vocabulary.entries.map((e) => e.name).toList();
    if (signs.contains('Hola')) {
      _selectedLabel = 'Hola';
    } else if (signs.isNotEmpty) {
      _selectedLabel = signs.length > 1 ? signs[1] : signs.first;
    }
    widget.cameraService.setCaptureFullFace(false);
    if (defaultTargetPlatform == TargetPlatform.android) {
      _sub = widget.cameraService.holisticFrames.listen((frame) {
        if (!mounted) return;
        if (_isRecording) {
          _buffer.add(frame);
        }
        setState(() => _latestFrame = frame);
      }, onError: (Object error) {
        if (mounted) {
          ScaffoldMessenger.of(context).showSnackBar(
            const SnackBar(
                content: Text('Se interrumpió el seguimiento de manos')),
          );
        }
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

  String get _participantId {
    final raw = _participantCtrl.text.trim();
    return raw.isEmpty ? 'P01' : raw.replaceAll(RegExp(r'[^A-Za-z0-9_-]'), '');
  }

  Future<File> _jsonlFileForSplit(String split) async {
    final dir = await getApplicationDocumentsDirectory();
    return File('${dir.path}/signia_${split}_$_participantId.jsonl');
  }

  Future<void> _toggleRecording() async {
    if (!_consentAccepted) return;

    if (!_isRecording) {
      _buffer.clear();
      setState(() => _isRecording = true);
      return;
    }

    setState(() => _isRecording = false);
    if (_buffer.length < 6) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text('Grabación muy corta (<6 cuadros), intenta de nuevo.'),
          ),
        );
      }
      return;
    }

    final pid = _participantId;
    final file = await _jsonlFileForSplit(_split);
    final recordedAtIso = DateTime.now().toIso8601String();
    final firstTs = _buffer.first.timestampMs;
    final lastTs = _buffer.last.timestampMs;
    final clipId = _fnv1aHex(
      '$pid|$_split|$_activeLabel|$recordedAtIso|${_buffer.length}|$firstTs|$lastTs',
    );

    final record = {
      'clip_id': clipId,
      'participant_id': pid,
      'split': _split,
      'distance': _distanceTag,
      'conditions': _conditionTags.toList()..sort(),
      'consent': _consentAccepted,
      'label': _activeLabel,
      'recorded_at_iso': recordedAtIso,
      'frame_count': _buffer.length,
      'frames': _buffer.map((f) => f.toJson(includeFullFace: false)).toList(),
    };
    await file.writeAsString('${jsonEncode(record)}\n', mode: FileMode.append);

    if (mounted) {
      setState(() {
        if (_split == 'train_refs') {
          _trainClips++;
        } else {
          _testClips++;
        }
      });
      final splitLabel = _split == 'train_refs' ? 'Entrenamiento' : 'Prueba';
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(
            'Guardado en $splitLabel: «$_activeLabel» (${_buffer.length} cuadros · $_distanceTag)',
          ),
        ),
      );
    }
  }

  Future<void> _exportToDownloads() async {
    final exported = <String>[];
    for (final sp in const ['train_refs', 'test_eval']) {
      final f = await _jsonlFileForSplit(sp);
      if (!await f.exists()) continue;
      final stamp = DateTime.now()
          .toIso8601String()
          .substring(0, 16)
          .replaceAll(':', '-');
      final outName = 'signia_${sp}_${_participantId}_$stamp.jsonl';
      if (defaultTargetPlatform == TargetPlatform.android) {
        final loc = await _cameraChannel.invokeMethod<String>(
          'exportFileToDownloads',
          {'sourcePath': f.path, 'fileName': outName},
        );
        if (loc != null) exported.add(loc);
      } else {
        exported.add(f.path);
      }
    }

    if (!mounted) return;
    if (exported.isEmpty) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Aún no hay clips grabados para exportar.')),
      );
      return;
    }
    setState(() => _lastExportInfo = exported.join('\n'));
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text('Exportado en Descargas/Signia (${exported.length} archivo(s))'),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final labels = widget.vocabulary.entries.map((e) => e.name).toList();

    return Scaffold(
      appBar: AppBar(
        title: const Text('Modo Captura (Entrenar / Prueba)'),
        actions: [
          IconButton(
            tooltip: 'Exportar a Descargas/Signia',
            onPressed: _exportToDownloads,
            icon: const Icon(Icons.download_rounded),
          ),
        ],
      ),
      body: ListView(
        padding: const EdgeInsets.fromLTRB(16, 8, 16, 28),
        children: [
          AspectRatio(
            aspectRatio: 3 / 4,
            child: ClipRRect(
              borderRadius: BorderRadius.circular(20),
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
                  if (_isRecording)
                    Positioned(
                      top: 12,
                      left: 12,
                      child: Container(
                        padding: const EdgeInsets.symmetric(
                            horizontal: 10, vertical: 5),
                        decoration: BoxDecoration(
                          color: Colors.redAccent.withValues(alpha: 0.88),
                          borderRadius: BorderRadius.circular(14),
                        ),
                        child: Text(
                          'REC · ${_buffer.length} cuadros',
                          style: const TextStyle(
                            color: Colors.white,
                            fontWeight: FontWeight.w800,
                            fontSize: 12,
                          ),
                        ),
                      ),
                    ),
                ],
              ),
            ),
          ),
          const SizedBox(height: 14),

          // Strict Train (refs) vs Test (eval) separation
          SegmentedButton<String>(
            segments: [
              ButtonSegment(
                value: 'train_refs',
                icon: const Icon(Icons.model_training_rounded, size: 18),
                label: Text('Entrenar ($_trainClips)'),
              ),
              ButtonSegment(
                value: 'test_eval',
                icon: const Icon(Icons.fact_check_rounded, size: 18),
                label: Text('Prueba ($_testClips)'),
              ),
            ],
            selected: {_split},
            onSelectionChanged: (s) => setState(() => _split = s.first),
          ),
          const SizedBox(height: 12),

          // Real-world condition tags (close/normal/far + holding phone / 1 hand / low light)
          Text(
            'Distancia y condiciones reales',
            style: Theme.of(context)
                .textTheme
                .labelLarge
                ?.copyWith(fontWeight: FontWeight.w700),
          ),
          const SizedBox(height: 6),
          Wrap(
            spacing: 8,
            runSpacing: 6,
            children: [
              for (final d in const [
                ('cerca', 'De cerca'),
                ('normal', 'Normal'),
                ('lejos', 'De lejos'),
              ])
                ChoiceChip(
                  label: Text(d.$2),
                  selected: _distanceTag == d.$1,
                  onSelected: (_) => setState(() => _distanceTag = d.$1),
                ),
              for (final c in const [
                ('una_mano_telefono', 'Agarrando tel. (1 mano)'),
                ('dos_manos', 'Dos manos'),
                ('mano_izq', 'Mano izq.'),
                ('poca_luz', 'Poca luz'),
              ])
                FilterChip(
                  label: Text(c.$2),
                  selected: _conditionTags.contains(c.$1),
                  onSelected: (v) {
                    setState(() {
                      if (v) {
                        _conditionTags.add(c.$1);
                      } else {
                        _conditionTags.remove(c.$1);
                      }
                    });
                  },
                ),
            ],
          ),
          const SizedBox(height: 14),

          Row(
            children: [
              Expanded(
                flex: 1,
                child: TextField(
                  controller: _participantCtrl,
                  decoration: InputDecoration(
                    labelText: 'ID',
                    filled: true,
                    fillColor:
                        scheme.surfaceContainerHighest.withValues(alpha: 0.45),
                    border: OutlineInputBorder(
                      borderRadius: BorderRadius.circular(14),
                      borderSide: BorderSide.none,
                    ),
                    isDense: true,
                  ),
                ),
              ),
              const SizedBox(width: 10),
              Expanded(
                flex: 3,
                child: DropdownButtonFormField<String>(
                  initialValue: labels.contains(_selectedLabel)
                      ? _selectedLabel
                      : labels.first,
                  decoration: InputDecoration(
                    labelText: 'Seña LSC (incluye NINGUNA)',
                    filled: true,
                    fillColor:
                        scheme.surfaceContainerHighest.withValues(alpha: 0.45),
                    border: OutlineInputBorder(
                      borderRadius: BorderRadius.circular(14),
                      borderSide: BorderSide.none,
                    ),
                    isDense: true,
                  ),
                  items: labels
                      .map((l) => DropdownMenuItem(value: l, child: Text(l)))
                      .toList(),
                  onChanged: (v) {
                    if (v != null) setState(() => _selectedLabel = v);
                  },
                ),
              ),
            ],
          ),
          const SizedBox(height: 10),
          TextField(
            controller: _customLabelCtrl,
            decoration: InputDecoration(
              labelText: 'O nueva etiqueta personalizada (opcional)',
              hintText: 'Ej. Agua, Médico, Baño...',
              filled: true,
              fillColor: scheme.surfaceContainerHighest.withValues(alpha: 0.45),
              border: OutlineInputBorder(
                borderRadius: BorderRadius.circular(14),
                borderSide: BorderSide.none,
              ),
              isDense: true,
            ),
            onChanged: (_) => setState(() {}),
          ),
          const SizedBox(height: 14),

          FilledButton.icon(
            onPressed: _consentAccepted ? _toggleRecording : null,
            style: FilledButton.styleFrom(
              backgroundColor: _isRecording ? scheme.error : scheme.primary,
              padding: const EdgeInsets.symmetric(vertical: 16),
            ),
            icon: Icon(
              _isRecording
                  ? Icons.stop_circle_rounded
                  : Icons.fiber_manual_record_rounded,
            ),
            label: Text(
              _isRecording
                  ? 'Detener y guardar (${_buffer.length} cuadros)'
                  : 'Grabar «$_activeLabel» (${_split == 'train_refs' ? 'Entrenar' : 'Prueba'})',
            ),
          ),
          const SizedBox(height: 10),

          FilledButton.tonalIcon(
            onPressed: _exportToDownloads,
            style: FilledButton.styleFrom(
              padding: const EdgeInsets.symmetric(vertical: 14),
            ),
            icon: const Icon(Icons.download_rounded),
            label: const Text('Exportar archivos a Descargas/Signia'),
          ),

          if (_lastExportInfo != null) ...[
            const SizedBox(height: 12),
            Card(
              child: Padding(
                padding: const EdgeInsets.all(12),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      'Listos para pasar al PC:',
                      style: Theme.of(context)
                          .textTheme
                          .labelLarge
                          ?.copyWith(fontWeight: FontWeight.w700),
                    ),
                    const SizedBox(height: 4),
                    Text(
                      _lastExportInfo!,
                      style: Theme.of(context).textTheme.bodySmall,
                    ),
                  ],
                ),
              ),
            ),
          ],
          const SizedBox(height: 8),
          CheckboxListTile(
            value: _consentAccepted,
            onChanged: (v) => setState(() => _consentAccepted = v ?? false),
            contentPadding: EdgeInsets.zero,
            dense: true,
            title: const Text(
              'Autorizo guardar puntos holísticos (sin video) para entrenamiento.',
              style: TextStyle(fontSize: 12),
            ),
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
