import 'dart:async';
import 'dart:typed_data';

import 'package:flutter/material.dart';

import '../camera/camera_service.dart';
import '../camera/holistic_frame.dart';
import '../features/holistic_feature_extractor.dart';
import '../ml/prototype_store.dart';
import '../ml/sign_vocabulary.dart';

/// On-device Few-Shot calibration & custom-sign teaching screen (100% offline).
///
/// Users record 2–3 natural repetitions of any sign that wasn't triggering well
/// (or a brand-new sign not in LSC50) and the app activates it immediately.
class PersonalCalibrationScreen extends StatefulWidget {
  final CameraService cameraService;
  final SignVocabulary vocabulary;
  final PrototypeStore prototypeStore;

  const PersonalCalibrationScreen({
    super.key,
    required this.cameraService,
    required this.vocabulary,
    required this.prototypeStore,
  });

  @override
  State<PersonalCalibrationScreen> createState() =>
      _PersonalCalibrationScreenState();
}

class _PersonalCalibrationScreenState extends State<PersonalCalibrationScreen> {
  final _customCtrl = TextEditingController();
  late final HolisticFeatureExtractor _extractor;
  String _selectedSign = 'Gracias';
  bool _isRecording = false;
  final List<Float32List> _recordedFeatures = [];
  StreamSubscription<HolisticFrame>? _sub;

  @override
  void initState() {
    super.initState();
    _extractor = HolisticFeatureExtractor(
      useFaceFeatures: widget.vocabulary.useFaceFeatures,
    );
    final signs = widget.vocabulary.signEntries;
    if (signs.isNotEmpty) {
      _selectedSign = signs.first.name;
    }
    _sub = widget.cameraService.holisticFrames.listen((frame) {
      if (!_isRecording) return;
      if (!frame.hasAnyHand) return;
      _recordedFeatures.add(_extractor.extract(frame));
      if (mounted && _recordedFeatures.length % 2 == 0) {
        setState(() {});
      }
      // Auto-finish after 48 active frames (~2 seconds) for effortless recording
      if (_recordedFeatures.length >= 48) {
        _finishRecording();
      }
    });
  }

  @override
  void dispose() {
    _sub?.cancel();
    _customCtrl.dispose();
    super.dispose();
  }

  String get _targetLabel {
    final custom = _customCtrl.text.trim();
    return custom.isNotEmpty ? custom : _selectedSign;
  }

  void _startRecording() {
    _extractor.reset();
    _recordedFeatures.clear();
    setState(() => _isRecording = true);
  }

  Future<void> _finishRecording() async {
    if (!_isRecording) return;
    setState(() => _isRecording = false);

    if (_recordedFeatures.length < 8) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text('Muestra muy corta: haz la seña completa frente a la cámara.'),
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
    widget.prototypeStore.addExample(label, emb);
    await widget.prototypeStore.saveToDisk();

    if (mounted) {
      setState(() {});
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(
            'Prototipo guardado para «$label» (${_recordedFeatures.length} cuadros). ¡Ya está activo!',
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

    return Scaffold(
      appBar: AppBar(
        title: const Text('Calibrar / Enseñar Seña'),
      ),
      body: ListView(
        padding: const EdgeInsets.all(20),
        children: [
          Card(
            elevation: 0,
            color: scheme.primaryContainer.withValues(alpha: 0.45),
            child: const Padding(
              padding: EdgeInsets.all(14),
              child: Text(
                'Si una seña no te la reconoce a la primera —o quieres enseñar una nueva— graba 2 o 3 repeticiones naturales aquí. Se adapta al instante en tu teléfono, 100% offline.',
              ),
            ),
          ),
          const SizedBox(height: 16),
          DropdownButtonFormField<String>(
            initialValue: signNames.contains(_selectedSign)
                ? _selectedSign
                : signNames.first,
            decoration: const InputDecoration(
              labelText: 'Mejorar seña existente de LSC50',
              border: OutlineInputBorder(),
            ),
            items: signNames
                .map((s) => DropdownMenuItem(value: s, child: Text(s)))
                .toList(),
            onChanged: (v) {
              if (v != null) setState(() => _selectedSign = v);
            },
          ),
          const SizedBox(height: 12),
          TextField(
            controller: _customCtrl,
            decoration: const InputDecoration(
              labelText: 'O enseña una seña nueva (opcional)',
              hintText: 'Ej.: Ayuda, Agua, Médico, Baño...',
              border: OutlineInputBorder(),
            ),
            onChanged: (_) => setState(() {}),
          ),
          const SizedBox(height: 16),
          FilledButton.icon(
            onPressed: _isRecording ? _finishRecording : _startRecording,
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
                  ? 'Detener y guardar (${_recordedFeatures.length}/48 cuadros)'
                  : 'Grabar repetición de «$_targetLabel»',
            ),
          ),
          const SizedBox(height: 24),
          Text(
            'Señas calibradas en este teléfono (${saved.length})',
            style: Theme.of(context)
                .textTheme
                .titleMedium
                ?.copyWith(fontWeight: FontWeight.bold),
          ),
          const SizedBox(height: 8),
          if (saved.isEmpty)
            const Text(
              'Aún no has calibrado ninguna seña personalizada.',
            )
          else
            for (final proto in saved)
              Card(
                elevation: 0,
                color: scheme.surfaceContainerLow,
                child: ListTile(
                  leading: const Icon(Icons.auto_fix_high_rounded),
                  title: Text(proto.label),
                  subtitle: Text('${proto.sampleCount} repeticiones guardadas'),
                  trailing: IconButton(
                    tooltip: 'Eliminar prototipo',
                    icon: const Icon(Icons.delete_outline_rounded),
                    onPressed: () async {
                      widget.prototypeStore.removeLabel(proto.label);
                      await widget.prototypeStore.saveToDisk();
                      if (mounted) setState(() {});
                    },
                  ),
                ),
              ),
        ],
      ),
    );
  }
}
