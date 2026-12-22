import 'dart:typed_data';

import 'package:flutter/services.dart';

/// Inference output from the on-device neural network.
///
/// Designed modularly so a future continuous-sentence phase can also return
/// frame-level CTC logits alongside isolated-sign probabilities.
class InferenceResult {
  final List<double> probabilities;
  final double latencyMs;

  const InferenceResult({required this.probabilities, required this.latencyMs});
}

/// Abstract ML backend decoupling the recognition pipeline from the native runtime.
abstract class SignInferenceBackend {
  bool get isLoaded;

  Future<void> load({String assetPath});

  Future<InferenceResult> predict(
    Float32List flatInput, {
    required int seqLen,
    required int featDim,
  });

  Future<void> close();
}

/// Android native TFLite/LiteRT backend accelerated via XNNPACK.
class AndroidTfliteBackend implements SignInferenceBackend {
  static const MethodChannel _channel = MethodChannel('com.signia/tflite');

  bool _loaded = false;
  int? _numClasses;

  @override
  bool get isLoaded => _loaded;

  int? get numClasses => _numClasses;

  @override
  Future<void> load({
    String assetPath = 'flutter_assets/assets/ml/model.tflite',
  }) async {
    _loaded = false;
    final res = await _channel.invokeMapMethod<String, dynamic>('loadModel', {
      'assetPath': assetPath,
    });
    _numClasses = res?['numClasses'] as int?;
    if (res?['loaded'] != true || (_numClasses ?? 0) < 2) {
      throw StateError('No se pudo cargar el modelo de señas');
    }
    _loaded = true;
  }

  @override
  Future<InferenceResult> predict(
    Float32List flatInput, {
    required int seqLen,
    required int featDim,
  }) async {
    if (!_loaded || flatInput.length != seqLen * featDim) {
      throw StateError(
        'El modelo no está listo o la secuencia está incompleta',
      );
    }
    final rawBytes = flatInput.buffer.asUint8List(
      flatInput.offsetInBytes,
      flatInput.lengthInBytes,
    );
    final res = await _channel
        .invokeMapMethod<String, dynamic>('predict', {
          'inputBytes': rawBytes,
          'seqLen': seqLen,
          'featDim': featDim,
        })
        .timeout(const Duration(seconds: 3));
    final rawProbs = (res?['probabilities'] as List<dynamic>? ?? const []);
    const eps = 1e-4;
    if (rawProbs.length != _numClasses) {
      throw StateError('El modelo no devolvió una predicción válida');
    }
    final probs = List<double>.filled(rawProbs.length, 0.0, growable: false);
    bool hasPositive = false;
    for (int i = 0; i < rawProbs.length; i++) {
      final p = (rawProbs[i] as num).toDouble();
      if (!p.isFinite || p < -eps || p > 1.0 + eps) {
        throw StateError('El modelo no devolvió una predicción válida');
      }
      final clamped = p.clamp(0.0, 1.0);
      probs[i] = clamped;
      if (clamped > 0) hasPositive = true;
    }
    if (!hasPositive) {
      throw StateError('El modelo no devolvió una predicción válida');
    }
    final latency = (res?['latencyMs'] as num?)?.toDouble() ?? 0.0;
    return InferenceResult(probabilities: probs, latencyMs: latency);
  }

  @override
  Future<void> close() async {
    _loaded = false;
    await _channel.invokeMethod<bool>('close');
  }
}
