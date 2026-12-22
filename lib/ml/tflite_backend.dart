import 'dart:typed_data';

import 'package:flutter/services.dart';

/// Inference output from the on-device neural network.
///
/// Designed modularly so a future continuous-sentence phase can also return
/// frame-level CTC logits alongside isolated-sign probabilities.
class InferenceResult {
  final List<double> probabilities;
  final double latencyMs;

  const InferenceResult({
    required this.probabilities,
    required this.latencyMs,
  });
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

  @override
  bool get isLoaded => _loaded;

  @override
  Future<void> load({
    String assetPath = 'flutter_assets/assets/ml/model.tflite',
  }) async {
    final res = await _channel.invokeMapMethod<String, dynamic>('loadModel', {
      'assetPath': assetPath,
    });
    _loaded = (res?['loaded'] as bool?) ?? false;
  }

  @override
  Future<InferenceResult> predict(
    Float32List flatInput, {
    required int seqLen,
    required int featDim,
  }) async {
    // Pass raw little-endian float32 bytes (Uint8List -> ByteArray on Android),
    // which is 100% universal and zero-copy across all Flutter/Android versions.
    final rawBytes = flatInput.buffer.asUint8List(
      flatInput.offsetInBytes,
      flatInput.lengthInBytes,
    );
    final res = await _channel.invokeMapMethod<String, dynamic>('predict', {
      'inputBytes': rawBytes,
      'seqLen': seqLen,
      'featDim': featDim,
    });
    final rawProbs = (res?['probabilities'] as List<dynamic>? ?? const []);
    final probs = rawProbs.map((e) => (e as num).toDouble()).toList(growable: false);
    final latency = (res?['latencyMs'] as num?)?.toDouble() ?? 0.0;
    return InferenceResult(probabilities: probs, latencyMs: latency);
  }

  @override
  Future<void> close() async {
    _loaded = false;
    await _channel.invokeMethod<bool>('close');
  }
}
