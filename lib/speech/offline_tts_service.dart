import 'package:flutter/services.dart';

/// Offline-first Android native Text-to-Speech controller (`es-CO` -> `es-ES` -> `es`).
class OfflineTtsService {
  static const MethodChannel _channel = MethodChannel('com.signia/tts');

  bool _isMuted = false;
  bool get isMuted => _isMuted;

  void setMuted(bool muted) {
    _isMuted = muted;
    if (muted) {
      stop();
    }
  }

  Future<bool> speak(String text, {bool flush = true, bool ignoreMute = false}) async {
    if (_isMuted && !ignoreMute) return false;
    final cleaned = text.trim();
    if (cleaned.isEmpty) return false;
    try {
      final ok = await _channel.invokeMethod<bool>('speak', {
        'text': cleaned,
        'flush': flush,
      });
      return ok ?? false;
    } on MissingPluginException {
      return false;
    }
  }

  Future<void> stop() async {
    try {
      await _channel.invokeMethod<bool>('stop');
    } on MissingPluginException {
      // No-op in host unit tests.
    }
  }

  Future<void> setSpeechRate(double rate) async {
    try {
      await _channel.invokeMethod<bool>('setSpeechRate', {'rate': rate});
    } on MissingPluginException {
      // No-op in host unit tests.
    }
  }

  Future<Map<String, dynamic>> getStatus() async {
    try {
      final res = await _channel.invokeMapMethod<String, dynamic>('getStatus');
      return res ?? const {'ready': false, 'locale': 'es-CO'};
    } on MissingPluginException {
      return const {'ready': false, 'locale': 'es-CO'};
    }
  }

  Future<bool> openTtsSettings() async {
    try {
      final ok = await _channel.invokeMethod<bool>('openTtsSettings');
      return ok ?? false;
    } on MissingPluginException {
      return false;
    }
  }
}
