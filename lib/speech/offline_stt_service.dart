import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

/// Flutter bridge to Android native Speech-to-Text (`com.signia/stt`),
/// preferring offline `es-CO` for Hearing -> Deaf 3D Avatar conversation mode.
class OfflineSttService {
  static const MethodChannel _channel = MethodChannel('com.signia/stt');

  Future<bool> hasAudioPermission() async {
    if (defaultTargetPlatform != TargetPlatform.android) return false;
    final res = await _channel.invokeMethod<bool>('hasAudioPermission');
    return res ?? false;
  }

  Future<bool> requestAudioPermission() async {
    if (defaultTargetPlatform != TargetPlatform.android) return false;
    final res = await _channel.invokeMethod<bool>('requestAudioPermission');
    return res ?? false;
  }

  Future<String?> listenOnce() async {
    if (defaultTargetPlatform != TargetPlatform.android) return null;
    final res = await _channel.invokeMethod<String>('startListening');
    return res;
  }

  Future<void> stop() async {
    if (defaultTargetPlatform != TargetPlatform.android) return;
    await _channel.invokeMethod<bool>('stopListening');
  }
}
