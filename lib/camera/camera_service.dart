import 'dart:async';

import 'package:flutter/services.dart';

import 'holistic_frame.dart';

/// Flutter bridge for Android CameraX + MediaPipe HolisticLandmarker liveStream.
class CameraService {
  static const MethodChannel _cameraChannel = MethodChannel('com.signia/camera');
  static const EventChannel _holisticChannel =
      EventChannel('com.signia/holistic_stream');

  Stream<HolisticFrame>? _frameStream;

  Future<bool> hasCameraPermission() async {
    final granted =
        await _cameraChannel.invokeMethod<bool>('hasCameraPermission');
    return granted ?? false;
  }

  Future<bool> requestCameraPermission() async {
    final granted =
        await _cameraChannel.invokeMethod<bool>('requestCameraPermission');
    return granted ?? false;
  }

  Future<void> startCamera({bool isFrontCamera = true}) async {
    await _cameraChannel.invokeMethod<bool>('startCamera', {
      'isFrontCamera': isFrontCamera,
    });
  }

  Future<void> stopCamera() async {
    await _cameraChannel.invokeMethod<bool>('stopCamera');
  }

  Future<void> switchCamera() async {
    await _cameraChannel.invokeMethod<bool>('switchCamera');
  }

  Future<void> setCaptureFullFace(bool enabled) async {
    await _cameraChannel.invokeMethod<bool>('setCaptureFullFace', {
      'enabled': enabled,
    });
  }

  Stream<HolisticFrame> get holisticFrames {
    _frameStream ??= _holisticChannel
        .receiveBroadcastStream()
        .handleError((_) {})
        .where((event) => event is Map)
        .map((event) => HolisticFrame.fromPlatformMap(event as Map));
    return _frameStream!;
  }
}
