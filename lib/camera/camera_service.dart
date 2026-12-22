import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import 'hand_identity_tracker.dart';
import 'holistic_frame.dart';

/// Flutter bridge for Android CameraX + MediaPipe HolisticLandmarker.
class CameraService {
  static const MethodChannel _cameraChannel = MethodChannel('com.signia/camera');
  static const EventChannel _holisticChannel =
      EventChannel('com.signia/holistic_stream');

  Stream<HolisticFrame>? _frameStream;
  final HandIdentityTracker _handTracker = HandIdentityTracker();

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
    if (kIsWeb || defaultTargetPlatform != TargetPlatform.android) {
      return const Stream<HolisticFrame>.empty();
    }
    _frameStream ??= _holisticChannel
        .receiveBroadcastStream()
        .where((event) => event is Map)
        .map((event) => HolisticFrame.fromPlatformMap(event as Map))
        .map(_handTracker.update)
        .asBroadcastStream();
    return _frameStream!;
  }
}
