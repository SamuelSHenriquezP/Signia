import 'dart:typed_data';

/// A 3D normalized landmark point in upright image space.
class Landmark3D {
  final double x;
  final double y;
  final double z;

  const Landmark3D(this.x, this.y, this.z);

  static const zero = Landmark3D(0.0, 0.0, 0.0);

  Landmark3D operator +(Landmark3D other) =>
      Landmark3D(x + other.x, y + other.y, z + other.z);

  Landmark3D operator -(Landmark3D other) =>
      Landmark3D(x - other.x, y - other.y, z - other.z);

  Landmark3D operator *(double s) => Landmark3D(x * s, y * s, z * s);

  Landmark3D operator /(double s) => Landmark3D(x / s, y / s, z / s);

  List<double> toJson() => [x, y, z];

  factory Landmark3D.fromJson(List<dynamic> list) => Landmark3D(
        (list[0] as num).toDouble(),
        (list[1] as num).toDouble(),
        list.length > 2 ? (list[2] as num).toDouble() : 0.0,
      );
}

/// A 3D pose landmark with MediaPipe visibility and presence confidence.
class PoseLandmark extends Landmark3D {
  final double visibility;
  final double presence;

  const PoseLandmark(
    super.x,
    super.y,
    super.z, {
    this.visibility = 1.0,
    this.presence = 1.0,
  });

  @override
  List<double> toJson() => [x, y, z, visibility, presence];

  factory PoseLandmark.fromJson(List<dynamic> list) => PoseLandmark(
        (list[0] as num).toDouble(),
        (list[1] as num).toDouble(),
        list.length > 2 ? (list[2] as num).toDouble() : 0.0,
        visibility: list.length > 3 ? (list[3] as num).toDouble() : 1.0,
        presence: list.length > 4 ? (list[4] as num).toDouble() : 1.0,
      );
}

/// Complete holistic frame emitted by CameraX + MediaPipe HolisticLandmarker.
///
/// Coordinates are already rotated to portraitUp and are NOT horizontally mirrored,
/// preserving real anatomical left/right identity for feature extraction.
class HolisticFrame {
  final int timestampMs;
  final int frameWidth;
  final int frameHeight;
  final bool isFrontCamera;

  /// 33 pose landmarks (empty if pose not detected).
  final List<PoseLandmark> pose;

  /// 52 semantic RNM face landmarks (empty if face not detected).
  final List<Landmark3D> face;

  /// Optional full 468 face landmarks (populated only in Capture Mode).
  final List<Landmark3D> faceFull;

  /// 21 anatomical left-hand landmarks (empty if not detected).
  final List<Landmark3D> leftHand;

  /// 21 anatomical right-hand landmarks (empty if not detected).
  final List<Landmark3D> rightHand;

  const HolisticFrame({
    required this.timestampMs,
    required this.frameWidth,
    required this.frameHeight,
    required this.isFrontCamera,
    required this.pose,
    required this.face,
    required this.leftHand,
    required this.rightHand,
    this.faceFull = const [],
  });

  bool get hasPose => pose.length >= 33;
  bool get hasFace => face.length >= 52;
  bool get hasLeftHand => leftHand.length >= 21;
  bool get hasRightHand => rightHand.length >= 21;
  bool get hasAnyHand => hasLeftHand || hasRightHand;

  double get aspectRatio =>
      frameHeight > 0 ? frameWidth / frameHeight : 0.75;

  /// Checks whether shoulders, face, and at least one hand are reasonably framed.
  FramingAdvice evaluateFraming() {
    if (!hasPose) {
      return const FramingAdvice(
        isFramed: false,
        message: 'Ubícate frente a la cámara mostrando torso y rostro',
      );
    }
    final leftShoulder = pose[11];
    final rightShoulder = pose[12];
    final shouldersVisible = leftShoulder.visibility > 0.35 &&
        rightShoulder.visibility > 0.35 &&
        leftShoulder.y > 0.08 &&
        leftShoulder.y < 0.92 &&
        rightShoulder.y > 0.08 &&
        rightShoulder.y < 0.92;
    if (!shouldersVisible) {
      return const FramingAdvice(
        isFramed: false,
        message: 'Aléjate un poco para encuadrar ambos hombros',
      );
    }
    if (!hasFace) {
      return const FramingAdvice(
        isFramed: false,
        message: 'Mantén el rostro visible dentro del encuadre',
      );
    }
    if (!hasAnyHand) {
      return const FramingAdvice(
        isFramed: true,
        message: 'Muestra tus manos para iniciar la traducción',
      );
    }
    return const FramingAdvice(isFramed: true, message: null);
  }

  factory HolisticFrame.fromPlatformMap(Map<dynamic, dynamic> map) {
    return HolisticFrame(
      timestampMs: (map['timestampMs'] as num?)?.toInt() ?? 0,
      frameWidth: (map['frameWidth'] as num?)?.toInt() ?? 480,
      frameHeight: (map['frameHeight'] as num?)?.toInt() ?? 640,
      isFrontCamera: (map['isFrontCamera'] as bool?) ?? true,
      pose: _unpackPose(map['pose']),
      face: _unpackXYZ(map['face']),
      faceFull: _unpackXYZ(map['faceFull']),
      leftHand: _unpackXYZ(map['leftHand']),
      rightHand: _unpackXYZ(map['rightHand']),
    );
  }

  Map<String, dynamic> toJson({bool includeFullFace = false}) => {
        'timestamp_ms': timestampMs,
        'width': frameWidth,
        'height': frameHeight,
        'is_front_camera': isFrontCamera,
        'pose': pose.map((e) => e.toJson()).toList(),
        'face': face.map((e) => e.toJson()).toList(),
        if (includeFullFace && faceFull.isNotEmpty)
          'face_full': faceFull.map((e) => e.toJson()).toList(),
        'left_hand': leftHand.map((e) => e.toJson()).toList(),
        'right_hand': rightHand.map((e) => e.toJson()).toList(),
      };

  static List<PoseLandmark> _unpackPose(dynamic raw) {
    final floats = _asFloatList(raw);
    if (floats == null || floats.length < 5) return const [];
    final count = floats.length ~/ 5;
    return List<PoseLandmark>.generate(count, (i) {
      final b = i * 5;
      return PoseLandmark(
        floats[b],
        floats[b + 1],
        floats[b + 2],
        visibility: floats[b + 3],
        presence: floats[b + 4],
      );
    }, growable: false);
  }

  static List<Landmark3D> _unpackXYZ(dynamic raw) {
    final floats = _asFloatList(raw);
    if (floats == null || floats.length < 3) return const [];
    final count = floats.length ~/ 3;
    return List<Landmark3D>.generate(count, (i) {
      final b = i * 3;
      return Landmark3D(floats[b], floats[b + 1], floats[b + 2]);
    }, growable: false);
  }

  static List<double>? _asFloatList(dynamic raw) {
    if (raw == null) return null;
    if (raw is Float32List) return raw;
    if (raw is Float64List) return raw;
    if (raw is List) {
      return raw.map((e) => (e as num).toDouble()).toList(growable: false);
    }
    return null;
  }
}

class FramingAdvice {
  final bool isFramed;
  final String? message;

  const FramingAdvice({required this.isFramed, this.message});
}
