import 'package:flutter/material.dart';

import '../camera/holistic_frame.dart';

class OverlayLayerConfig {
  final bool showHands;
  final bool showBody;
  final bool showFace;
  final bool showMotionTrail;

  const OverlayLayerConfig({
    this.showHands = true,
    this.showBody = true,
    this.showFace = true,
    this.showMotionTrail = true,
  });

  OverlayLayerConfig copyWith({
    bool? showHands,
    bool? showBody,
    bool? showFace,
    bool? showMotionTrail,
  }) =>
      OverlayLayerConfig(
        showHands: showHands ?? this.showHands,
        showBody: showBody ?? this.showBody,
        showFace: showFace ?? this.showFace,
        showMotionTrail: showMotionTrail ?? this.showMotionTrail,
      );
}

/// Minimalist, layer-configurable holistic skeleton overlay perfectly aligned
/// with CameraX `FILL_CENTER` preview (mirrored horizontally on front camera).
class HolisticOverlayPainter extends CustomPainter {
  final HolisticFrame? frame;
  final OverlayLayerConfig layers;
  final List<Landmark3D> leftWristTrail;
  final List<Landmark3D> rightWristTrail;

  const HolisticOverlayPainter({
    required this.frame,
    required this.layers,
    this.leftWristTrail = const [],
    this.rightWristTrail = const [],
  });

  static const List<List<int>> _handConnections = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20],
    [0, 17],
  ];

  static const List<List<int>> _bodyConnections = [
    [11, 12], // shoulders
    [11, 13], [13, 15], // left arm
    [12, 14], [14, 16], // right arm
    [11, 23], [12, 24], [23, 24], // torso frame
  ];

  static const List<List<int>> _faceConnections = [
    // Left eyebrow (0..4)
    [0, 1], [1, 2], [2, 3], [3, 4],
    // Right eyebrow (5..9)
    [5, 6], [6, 7], [7, 8], [8, 9],
    // Left eye loop (10..15)
    [10, 11], [11, 12], [12, 13], [13, 14], [14, 15], [15, 10],
    // Right eye loop (16..21)
    [16, 17], [17, 18], [18, 19], [19, 20], [20, 21], [21, 16],
    // Outer lips (28..37)
    [28, 29], [29, 30], [30, 31], [31, 32], [32, 33],
    [33, 34], [34, 35], [35, 36], [36, 37], [37, 28],
  ];

  @override
  void paint(Canvas canvas, Size size) {
    final f = frame;
    if (f == null || size.isEmpty) return;

    final frameW = f.frameWidth > 0 ? f.frameWidth.toDouble() : 480.0;
    final frameH = f.frameHeight > 0 ? f.frameHeight.toDouble() : 640.0;

    // Match CameraX PreviewView ScaleType.FILL_CENTER (BoxFit.cover)
    final scaleX = size.width / frameW;
    final scaleY = size.height / frameH;
    final scale = scaleX > scaleY ? scaleX : scaleY;
    final renderedW = frameW * scale;
    final renderedH = frameH * scale;
    final dx = (size.width - renderedW) * 0.5;
    final dy = (size.height - renderedH) * 0.5;

    Offset project(Landmark3D lm) {
      final normX = f.isFrontCamera ? (1.0 - lm.x) : lm.x;
      return Offset(dx + normX * renderedW, dy + lm.y * renderedH);
    }

    if (layers.showBody && f.hasPose) {
      final bodyLine = Paint()
        ..color = const Color(0xAA4ECDC4)
        ..strokeWidth = 2.4
        ..strokeCap = StrokeCap.round;
      final bodyDot = Paint()
        ..color = const Color(0xDD4ECDC4)
        ..style = PaintingStyle.fill;

      for (final edge in _bodyConnections) {
        final a = f.pose[edge[0]];
        final b = f.pose[edge[1]];
        if (a.visibility > 0.3 && b.visibility > 0.3) {
          canvas.drawLine(project(a), project(b), bodyLine);
        }
      }
      for (final idx in const [11, 12, 13, 14, 15, 16]) {
        final p = f.pose[idx];
        if (p.visibility > 0.3) {
          canvas.drawCircle(project(p), 3.6, bodyDot);
        }
      }
    }

    if (layers.showFace && f.hasFace) {
      final faceLine = Paint()
        ..color = const Color(0x88FFD166)
        ..strokeWidth = 1.4
        ..strokeCap = StrokeCap.round;
      if (f.faceOval.length == 36) {
        final contour = Path()..addPolygon(f.faceOval.map(project).toList(), true);
        canvas.drawPath(contour, Paint()
          ..style = PaintingStyle.stroke
          ..color = const Color(0x99FFD166)
          ..strokeWidth = 1.3);
      }
      for (final edge in _faceConnections) {
        if (edge[0] < f.face.length && edge[1] < f.face.length) {
          canvas.drawLine(
            project(f.face[edge[0]]),
            project(f.face[edge[1]]),
            faceLine,
          );
        }
      }
    }

    if (layers.showMotionTrail) {
      _drawTrail(canvas, leftWristTrail, project, const Color(0xFF00E5FF));
      _drawTrail(canvas, rightWristTrail, project, const Color(0xFFFF9F1C));
    }

    if (layers.showHands) {
      if (f.hasLeftHand) {
        _drawHand(canvas, f.leftHand, project, const Color(0xFF00E5FF), 'I');
      }
      if (f.hasRightHand) {
        _drawHand(canvas, f.rightHand, project, const Color(0xFFFF9F1C), 'D');
      }
    }
  }

  void _drawTrail(
    Canvas canvas,
    List<Landmark3D> trail,
    Offset Function(Landmark3D) project,
    Color color,
  ) {
    if (trail.length < 2) return;
    for (int i = 1; i < trail.length; i++) {
      final frac = i / (trail.length - 1);
      final paint = Paint()
        ..color = color.withValues(alpha: 0.12 + 0.58 * frac)
        ..strokeWidth = 1.5 + 3.2 * frac
        ..strokeCap = StrokeCap.round;
      canvas.drawLine(project(trail[i - 1]), project(trail[i]), paint);
    }
  }

  void _drawHand(
    Canvas canvas,
    List<Landmark3D> hand,
    Offset Function(Landmark3D) project,
    Color color,
    String sideTag,
  ) {
    final linePaint = Paint()
      ..color = color.withValues(alpha: 0.85)
      ..strokeWidth = 2.2
      ..strokeCap = StrokeCap.round;
    final dotPaint = Paint()
      ..color = color
      ..style = PaintingStyle.fill;

    for (final edge in _handConnections) {
      canvas.drawLine(project(hand[edge[0]]), project(hand[edge[1]]), linePaint);
    }
    for (int i = 0; i < hand.length; i++) {
      final r = (i == 4 || i == 8 || i == 12 || i == 16 || i == 20) ? 3.8 : 2.5;
      canvas.drawCircle(project(hand[i]), r, dotPaint);
    }

    // Crisp anatomical badge ('I' cyan / 'D' orange) at the wrist so left and
    // right hands are immediately distinguishable on the live camera feed.
    final wristPos = project(hand[0]) + const Offset(0, 14);
    canvas.drawCircle(
      wristPos,
      10,
      Paint()..color = const Color(0xCC0B1120),
    );
    canvas.drawCircle(
      wristPos,
      10,
      Paint()
        ..color = color
        ..style = PaintingStyle.stroke
        ..strokeWidth = 1.6,
    );
    final tp = TextPainter(
      text: TextSpan(
        text: sideTag,
        style: TextStyle(
          color: color,
          fontSize: 10.5,
          fontWeight: FontWeight.w900,
        ),
      ),
      textDirection: TextDirection.ltr,
    )..layout();
    tp.paint(canvas, wristPos - Offset(tp.width * 0.5, tp.height * 0.5));
  }

  @override
  bool shouldRepaint(covariant HolisticOverlayPainter oldDelegate) {
    return oldDelegate.frame != frame ||
        oldDelegate.layers.showHands != layers.showHands ||
        oldDelegate.layers.showBody != layers.showBody ||
        oldDelegate.layers.showFace != layers.showFace ||
        oldDelegate.layers.showMotionTrail != layers.showMotionTrail ||
        oldDelegate.leftWristTrail.length != leftWristTrail.length ||
        oldDelegate.rightWristTrail.length != rightWristTrail.length;
  }
}
