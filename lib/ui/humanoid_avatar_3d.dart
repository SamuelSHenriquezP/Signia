import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../camera/holistic_frame.dart';
import '../ml/avatar_pose_3d.dart';

/// Interactive 3D Humanoid Reference Avatar rendered smoothly at 60 FPS
/// using true 3D perspective projection, Z-sorted limbs, articulated 21-point
/// hands, and expressive non-manual facial cues (RNM).
///
/// Users can drag horizontally/vertically to orbit 360° around the humanoid
/// (front, 3/4, profile), slow playback to 0.5x, or cycle between multiple
/// reference clips (standard LSC vs. personal confirmed variants).
class HumanoidAvatar3D extends StatefulWidget {
  final List<AvatarClip3D> clips;

  /// When provided, the 3D humanoid mirrors this live [AvatarPose3D] in real
  /// time (millisecond-accurate live puppet mode while teaching the avatar).
  final AvatarPose3D? livePose;
  final double height;
  final bool showControls;
  final ValueChanged<AvatarClip3D>? onTrainMachineFromClip;

  const HumanoidAvatar3D({
    super.key,
    required this.clips,
    this.livePose,
    this.height = 230,
    this.showControls = true,
    this.onTrainMachineFromClip,
  });

  @override
  State<HumanoidAvatar3D> createState() => _HumanoidAvatar3DState();
}

class _HumanoidAvatar3DState extends State<HumanoidAvatar3D>
    with SingleTickerProviderStateMixin {
  late final AnimationController _controller;
  double _orbitYaw = 0.0; // radians (-pi..pi)
  double _orbitPitch = 0.08;
  bool _slowMo = false;
  bool _playing = true;
  int _clipIndex = 0;

  AvatarClip3D get _activeClip => widget.clips.isNotEmpty
      ? widget.clips[_clipIndex.clamp(0, widget.clips.length - 1)]
      : AvatarClip3D.proceduralForSign('Hola');

  Duration _durationForActiveClip() {
    final baseMs = _activeClip.durationMs;
    return Duration(milliseconds: _slowMo ? (baseMs * 1.85).round() : baseMs);
  }

  @override
  void initState() {
    super.initState();
    _controller = AnimationController(
      vsync: this,
      duration: _durationForActiveClip(),
    )..repeat();
  }

  @override
  void didUpdateWidget(covariant HumanoidAvatar3D oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (_clipIndex >= widget.clips.length) {
      _clipIndex = 0;
    }
    final targetDur = _durationForActiveClip();
    if (_controller.duration != targetDur) {
      _controller.duration = targetDur;
      if (_playing && widget.livePose == null) {
        _controller.repeat();
      }
    }
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  void _toggleSpeed() {
    setState(() {
      _slowMo = !_slowMo;
      _controller.duration = _durationForActiveClip();
      if (_playing) _controller.repeat();
    });
  }

  void _togglePlay() {
    setState(() {
      _playing = !_playing;
      if (_playing) {
        _controller.repeat();
      } else {
        _controller.stop();
      }
    });
  }

  void _setAnglePreset(double yaw) {
    setState(() {
      _orbitYaw = yaw;
      _orbitPitch = 0.06;
    });
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final activeClip = _activeClip;
    final isLiveMirror = widget.livePose != null;
    final durSec = (activeClip.durationMs / 1000.0).toStringAsFixed(2);

    return Container(
      height: widget.height,
      decoration: BoxDecoration(
        gradient: LinearGradient(
          begin: Alignment.topCenter,
          end: Alignment.bottomCenter,
          colors: [
            scheme.surfaceContainerHighest.withValues(alpha: 0.7),
            scheme.surfaceContainerLow,
          ],
        ),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(
          color: scheme.outlineVariant.withValues(alpha: 0.6),
        ),
      ),
      child: ClipRRect(
        borderRadius: BorderRadius.circular(20),
        child: Stack(
          fit: StackFit.expand,
          children: [
            GestureDetector(
              onPanUpdate: (details) {
                setState(() {
                  _orbitYaw = (_orbitYaw + details.delta.dx * 0.012)
                      .clamp(-math.pi * 0.75, math.pi * 0.75);
                  _orbitPitch = (_orbitPitch + details.delta.dy * 0.008)
                      .clamp(-0.45, 0.45);
                });
              },
              child: AnimatedBuilder(
                animation: _controller,
                builder: (context, _) {
                  final pose = widget.livePose ??
                      activeClip.sampleAtTimeMs(
                        _controller.value * activeClip.durationMs,
                      );
                  return CustomPaint(
                    painter: _Humanoid3DPainter(
                      pose: pose,
                      clip: activeClip,
                      progress: isLiveMirror ? 0.0 : _controller.value,
                      orbitYaw: _orbitYaw,
                      orbitPitch: _orbitPitch,
                      mirrorHorizontal: isLiveMirror,
                      primaryColor: scheme.primary,
                      surfaceColor: scheme.surface,
                      onSurfaceColor: scheme.onSurface,
                    ),
                  );
                },
              ),
            ),

            // Top-left source badge + multiple reference switcher
            Positioned(
              top: 8,
              left: 10,
              child: Container(
                padding:
                    const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                decoration: BoxDecoration(
                  color: Colors.black.withValues(alpha: 0.55),
                  borderRadius: BorderRadius.circular(16),
                ),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Icon(
                      isLiveMirror
                          ? Icons.sensors_rounded
                          : Icons.view_in_ar_rounded,
                      size: 14,
                      color: isLiveMirror ? Colors.greenAccent : Colors.white,
                    ),
                    const SizedBox(width: 5),
                    Text(
                      isLiveMirror
                          ? 'Espejo 3D en vivo'
                          : '${activeClip.sourceTag} · ${durSec}s',
                      style: const TextStyle(
                        color: Colors.white,
                        fontSize: 11,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ],
                ),
              ),
            ),

            // Top-right angle quick buttons (Front / 3/4 / Profile)
            if (widget.showControls)
              Positioned(
                top: 6,
                right: 8,
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    _MiniPill(
                      label: 'Frente',
                      active: _orbitYaw.abs() < 0.2,
                      onTap: () => _setAnglePreset(0.0),
                    ),
                    const SizedBox(width: 4),
                    _MiniPill(
                      label: '3/4',
                      active: (_orbitYaw - 0.55).abs() < 0.25,
                      onTap: () => _setAnglePreset(0.55),
                    ),
                    const SizedBox(width: 4),
                    _MiniPill(
                      label: 'Perfil',
                      active: (_orbitYaw - 1.15).abs() < 0.25,
                      onTap: () => _setAnglePreset(1.15),
                    ),
                  ],
                ),
              ),

            // Bottom bar: millisecond scrubber + playback controls
            if (widget.showControls && !isLiveMirror)
              Positioned(
                bottom: 4,
                left: 8,
                right: 8,
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    AnimatedBuilder(
                      animation: _controller,
                      builder: (context, _) {
                        final elapsedMs =
                            (_controller.value * activeClip.durationMs).round();
                        final activeWord = activeClip.segments.length > 1
                            ? activeClip.activeLabelAt(elapsedMs.toDouble())
                            : null;
                        return Row(
                          children: [
                            if (activeWord != null)
                              Container(
                                margin: const EdgeInsets.only(right: 6),
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 7,
                                  vertical: 2,
                                ),
                                decoration: BoxDecoration(
                                  color: scheme.primary,
                                  borderRadius: BorderRadius.circular(10),
                                ),
                                child: Text(
                                  activeWord,
                                  style: TextStyle(
                                    color: scheme.onPrimary,
                                    fontSize: 10,
                                    fontWeight: FontWeight.w700,
                                  ),
                                ),
                              ),
                            Expanded(
                              child: SliderTheme(
                                data: SliderTheme.of(context).copyWith(
                                  trackHeight: 2.5,
                                  thumbShape: const RoundSliderThumbShape(
                                    enabledThumbRadius: 5.5,
                                  ),
                                  overlayShape: const RoundSliderOverlayShape(
                                    overlayRadius: 11,
                                  ),
                                ),
                                child: Slider(
                                  value: _controller.value.clamp(0.0, 1.0),
                                  onChangeStart: (_) {
                                    if (_playing) {
                                      _controller.stop();
                                      setState(() => _playing = false);
                                    }
                                  },
                                  onChanged: (v) {
                                    _controller.value = v;
                                  },
                                ),
                              ),
                            ),
                            Text(
                              '${elapsedMs}ms',
                              style: TextStyle(
                                fontSize: 10,
                                fontWeight: FontWeight.w600,
                                color: scheme.onSurfaceVariant,
                              ),
                            ),
                          ],
                        );
                      },
                    ),
                    Row(
                      children: [
                        _MiniIconPill(
                          icon: _playing
                              ? Icons.pause_rounded
                              : Icons.play_arrow_rounded,
                          onTap: _togglePlay,
                        ),
                        const SizedBox(width: 6),
                        _MiniPill(
                          label: _slowMo ? '0.5x' : '1.0x',
                          active: _slowMo,
                          onTap: _toggleSpeed,
                        ),
                        if (widget.onTrainMachineFromClip != null) ...[
                          const SizedBox(width: 6),
                          _MiniPill(
                            label: 'Enseñar a IA',
                            active: true,
                            onTap: () =>
                                widget.onTrainMachineFromClip!(activeClip),
                          ),
                        ],
                        const Spacer(),
                        if (widget.clips.length > 1)
                          _MiniPill(
                            label:
                                'Ref ${_clipIndex + 1}/${widget.clips.length} ↻',
                            active: _clipIndex > 0,
                            onTap: () {
                              setState(() {
                                _clipIndex =
                                    (_clipIndex + 1) % widget.clips.length;
                                _controller.duration = _durationForActiveClip();
                                if (_playing) _controller.repeat();
                              });
                            },
                          )
                        else
                          const Text(
                            'Arrastra para rotar 3D',
                            style: TextStyle(
                              fontSize: 10.5,
                              color: Colors.grey,
                              fontWeight: FontWeight.w500,
                            ),
                          ),
                      ],
                    ),
                  ],
                ),
              ),
          ],
        ),
      ),
    );
  }
}

class _MiniPill extends StatelessWidget {
  final String label;
  final bool active;
  final VoidCallback onTap;

  const _MiniPill({
    required this.label,
    required this.active,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return GestureDetector(
      onTap: onTap,
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
        decoration: BoxDecoration(
          color: active
              ? scheme.primary
              : Colors.black.withValues(alpha: 0.45),
          borderRadius: BorderRadius.circular(14),
        ),
        child: Text(
          label,
          style: TextStyle(
            color: active ? scheme.onPrimary : Colors.white,
            fontSize: 10.5,
            fontWeight: FontWeight.w700,
          ),
        ),
      ),
    );
  }
}

class _MiniIconPill extends StatelessWidget {
  final IconData icon;
  final VoidCallback onTap;

  const _MiniIconPill({required this.icon, required this.onTap});

  @override
  Widget build(BuildContext context) {
    return GestureDetector(
      onTap: onTap,
      child: Container(
        padding: const EdgeInsets.all(5),
        decoration: BoxDecoration(
          color: Colors.black.withValues(alpha: 0.48),
          shape: BoxShape.circle,
        ),
        child: Icon(icon, size: 15, color: Colors.white),
      ),
    );
  }
}

class _ProjectedPoint {
  final Offset offset;
  final double depth;
  final double scale;

  const _ProjectedPoint(this.offset, this.depth, this.scale);
}

class _Humanoid3DPainter extends CustomPainter {
  final AvatarPose3D pose;
  final AvatarClip3D clip;
  final double progress;
  final double orbitYaw;
  final double orbitPitch;
  final bool mirrorHorizontal;
  final Color primaryColor;
  final Color surfaceColor;
  final Color onSurfaceColor;

  const _Humanoid3DPainter({
    required this.pose,
    required this.clip,
    required this.progress,
    required this.orbitYaw,
    required this.orbitPitch,
    this.mirrorHorizontal = false,
    required this.primaryColor,
    required this.surfaceColor,
    required this.onSurfaceColor,
  });

  static const List<List<int>> _handEdges = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20],
    [0, 17],
  ];

  @override
  void paint(Canvas canvas, Size size) {
    final cx = size.width * 0.5;
    final cy = size.height * 0.44;
    final baseScale = math.min(size.width, size.height) * 0.36;

    final cosY = math.cos(orbitYaw);
    final sinY = math.sin(orbitYaw);
    final cosP = math.cos(orbitPitch);
    final sinP = math.sin(orbitPitch);

    _ProjectedPoint project(Landmark3D p) {
      // Center vertical pivot around chest (y = 0.35); flip X in Live Mirror mode
      // so the avatar's limbs move on the same visual side as the front-camera preview.
      final x0 = mirrorHorizontal ? -p.x : p.x;
      final y0 = p.y - 0.32;
      final z0 = p.z;

      // Rotate around Y (orbit yaw)
      final x1 = x0 * cosY - z0 * sinY;
      final z1 = x0 * sinY + z0 * cosY;

      // Rotate around X (orbit pitch)
      final y2 = y0 * cosP - z1 * sinP;
      final z2 = y0 * sinP + z1 * cosP;

      const camDist = 3.4;
      final persp = camDist / math.max(1.2, camDist + z2);
      return _ProjectedPoint(
        Offset(cx + x1 * baseScale * persp, cy + y2 * baseScale * persp),
        z2,
        persp,
      );
    }

    // Subtle 3D floor grid ring
    final gridPaint = Paint()
      ..color = onSurfaceColor.withValues(alpha: 0.08)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.1;
    final floorCenter = project(const Landmark3D(0, 1.48, 0));
    canvas.drawOval(
      Rect.fromCenter(
        center: floorCenter.offset,
        width: baseScale * 1.9,
        height: baseScale * 0.42,
      ),
      gridPaint,
    );

    // Draw subtle 3D wrist motion trail across the clip (only during clip playback)
    if (!mirrorHorizontal) {
      _drawMotionTrail(canvas, project, isLeft: false, color: const Color(0xFFFF9F1C));
      _drawMotionTrail(canvas, project, isLeft: true, color: const Color(0xFF00B4D8));
    }

    // Collect drawable 3D primitives and sort back-to-front by depth (Z-sorting)
    final drawables = <({double depth, VoidCallback draw})>[];

    // Torso quad
    final ls = project(pose.leftShoulder);
    final rs = project(pose.rightShoulder);
    final lh = project(pose.leftHip);
    final rh = project(pose.rightHip);
    final torsoDepth = (ls.depth + rs.depth + lh.depth + rh.depth) * 0.25;
    drawables.add((
      depth: torsoDepth,
      draw: () {
        final torsoPath = Path()
          ..moveTo(ls.offset.dx, ls.offset.dy)
          ..lineTo(rs.offset.dx, rs.offset.dy)
          ..lineTo(rh.offset.dx, rh.offset.dy)
          ..lineTo(lh.offset.dx, lh.offset.dy)
          ..close();
        final fill = Paint()
          ..shader = LinearGradient(
            begin: Alignment.topLeft,
            end: Alignment.bottomRight,
            colors: [
              primaryColor.withValues(alpha: 0.88),
              primaryColor.withValues(alpha: 0.55),
            ],
          ).createShader(torsoPath.getBounds());
        canvas.drawPath(torsoPath, fill);
        canvas.drawPath(
          torsoPath,
          Paint()
            ..color = primaryColor
            ..style = PaintingStyle.stroke
            ..strokeWidth = 1.6,
        );
      },
    ));

    // Neck + 3D Head with expressive RNM face
    final neckBase = project(const Landmark3D(0.0, -0.06, 0.0));
    final headCenter = project(
      Landmark3D(pose.nose.x, pose.nose.y + 0.04, pose.nose.z + 0.06),
    );
    drawables.add((
      depth: headCenter.depth,
      draw: () {
        _drawCapsule(
          canvas,
          neckBase.offset,
          headCenter.offset,
          10 * headCenter.scale,
          const Color(0xFF334155),
        );
        final headR = baseScale * 0.30 * headCenter.scale;
        final headPaint = Paint()
          ..shader = RadialGradient(
            center: const Alignment(-0.3, -0.35),
            colors: [
              const Color(0xFFE2E8F0),
              const Color(0xFF94A3B8),
            ],
          ).createShader(Rect.fromCircle(center: headCenter.offset, radius: headR));
        canvas.drawCircle(headCenter.offset, headR, headPaint);

        // Draw facial RNM cues if avatar is facing roughly toward viewer
        if (orbitYaw.abs() < 1.35) {
          final effHeadYaw = mirrorHorizontal ? -pose.headYaw : pose.headYaw;
          final faceShiftX = math.sin(orbitYaw + effHeadYaw * 0.7) * headR * 0.42;
          final faceShiftY = pose.headPitch * headR * 0.25;
          final fc = headCenter.offset + Offset(faceShiftX, faceShiftY);

          // Eyebrows (RNM: raised vs furrowed)
          final browPaint = Paint()
            ..color = const Color(0xFF1E293B)
            ..strokeWidth = 2.2
            ..strokeCap = StrokeCap.round;
          final browY = fc.dy - headR * (0.28 + pose.browRaise * 0.09);
          final tilt = pose.browRaise * headR * 0.08;
          canvas.drawLine(
            Offset(fc.dx - headR * 0.38, browY + tilt),
            Offset(fc.dx - headR * 0.12, browY - tilt),
            browPaint,
          );
          canvas.drawLine(
            Offset(fc.dx + headR * 0.12, browY - tilt),
            Offset(fc.dx + headR * 0.38, browY + tilt),
            browPaint,
          );

          // Eyes
          final eyePaint = Paint()..color = const Color(0xFF0F172A);
          canvas.drawCircle(
            Offset(fc.dx - headR * 0.24, fc.dy - headR * 0.06),
            headR * 0.085,
            eyePaint,
          );
          canvas.drawCircle(
            Offset(fc.dx + headR * 0.24, fc.dy - headR * 0.06),
            headR * 0.085,
            eyePaint,
          );

          // Mouth (smile / sad / open)
          final mouthPath = Path();
          final my = fc.dy + headR * 0.34;
          final mw = headR * 0.28;
          mouthPath.moveTo(fc.dx - mw, my);
          mouthPath.quadraticBezierTo(
            fc.dx,
            my + pose.smile * headR * 0.22 + pose.mouthOpen * headR * 0.12,
            fc.dx + mw,
            my,
          );
          canvas.drawPath(
            mouthPath,
            Paint()
              ..color = const Color(0xFF1E293B)
              ..style = PaintingStyle.stroke
              ..strokeWidth = 2.2
              ..strokeCap = StrokeCap.round,
          );
        }
      },
    ));

    // Arms (upper + forearm)
    void addLimb(Landmark3D a3, Landmark3D b3, double radius, Color color) {
      final pa = project(a3);
      final pb = project(b3);
      drawables.add((
        depth: (pa.depth + pb.depth) * 0.5,
        draw: () {
          _drawCapsule(
            canvas,
            pa.offset,
            pb.offset,
            radius * ((pa.scale + pb.scale) * 0.5),
            color,
          );
          canvas.drawCircle(
            pa.offset,
            radius * 0.58 * pa.scale,
            Paint()..color = color.withValues(alpha: 0.95),
          );
        },
      ));
    }

    addLimb(pose.leftShoulder, pose.leftElbow, 11.5, const Color(0xFF0096C7));
    addLimb(pose.leftElbow, pose.leftWrist, 9.5, const Color(0xFF00B4D8));
    addLimb(pose.rightShoulder, pose.rightElbow, 11.5, const Color(0xFFF77F00));
    addLimb(pose.rightElbow, pose.rightWrist, 9.5, const Color(0xFFFF9F1C));

    // Articulated 21-point 3D hands with shaded palm surface for clear orientation
    void addHand(List<Landmark3D> hand, Color color) {
      if (hand.length < 21) return;
      final proj = hand.map(project).toList(growable: false);
      final avgZ = proj.fold<double>(0.0, (s, p) => s + p.depth) / proj.length;
      drawables.add((
        depth: avgZ - 0.05,
        draw: () {
          // Shaded 3D palm polygon (wrist -> 1 -> 5 -> 9 -> 13 -> 17)
          final palmPath = Path()
            ..moveTo(proj[0].offset.dx, proj[0].offset.dy)
            ..lineTo(proj[1].offset.dx, proj[1].offset.dy)
            ..lineTo(proj[5].offset.dx, proj[5].offset.dy)
            ..lineTo(proj[9].offset.dx, proj[9].offset.dy)
            ..lineTo(proj[13].offset.dx, proj[13].offset.dy)
            ..lineTo(proj[17].offset.dx, proj[17].offset.dy)
            ..close();
          canvas.drawPath(
            palmPath,
            Paint()
              ..color = color.withValues(alpha: 0.36)
              ..style = PaintingStyle.fill,
          );

          final edgePaint = Paint()
            ..color = color
            ..strokeWidth = 2.4
            ..strokeCap = StrokeCap.round;
          for (final e in _handEdges) {
            canvas.drawLine(proj[e[0]].offset, proj[e[1]].offset, edgePaint);
          }
          final dotPaint = Paint()..color = color;
          for (int i = 0; i < proj.length; i++) {
            final isTip = i == 4 || i == 8 || i == 12 || i == 16 || i == 20;
            canvas.drawCircle(
              proj[i].offset,
              (isTip ? 3.4 : 2.1) * proj[i].scale,
              dotPaint,
            );
          }
        },
      ));
    }

    addHand(pose.leftHand, const Color(0xFF00E5FF));
    addHand(pose.rightHand, const Color(0xFFFFB703));

    // Sort descending depth (farthest drawn first)
    drawables.sort((a, b) => b.depth.compareTo(a.depth));
    for (final item in drawables) {
      item.draw();
    }
  }

  void _drawMotionTrail(
    Canvas canvas,
    _ProjectedPoint Function(Landmark3D) project, {
    required bool isLeft,
    required Color color,
  }) {
    if (clip.frames.length < 2) return;
    final maxIdx =
        math.max(1, (progress * (clip.frames.length - 1)).floor());
    for (int i = 1; i <= maxIdx; i++) {
      final a = project(isLeft ? clip.frames[i - 1].leftWrist : clip.frames[i - 1].rightWrist);
      final b = project(isLeft ? clip.frames[i].leftWrist : clip.frames[i].rightWrist);
      final frac = i / math.max(1, maxIdx);
      canvas.drawLine(
        a.offset,
        b.offset,
        Paint()
          ..color = color.withValues(alpha: 0.08 + 0.32 * frac)
          ..strokeWidth = 1.4 + 2.0 * frac
          ..strokeCap = StrokeCap.round,
      );
    }
  }

  void _drawCapsule(
    Canvas canvas,
    Offset a,
    Offset b,
    double width,
    Color color,
  ) {
    canvas.drawLine(
      a,
      b,
      Paint()
        ..color = color
        ..strokeWidth = width
        ..strokeCap = StrokeCap.round,
    );
  }

  @override
  bool shouldRepaint(covariant _Humanoid3DPainter oldDelegate) {
    return oldDelegate.pose != pose ||
        oldDelegate.mirrorHorizontal != mirrorHorizontal ||
        oldDelegate.progress != progress ||
        oldDelegate.orbitYaw != orbitYaw ||
        oldDelegate.orbitPitch != orbitPitch ||
        oldDelegate.clip != clip;
  }
}
