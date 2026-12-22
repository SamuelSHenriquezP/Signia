import 'dart:convert';
import 'dart:math' as math;

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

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
  final bool compact;
  final ValueChanged<AvatarClip3D>? onTrainMachineFromClip;

  const HumanoidAvatar3D({
    super.key,
    required this.clips,
    this.livePose,
    this.height = 230,
    this.showControls = true,
    this.compact = false,
    this.onTrainMachineFromClip,
  });

  @override
  State<HumanoidAvatar3D> createState() => _HumanoidAvatar3DState();
}

class _HumanoidAvatar3DState extends State<HumanoidAvatar3D>
    with SingleTickerProviderStateMixin {
  late final AnimationController _controller;
  double _orbitYaw = 0.0; // radians (-pi..pi)
  double _orbitPitch = 0.04;
  bool _fullBody = false;
  bool _slowMo = false;
  bool _playing = true;
  int _clipIndex = 0;

  MethodChannel? _avatarChannel;
  bool _vrmReady = false;
  bool? _lastSentDark;
  int _lastSentPoseMs = 0;

  bool get _useAndroidVrm => defaultTargetPlatform == TargetPlatform.android;

  AvatarClip3D get _activeClip => widget.clips.isNotEmpty
      ? widget.clips[_clipIndex.clamp(0, widget.clips.length - 1)]
      : AvatarClip3D.proceduralForSign('Hola');

  Duration _durationForActiveClip() {
    // Real LSC signs take ~1.5s..2.2s cleanly; trimmed clips (<1s) must play at
    // natural human speed plus a calm 650ms pause before repeating (never hyper-speed!).
    final segCount = math.max(1, _activeClip.segments.length);
    final minHumanMs = segCount == 1 ? 1550 : segCount * 1150;
    final naturalMs = math.max(_activeClip.durationMs, minHumanMs);
    final cycleMs = naturalMs + 650; // includes calm pause at end of sign
    return Duration(milliseconds: _slowMo ? (cycleMs * 1.65).round() : cycleMs);
  }

  /// Maps controller progress `0..1` to clip time, holding cleanly at the
  /// final pose during the trailing 650ms calm pause instead of snapping!
  double _activeClipTimeMs() {
    final segCount = math.max(1, _activeClip.segments.length);
    final minHumanMs = segCount == 1 ? 1550 : segCount * 1150;
    final naturalMs = math.max(_activeClip.durationMs, minHumanMs);
    final totalCycleMs = naturalMs + 650.0;
    final activeFraction = naturalMs / totalCycleMs;
    final t = (_controller.value / activeFraction).clamp(0.0, 1.0);
    return t * _activeClip.durationMs;
  }

  @override
  void initState() {
    super.initState();
    _controller = AnimationController(
      vsync: this,
      duration: _durationForActiveClip(),
    )..addListener(_onAnimationTick);
    if (widget.livePose == null) _controller.repeat();
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (_useAndroidVrm && _vrmReady) {
      final isDark = Theme.of(context).brightness == Brightness.dark;
      if (_lastSentDark != isDark) {
        _lastSentDark = isDark;
        _avatarChannel?.invokeMethod('setTheme', {'isDark': isDark});
      }
    }
  }

  @override
  void didUpdateWidget(covariant HumanoidAvatar3D oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (_clipIndex >= widget.clips.length) {
      _clipIndex = 0;
    }
    final wasLive = oldWidget.livePose != null;
    final isLive = widget.livePose != null;
    if (isLive) {
      if (!wasLive) _controller.stop();
    } else {
      final targetDur = _durationForActiveClip();
      if (_playing && (wasLive || _controller.duration != targetDur)) {
        _controller.duration = targetDur;
        if (wasLive) _controller.reset();
        _controller.repeat();
      } else {
        _controller.duration = targetDur;
      }
    }
    if (_useAndroidVrm && _vrmReady) {
      if (wasLive != isLive) {
        _avatarChannel?.invokeMethod('setMirror', {'isMirror': isLive});
      }
      if (widget.livePose != null && widget.livePose != oldWidget.livePose) {
        _pushPoseToVrm(widget.livePose!);
      }
    }
  }

  void _syncInitialVrmState(MethodChannel ch) {
    if (!mounted || _vrmReady) return;
    _vrmReady = true;
    final isDark = Theme.of(context).brightness == Brightness.dark;
    _lastSentDark = isDark;
    ch.invokeMethod('setTheme', {'isDark': isDark});
    ch.invokeMethod('setMirror', {'isMirror': widget.livePose != null});
    ch.invokeMethod('setFraming', {'mode': _fullBody ? 'full' : 'upper'});
    ch.invokeMethod('setOrbit', {'yaw': _orbitYaw, 'pitch': _orbitPitch});
    final initialPose = widget.livePose ??
        _activeClip.sampleAtTimeMs(_activeClipTimeMs());
    _pushPoseToVrm(initialPose, force: true);
  }

  void _onAvatarViewCreated(int viewId) {
    _avatarChannel?.setMethodCallHandler(null);
    _vrmReady = false;
    final ch = MethodChannel('com.signia/avatar_3d_$viewId');
    _avatarChannel = ch;
    ch.setMethodCallHandler((call) async {
      if (call.method == 'onReady' && mounted) {
        _syncInitialVrmState(ch);
      }
    });
    // Race-condition guard: if WebView finished loading before handler attached
    ch.invokeMethod<bool>('pingReady').then((ready) {
      if (ready == true && mounted) {
        _syncInitialVrmState(ch);
      }
    }).catchError((_) {});
  }

  void _onAnimationTick() {
    if (!_useAndroidVrm || !_vrmReady || widget.livePose != null) return;
    final pose = _activeClip.sampleAtTimeMs(_activeClipTimeMs());
    _pushPoseToVrm(pose);
  }

  void _pushPoseToVrm(AvatarPose3D pose, {bool force = false}) {
    final ch = _avatarChannel;
    if (ch == null || !_vrmReady) return;
    final nowMs = DateTime.now().millisecondsSinceEpoch;
    // Cap bridge updates at ~30 FPS; Three.js interpolates smoothly at 60 FPS
    if (!force && nowMs - _lastSentPoseMs < 32) return;
    _lastSentPoseMs = nowMs;
    final payload = pose.toJson();
    if (widget.livePose == null &&
        _activeClip.activeLabelAt(_activeClipTimeMs()).trim().toLowerCase() == 'hola') {
      payload['greeting'] = true;
    }
    ch.invokeMethod('setPose', {'poseJson': jsonEncode(payload)});
  }

  @override
  void dispose() {
    _controller.removeListener(_onAnimationTick);
    _avatarChannel?.setMethodCallHandler(null);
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
      _orbitPitch = 0.04;
    });
    if (_useAndroidVrm && _vrmReady) {
      _avatarChannel?.invokeMethod('setOrbit', {'yaw': yaw, 'pitch': 0.04});
    }
  }

  void _toggleFraming() {
    setState(() => _fullBody = !_fullBody);
    if (_useAndroidVrm && _vrmReady) {
      _avatarChannel?.invokeMethod(
        'setFraming',
        {'mode': _fullBody ? 'full' : 'upper'},
      );
    }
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
            scheme.surfaceContainerHighest.withValues(alpha: 0.55),
            scheme.surfaceContainerLow,
          ],
        ),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(
          color: scheme.outlineVariant.withValues(alpha: 0.65),
        ),
      ),
      child: ClipRRect(
        borderRadius: BorderRadius.circular(20),
        child: Column(
          children: [
            if (!widget.compact)
              // Dedicated top bar: zero overlap with avatar head or raised hands
              Container(
              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
              decoration: BoxDecoration(
                color: scheme.surfaceContainerHighest.withValues(alpha: 0.45),
                border: Border(
                  bottom: BorderSide(
                    color: scheme.outlineVariant.withValues(alpha: 0.35),
                  ),
                ),
              ),
              child: Row(
                children: [
                  Icon(
                    isLiveMirror
                        ? Icons.sensors_rounded
                        : Icons.view_in_ar_rounded,
                    size: 14,
                    color: isLiveMirror ? Colors.green.shade700 : scheme.primary,
                  ),
                  const SizedBox(width: 5),
                  Expanded(
                    child: Text(
                      isLiveMirror
                          ? 'Espejo 3D en vivo'
                          : '${activeClip.sourceTag} · ${durSec}s',
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        color: scheme.onSurface,
                        fontSize: 11,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  ),
                  if (widget.showControls) ...[
                    const SizedBox(width: 6),
                    _MiniPill(
                      label: _fullBody ? 'Cuerpo' : 'Detalle',
                      active: true,
                      onTap: _toggleFraming,
                    ),
                    const SizedBox(width: 4),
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
                ],
              ),
            ),

            // Dedicated unobstructed 3D humanoid viewport:
            // - Android: real hardware-accelerated Three.js + VRM humanoid (100% offline)
            // - Non-Android / host tests: volumetric 3D CustomPaint fallback
            Expanded(
              child: _useAndroidVrm
                  ? AndroidView(
                      viewType: 'com.signia/avatar_3d_view',
                      creationParams: {
                        'isDark': Theme.of(context).brightness == Brightness.dark,
                        'isMirror': isLiveMirror,
                      },
                      creationParamsCodec: const StandardMessageCodec(),
                      onPlatformViewCreated: _onAvatarViewCreated,
                    )
                  : GestureDetector(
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
                              activeClip.sampleAtTimeMs(_activeClipTimeMs());
                          return SizedBox.expand(
                            child: CustomPaint(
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
                            ),
                          );
                        },
                      ),
                    ),
            ),

            // Dedicated bottom bar: millisecond scrubber + playback controls
            if (!widget.compact && widget.showControls && !isLiveMirror)
              Container(
                padding: const EdgeInsets.fromLTRB(8, 0, 8, 6),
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
                        return SizedBox(
                          height: 24,
                          child: Row(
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
                                      overlayRadius: 10,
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
                                      if (_useAndroidVrm && _vrmReady) {
                                        _pushPoseToVrm(
                                          activeClip.sampleAtTimeMs(
                                            v * activeClip.durationMs,
                                          ),
                                          force: true,
                                        );
                                      }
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
                          ),
                        );
                      },
                    ),
                    const SizedBox(height: 2),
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
                          Text(
                            'Arrastra para rotar 3D',
                            style: TextStyle(
                              fontSize: 10.5,
                              color: scheme.onSurfaceVariant,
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

  static const List<List<int>> _fingerChains = [
    [0, 1, 2, 3, 4], // thumb
    [5, 6, 7, 8], // index
    [9, 10, 11, 12], // middle
    [13, 14, 15, 16], // ring
    [17, 18, 19, 20], // pinky
  ];

  @override
  void paint(Canvas canvas, Size size) {
    if (size.width <= 0 || size.height <= 0) return;

    final cx = size.width * 0.5;
    final cy = size.height * 0.49;
    final baseScale = math.min(size.width * 0.34, size.height * 0.41);

    final cosY = math.cos(orbitYaw);
    final sinY = math.sin(orbitYaw);
    final cosP = math.cos(orbitPitch);
    final sinP = math.sin(orbitPitch);

    _ProjectedPoint project(Landmark3D p) {
      // Center vertical pivot around chest (y = 0.28); flip X in Live Mirror mode
      // so the avatar's limbs move on the same visual side as the front-camera preview.
      final x0 = mirrorHorizontal ? -p.x : p.x;
      final y0 = p.y - 0.28;
      final z0 = p.z;

      // Rotate around Y (orbit yaw)
      final x1 = x0 * cosY - z0 * sinY;
      final z1 = x0 * sinY + z0 * cosY;

      // Rotate around X (orbit pitch)
      final y2 = y0 * cosP - z1 * sinP;
      final z2 = y0 * sinP + z1 * cosP;

      const camDist = 3.5;
      final persp = camDist / math.max(1.25, camDist + z2);
      return _ProjectedPoint(
        Offset(cx + x1 * baseScale * persp, cy + y2 * baseScale * persp),
        z2,
        persp,
      );
    }

    // Soft studio radial spotlight behind avatar
    final spotRect = Rect.fromCenter(
      center: Offset(cx, cy),
      width: baseScale * 3.2,
      height: baseScale * 3.0,
    );
    canvas.drawRect(
      Offset.zero & size,
      Paint()
        ..shader = RadialGradient(
          colors: [
            primaryColor.withValues(alpha: 0.08),
            Colors.transparent,
          ],
        ).createShader(spotRect),
    );

    // Subtle 3D floor pedestal & soft contact shadow
    final floorCenter = project(const Landmark3D(0, 1.44, 0));
    canvas.drawOval(
      Rect.fromCenter(
        center: floorCenter.offset,
        width: baseScale * 1.85,
        height: baseScale * 0.36,
      ),
      Paint()..color = onSurfaceColor.withValues(alpha: 0.06),
    );
    canvas.drawOval(
      Rect.fromCenter(
        center: floorCenter.offset,
        width: baseScale * 1.85,
        height: baseScale * 0.36,
      ),
      Paint()
        ..color = onSurfaceColor.withValues(alpha: 0.12)
        ..style = PaintingStyle.stroke
        ..strokeWidth = 1.0,
    );

    // Subtle 3D wrist motion trail across the clip (only during clip playback)
    if (!mirrorHorizontal) {
      _drawMotionTrail(canvas, project, isLeft: false, color: const Color(0xFFF59E0B));
      _drawMotionTrail(canvas, project, isLeft: true, color: const Color(0xFF0EA5E9));
    }

    // Collect drawable 3D primitives and sort back-to-front by depth (Z-sorting)
    final drawables = <({double depth, VoidCallback draw})>[];

    // --- 1. VOLUMETRIC 3D TORSO (6-face shaded prism, solid from Front, 3/4 & Profile) ---
    const chestFrontZ = -0.20;
    const chestBackZ = 0.18;
    const hipFrontZ = -0.15;
    const hipBackZ = 0.14;

    Landmark3D offsetZ(Landmark3D p, double dz) => Landmark3D(p.x, p.y, p.z + dz);

    final lsF = project(offsetZ(pose.leftShoulder, chestFrontZ));
    final rsF = project(offsetZ(pose.rightShoulder, chestFrontZ));
    final lhF = project(offsetZ(pose.leftHip, hipFrontZ));
    final rhF = project(offsetZ(pose.rightHip, hipFrontZ));

    final lsB = project(offsetZ(pose.leftShoulder, chestBackZ));
    final rsB = project(offsetZ(pose.rightShoulder, chestBackZ));
    final lhB = project(offsetZ(pose.leftHip, hipBackZ));
    final rhB = project(offsetZ(pose.rightHip, hipBackZ));

    final hslBase = HSLColor.fromColor(primaryColor);
    final torsoFrontTop = hslBase
        .withLightness((hslBase.lightness + 0.08).clamp(0.0, 0.92))
        .toColor();
    final torsoFrontBot = primaryColor;
    final torsoSideColor = hslBase
        .withLightness((hslBase.lightness - 0.10).clamp(0.08, 0.85))
        .toColor();
    final torsoBackColor = hslBase
        .withLightness((hslBase.lightness - 0.15).clamp(0.06, 0.80))
        .toColor();
    final torsoTopColor = hslBase
        .withLightness((hslBase.lightness + 0.14).clamp(0.0, 0.95))
        .toColor();

    void addQuadFace(
      List<_ProjectedPoint> pts,
      Color topCol,
      Color botCol, {
      double depthBias = 0.0,
    }) {
      final avgZ =
          pts.fold<double>(0.0, (s, p) => s + p.depth) / pts.length + depthBias;
      drawables.add((
        depth: avgZ,
        draw: () {
          final path = Path()
            ..moveTo(pts[0].offset.dx, pts[0].offset.dy)
            ..lineTo(pts[1].offset.dx, pts[1].offset.dy)
            ..lineTo(pts[2].offset.dx, pts[2].offset.dy)
            ..lineTo(pts[3].offset.dx, pts[3].offset.dy)
            ..close();
          final bounds = path.getBounds();
          canvas.drawPath(
            path,
            Paint()
              ..shader = LinearGradient(
                begin: Alignment.topLeft,
                end: Alignment.bottomRight,
                colors: [topCol, botCol],
              ).createShader(
                bounds.isEmpty ? const Rect.fromLTWH(0, 0, 1, 1) : bounds,
              ),
          );
          canvas.drawPath(
            path,
            Paint()
              ..color = torsoBackColor.withValues(alpha: 0.45)
              ..style = PaintingStyle.stroke
              ..strokeWidth = 1.0
              ..strokeJoin = StrokeJoin.round,
          );
        },
      ));
    }

    // Back, left ribcage, right ribcage, top collarbone cap, front chest
    addQuadFace([lsB, rsB, rhB, lhB], torsoBackColor, torsoBackColor, depthBias: 0.02);
    addQuadFace([lsF, lsB, lhB, lhF], torsoSideColor, torsoBackColor);
    addQuadFace([rsB, rsF, rhF, rhB], torsoSideColor, torsoBackColor);
    addQuadFace([lsF, rsF, rsB, lsB], torsoTopColor, torsoFrontTop);
    addQuadFace([lsF, rsF, rhF, lhF], torsoFrontTop, torsoFrontBot, depthBias: -0.01);

    // Rounded 3D shoulder deltoid joints (connect torso smoothly to upper arms)
    void addShoulderJoint(Landmark3D sh, Color color) {
      final p = project(sh);
      final r = baseScale * 0.155 * p.scale;
      drawables.add((
        depth: p.depth - 0.03,
        draw: () {
          canvas.drawCircle(
            p.offset,
            r,
            Paint()
              ..shader = RadialGradient(
                center: const Alignment(-0.35, -0.35),
                colors: [
                  Color.lerp(color, Colors.white, 0.28)!,
                  color,
                  Color.lerp(color, Colors.black, 0.22)!,
                ],
              ).createShader(Rect.fromCircle(center: p.offset, radius: r)),
          );
        },
      ));
    }

    addShoulderJoint(pose.leftShoulder, const Color(0xFF0284C7));
    addShoulderJoint(pose.rightShoulder, const Color(0xFFEA580C));

    // --- 2. ANATOMICAL NECK + SCULPTED 3D HEAD WITH EXPRESSIVE RNM FACE ---
    const skinLight = Color(0xFFFDE6D8);
    const skinMid = Color(0xFFF2C6AC);
    const skinShadow = Color(0xFFD69F82);
    const hairDark = Color(0xFF1E293B);
    const hairHighlight = Color(0xFF334155);

    final neckBase = project(const Landmark3D(0.0, -0.02, -0.01));
    final headCenter3D =
        Landmark3D(pose.nose.x, pose.nose.y + 0.03, pose.nose.z + 0.07);
    final headCenter = project(headCenter3D);

    // Neck cylinder
    drawables.add((
      depth: (neckBase.depth + headCenter.depth) * 0.5 + 0.05,
      draw: () {
        _drawTaperedLimb(
          canvas,
          neckBase.offset,
          headCenter.offset + Offset(0, baseScale * 0.14 * headCenter.scale),
          baseScale * 0.14 * neckBase.scale,
          baseScale * 0.115 * headCenter.scale,
          skinMid,
          skinShadow,
        );
      },
    ));

    // Side ears (appear organically in 3/4 and Profile views)
    for (final earSign in [-1.0, 1.0]) {
      final earPt = project(
        Landmark3D(
          headCenter3D.x + 0.27 * earSign,
          headCenter3D.y + 0.02,
          headCenter3D.z + 0.02,
        ),
      );
      drawables.add((
        depth: earPt.depth + 0.03,
        draw: () {
          final er = baseScale * 0.075 * earPt.scale;
          canvas.drawOval(
            Rect.fromCenter(
              center: earPt.offset,
              width: er * 1.25,
              height: er * 1.75,
            ),
            Paint()..color = skinShadow,
          );
        },
      ));
    }

    // Sculpted 3D Head + stylized hair cap + RNM facial features
    drawables.add((
      depth: headCenter.depth,
      draw: () {
        final rx = baseScale * 0.275 * headCenter.scale;
        final ry = baseScale * 0.315 * headCenter.scale;
        final headRect = Rect.fromCenter(
          center: headCenter.offset,
          width: rx * 2,
          height: ry * 2,
        );

        // Head sphere with warm 3D studio shading
        canvas.drawOval(
          headRect,
          Paint()
            ..shader = const RadialGradient(
              center: Alignment(-0.32, -0.35),
              radius: 0.95,
              colors: [skinLight, skinMid, skinShadow],
              stops: [0.0, 0.58, 1.0],
            ).createShader(headRect),
        );

        // Stylized sleek hair crown
        final hairRect = Rect.fromCenter(
          center: headCenter.offset + Offset(0, -ry * 0.12),
          width: rx * 2.06,
          height: ry * 1.88,
        );
        final hairPath = Path()
          ..addArc(hairRect, math.pi * 1.05, math.pi * 0.90)
          ..quadraticBezierTo(
            headCenter.offset.dx + rx * 0.35,
            headCenter.offset.dy - ry * 0.38,
            headCenter.offset.dx - rx * 0.98,
            headCenter.offset.dy - ry * 0.22,
          )
          ..close();
        canvas.drawPath(
          hairPath,
          Paint()
            ..shader = const LinearGradient(
              begin: Alignment.topLeft,
              end: Alignment.bottomRight,
              colors: [hairHighlight, hairDark],
            ).createShader(hairRect),
        );

        // Soft rim outline
        canvas.drawOval(
          headRect,
          Paint()
            ..color = skinShadow.withValues(alpha: 0.55)
            ..style = PaintingStyle.stroke
            ..strokeWidth = 1.2,
        );

        // Draw facial RNM cues if avatar is facing roughly toward viewer
        if (orbitYaw.abs() < 1.38) {
          final effHeadYaw = mirrorHorizontal ? -pose.headYaw : pose.headYaw;
          final faceShiftX =
              math.sin(orbitYaw + effHeadYaw * 0.7) * rx * 0.46;
          final faceShiftY = pose.headPitch * ry * 0.22;
          final fc = headCenter.offset + Offset(faceShiftX, faceShiftY);
          final faceScaleX = math.cos(orbitYaw * 0.65).clamp(0.45, 1.0);

          // Eyebrows (RNM: raised vs furrowed)
          final browPaint = Paint()
            ..color = hairDark
            ..strokeWidth = 2.6 * headCenter.scale
            ..strokeCap = StrokeCap.round;
          final browY = fc.dy - ry * (0.20 + pose.browRaise * 0.09);
          final tilt = pose.browRaise * ry * 0.08;
          canvas.drawLine(
            Offset(fc.dx - rx * 0.42 * faceScaleX, browY + tilt),
            Offset(fc.dx - rx * 0.12 * faceScaleX, browY - tilt),
            browPaint,
          );
          canvas.drawLine(
            Offset(fc.dx + rx * 0.12 * faceScaleX, browY - tilt),
            Offset(fc.dx + rx * 0.42 * faceScaleX, browY + tilt),
            browPaint,
          );

          // Eyes with subtle white catchlights
          final eyePaint = Paint()..color = const Color(0xFF0F172A);
          final catchPaint = Paint()..color = Colors.white;
          final eyeR = rx * 0.092;
          for (final s in [-1.0, 1.0]) {
            final ec = Offset(fc.dx + s * rx * 0.25 * faceScaleX, fc.dy - ry * 0.01);
            canvas.drawCircle(ec, eyeR, eyePaint);
            canvas.drawCircle(
              ec + Offset(-eyeR * 0.28, -eyeR * 0.28),
              eyeR * 0.34,
              catchPaint,
            );
          }

          // Subtle nose accent
          canvas.drawLine(
            Offset(fc.dx, fc.dy + ry * 0.05),
            Offset(fc.dx + (orbitYaw * 0.14) * rx, fc.dy + ry * 0.18),
            Paint()
              ..color = skinShadow.withValues(alpha: 0.75)
              ..strokeWidth = 1.6
              ..strokeCap = StrokeCap.round,
          );

          // Mouth (expressive smile / sad / open mouth RNM)
          final my = fc.dy + ry * 0.36;
          final mw = rx * 0.28 * faceScaleX;
          if (pose.mouthOpen > 0.22) {
            final mh = ry * (0.08 + pose.mouthOpen * 0.18);
            canvas.drawOval(
              Rect.fromCenter(center: Offset(fc.dx, my), width: mw * 1.45, height: mh),
              Paint()..color = const Color(0xFF7F1D1D),
            );
          } else {
            final mouthPath = Path()
              ..moveTo(fc.dx - mw, my)
              ..quadraticBezierTo(
                fc.dx,
                my + pose.smile * ry * 0.22,
                fc.dx + mw,
                my,
              );
            canvas.drawPath(
              mouthPath,
              Paint()
                ..color = const Color(0xFF7C2D12)
                ..style = PaintingStyle.stroke
                ..strokeWidth = 2.3 * headCenter.scale
                ..strokeCap = StrokeCap.round,
            );
          }
        }
      },
    ));

    // --- 3. TAPERED SHADED 3D ARMS ---
    void addLimb(
      Landmark3D a3,
      Landmark3D b3,
      double startRadius,
      double endRadius,
      Color baseColor,
      Color darkColor,
    ) {
      final pa = project(a3);
      final pb = project(b3);
      drawables.add((
        depth: (pa.depth + pb.depth) * 0.5,
        draw: () {
          _drawTaperedLimb(
            canvas,
            pa.offset,
            pb.offset,
            startRadius * pa.scale,
            endRadius * pb.scale,
            baseColor,
            darkColor,
          );
          // Smooth rounded elbow/joint sphere
          final jr = endRadius * 0.92 * pb.scale;
          canvas.drawCircle(
            pb.offset,
            jr,
            Paint()..color = baseColor,
          );
        },
      ));
    }

    final armScale = baseScale * 0.088;
    // Left arm (cool ocean blue)
    addLimb(
      pose.leftShoulder,
      pose.leftElbow,
      armScale * 1.15,
      armScale * 0.92,
      const Color(0xFF0284C7),
      const Color(0xFF0369A1),
    );
    addLimb(
      pose.leftElbow,
      pose.leftWrist,
      armScale * 0.88,
      armScale * 0.68,
      const Color(0xFF38BDF8),
      const Color(0xFF0284C7),
    );
    // Right arm (warm amber-coral, dominant hand stands out cleanly)
    addLimb(
      pose.rightShoulder,
      pose.rightElbow,
      armScale * 1.15,
      armScale * 0.92,
      const Color(0xFFEA580C),
      const Color(0xFFC2410C),
    );
    addLimb(
      pose.rightElbow,
      pose.rightWrist,
      armScale * 0.88,
      armScale * 0.68,
      const Color(0xFFFB923C),
      const Color(0xFFEA580C),
    );

    // --- 4. VOLUMETRIC 21-POINT 3D HANDS (filled palm + tapered solid fingers) ---
    void addHand(
      List<Landmark3D> hand,
      Color fillColor,
      Color shadeColor,
      Color outlineColor,
    ) {
      if (hand.length < 21) return;
      final proj = hand.map(project).toList(growable: false);
      final avgZ = proj.fold<double>(0.0, (s, p) => s + p.depth) / proj.length;
      drawables.add((
        depth: avgZ - 0.06,
        draw: () {
          // Solid shaded 3D palm polygon (wrist -> 1 -> 5 -> 9 -> 13 -> 17)
          final palmPath = Path()
            ..moveTo(proj[0].offset.dx, proj[0].offset.dy)
            ..lineTo(proj[1].offset.dx, proj[1].offset.dy)
            ..lineTo(proj[5].offset.dx, proj[5].offset.dy)
            ..lineTo(proj[9].offset.dx, proj[9].offset.dy)
            ..lineTo(proj[13].offset.dx, proj[13].offset.dy)
            ..lineTo(proj[17].offset.dx, proj[17].offset.dy)
            ..close();
          final palmBounds = palmPath.getBounds();
          canvas.drawPath(
            palmPath,
            Paint()
              ..shader = LinearGradient(
                begin: Alignment.topLeft,
                end: Alignment.bottomRight,
                colors: [fillColor, shadeColor],
              ).createShader(
                palmBounds.isEmpty ? const Rect.fromLTWH(0, 0, 1, 1) : palmBounds,
              ),
          );
          canvas.drawPath(
            palmPath,
            Paint()
              ..color = outlineColor
              ..style = PaintingStyle.stroke
              ..strokeWidth = 1.3
              ..strokeJoin = StrokeJoin.round,
          );

          // Tapered volumetric 3D finger phalanges (sorted slightly by depth)
          final fingerBaseR = baseScale * 0.036;
          for (int f = 0; f < _fingerChains.length; f++) {
            final chain = _fingerChains[f];
            final thumbBoost = f == 0 ? 1.18 : 1.0;
            for (int seg = 0; seg < chain.length - 1; seg++) {
              final a = proj[chain[seg]];
              final b = proj[chain[seg + 1]];
              final t0 = 1.0 - seg * 0.16;
              final t1 = 1.0 - (seg + 1) * 0.16;
              final r0 = fingerBaseR * thumbBoost * t0 * a.scale;
              final r1 = fingerBaseR * thumbBoost * t1 * b.scale;

              // Crisp dark rim for readability when hand crosses torso/face
              canvas.drawLine(
                a.offset,
                b.offset,
                Paint()
                  ..color = outlineColor
                  ..strokeWidth = (r0 + r1) + 1.6
                  ..strokeCap = StrokeCap.round,
              );
              // Lit volumetric finger segment
              canvas.drawLine(
                a.offset,
                b.offset,
                Paint()
                  ..color = seg >= chain.length - 2 ? fillColor : shadeColor
                  ..strokeWidth = (r0 + r1)
                  ..strokeCap = StrokeCap.round,
              );
            }
          }
        },
      ));
    }

    addHand(
      pose.leftHand,
      const Color(0xFF7DD3FC),
      const Color(0xFF38BDF8),
      const Color(0xFF0369A1),
    );
    addHand(
      pose.rightHand,
      const Color(0xFFFDE047),
      const Color(0xFFF59E0B),
      const Color(0xFFB45309),
    );

    // Sort descending depth (farthest drawn first)
    drawables.sort((a, b) => b.depth.compareTo(a.depth));
    for (final item in drawables) {
      item.draw();
    }
  }

  void _drawTaperedLimb(
    Canvas canvas,
    Offset a,
    Offset b,
    double rA,
    double rB,
    Color lightColor,
    Color darkColor,
  ) {
    final dx = b.dx - a.dx;
    final dy = b.dy - a.dy;
    final len = math.sqrt(dx * dx + dy * dy);
    if (len < 0.5) {
      canvas.drawCircle(a, rA, Paint()..color = lightColor);
      return;
    }
    final nx = -dy / len;
    final ny = dx / len;

    final path = Path()
      ..moveTo(a.dx + nx * rA, a.dy + ny * rA)
      ..lineTo(b.dx + nx * rB, b.dy + ny * rB)
      ..lineTo(b.dx - nx * rB, b.dy - ny * rB)
      ..lineTo(a.dx - nx * rA, a.dy - ny * rA)
      ..close();

    final bounds = path.getBounds();
    final fillPaint = Paint()
      ..shader = LinearGradient(
        begin: Alignment.topLeft,
        end: Alignment.bottomRight,
        colors: [
          Color.lerp(lightColor, Colors.white, 0.18)!,
          lightColor,
          darkColor,
        ],
      ).createShader(
        bounds.isEmpty ? const Rect.fromLTWH(0, 0, 1, 1) : bounds,
      );

    canvas.drawPath(path, fillPaint);
    canvas.drawCircle(a, rA, Paint()..color = lightColor);
    canvas.drawCircle(b, rB, Paint()..color = darkColor);

    // Subtle specular highlight along top-left edge
    canvas.drawLine(
      Offset(a.dx + nx * rA * 0.45, a.dy + ny * rA * 0.45),
      Offset(b.dx + nx * rB * 0.45, b.dy + ny * rB * 0.45),
      Paint()
        ..color = Colors.white.withValues(alpha: 0.25)
        ..strokeWidth = math.max(1.2, rB * 0.28)
        ..strokeCap = StrokeCap.round,
    );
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
      final a = project(
        isLeft ? clip.frames[i - 1].leftWrist : clip.frames[i - 1].rightWrist,
      );
      final b = project(
        isLeft ? clip.frames[i].leftWrist : clip.frames[i].rightWrist,
      );
      final frac = i / math.max(1, maxIdx);
      canvas.drawLine(
        a.offset,
        b.offset,
        Paint()
          ..color = color.withValues(alpha: 0.07 + 0.26 * frac)
          ..strokeWidth = 1.2 + 1.8 * frac
          ..strokeCap = StrokeCap.round,
      );
    }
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
