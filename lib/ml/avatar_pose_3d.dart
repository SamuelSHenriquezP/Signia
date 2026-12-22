import 'dart:math' as math;

import '../camera/hand_depth.dart';
import '../camera/holistic_frame.dart';
import '../features/holistic_constants.dart';

/// Millisecond-accurate 3D skeletal pose for the interactive [HumanoidAvatar3D]
/// and bidirectional Avatar <-> Machine training.
///
/// All coordinates live in a canonical body-centered 3D coordinate system:
/// - Origin `(0, 0, 0)` is the midpoint between shoulders.
/// - Unit `1.0` equals shoulder width.
/// - `+X` points to the avatar's anatomical left (viewer's right when facing front).
/// - `+Y` points downward (matching image/MediaPipe Y).
/// - `+Z` points away from the viewer (negative Z is forward toward the camera).
class AvatarPose3D {
  /// Relative timestamp in milliseconds from the start of the clip.
  final int timestampMs;

  final Landmark3D nose;
  final Landmark3D leftShoulder;
  final Landmark3D rightShoulder;
  final Landmark3D leftElbow;
  final Landmark3D rightElbow;
  final Landmark3D leftWrist;
  final Landmark3D rightWrist;
  final Landmark3D leftHip;
  final Landmark3D rightHip;

  /// Optional 21-point hands in the same shoulder-normalized 3D space.
  final List<Landmark3D> leftHand;
  final List<Landmark3D> rightHand;

  /// Non-manual facial cues (RNM)
  final double leftTempleContact;
  final double rightTempleContact;
  final double headPitch; // -1..1
  final double headYaw; // -1..1
  final double headRoll; // -1..1
  final double browRaise; // -1 (furrowed) .. +1 (raised)
  final double smile; // -1 (sad) .. +1 (happy)
  final double mouthOpen; // 0..1

  const AvatarPose3D({
    this.timestampMs = 0,
    required this.nose,
    required this.leftShoulder,
    required this.rightShoulder,
    required this.leftElbow,
    required this.rightElbow,
    required this.leftWrist,
    required this.rightWrist,
    required this.leftHip,
    required this.rightHip,
    this.leftHand = const [],
    this.rightHand = const [],
    this.leftTempleContact = 0,
    this.rightTempleContact = 0,
    this.headPitch = 0.0,
    this.headYaw = 0.0,
    this.headRoll = 0.0,
    this.browRaise = 0.0,
    this.smile = 0.15,
    this.mouthOpen = 0.08,
  });

  static AvatarPose3D neutral({
    int timestampMs = 0,
    double browRaise = 0.0,
    double smile = 0.15,
    double mouthOpen = 0.08,
    double headYaw = 0.0,
    double headPitch = 0.0,
  }) {
    return AvatarPose3D(
      timestampMs: timestampMs,
      nose: const Landmark3D(0.0, -0.58, -0.10),
      leftShoulder: const Landmark3D(0.50, 0.0, 0.0),
      rightShoulder: const Landmark3D(-0.50, 0.0, 0.0),
      leftElbow: const Landmark3D(0.68, 0.62, -0.05),
      rightElbow: const Landmark3D(-0.68, 0.62, -0.05),
      leftWrist: const Landmark3D(0.52, 1.05, -0.18),
      rightWrist: const Landmark3D(-0.52, 1.05, -0.18),
      leftHip: const Landmark3D(0.34, 1.32, 0.0),
      rightHip: const Landmark3D(-0.34, 1.32, 0.0),
      leftHand: buildProceduralHand(
        const Landmark3D(0.52, 1.05, -0.18),
        isLeft: true,
        curl: 0.25,
      ),
      rightHand: buildProceduralHand(
        const Landmark3D(-0.52, 1.05, -0.18),
        isLeft: false,
        curl: 0.25,
      ),
      browRaise: browRaise,
      smile: smile,
      mouthOpen: mouthOpen,
      headYaw: headYaw,
      headPitch: headPitch,
    );
  }

  /// Extracts a normalized 3D avatar pose directly from a live [HolisticFrame]
  /// preserving its exact millisecond timestamp.
  factory AvatarPose3D.fromHolisticFrame(
    HolisticFrame frame, {
    int? relativeTimestampMs,
  }) {
    final ts = relativeTimestampMs ?? frame.timestampMs;
    if (!frame.hasPose && !frame.hasAnyHand) {
      return AvatarPose3D.neutral(timestampMs: ts);
    }
    final aspect = frame.aspectRatio;
    final outline = frame.outline;
    // Match official LSC reference clip scaling: Pose Z uses ~0.42 depth gain
    Landmark3D iso(Landmark3D p) => Landmark3D(p.x * aspect, p.y, p.z * 0.42);

    // A hand-only detection can still animate the arms. Invisible joints
    // select the same elbow and wrist fallbacks as an occluded body.
    final pose = frame.hasPose
        ? frame.pose
        : List.filled(33, const PoseLandmark(0, 0, 0, visibility: 0));
    final rawLSh = pose[11];
    final rawRSh = pose[12];
    final lSh = iso(rawLSh);
    final rSh = iso(rawRSh);
    final shouldersOk = rawLSh.visibility > 0.40 &&
        rawRSh.visibility > 0.40 &&
        rawLSh.y > 0.04 &&
        rawLSh.y < 0.98 &&
        rawRSh.y > 0.04 &&
        rawRSh.y < 0.98;

    Landmark3D mid;
    double sw;
    // Deterministic anatomical orientation (never flip on noisy earDx!)
    const double xFlip = 1.0;
    if (!shouldersOk && outline != null) {
      sw = (outline.width * aspect * 2.5).clamp(0.12, 1.20);
      mid = Landmark3D(outline.centerX * aspect, outline.eyeY + sw * 0.62, 0);
    } else if (!frame.hasPose) {
      mid = Landmark3D(0.5 * aspect, 0.72, 0);
      sw = 0.60 * aspect;
    } else if (shouldersOk) {
      mid = (lSh + rSh) * 0.5;
      final dx = lSh.x - rSh.x;
      final dy = lSh.y - rSh.y;
      sw = math.max(math.sqrt(dx * dx + dy * dy), 0.08).clamp(0.08, 1.10);
    } else {
      // Close-up fallback from head/ears/eyes so the 3D avatar stays rock-steady
      final nose = iso(frame.pose[0]);
      final lEar = iso(frame.pose[7]);
      final rEar = iso(frame.pose[8]);
      final earDist = math.sqrt(
        math.pow(lEar.x - rEar.x, 2) + math.pow(lEar.y - rEar.y, 2),
      );
      sw = math.max(earDist * 3.05, 0.24 * aspect).clamp(0.12, 1.10);
      mid = Landmark3D(nose.x, nose.y + sw * 0.56, nose.z + sw * 0.12);
    }

    Landmark3D clampBody(Landmark3D v) => Landmark3D(
          v.x.clamp(-1.45, 1.45),
          v.y.clamp(-1.05, 1.45),
          v.z.clamp(-1.15, 0.35),
        );

    Landmark3D norm(Landmark3D p) {
      final v = (iso(p) - mid) / sw;
      return clampBody(Landmark3D(v.x * xFlip, v.y, v.z));
    }

    // MediaPipe HandLandmarker Z is wrist-relative (hand[0].z ≈ 0.0):
    // anchor all 21 hand landmarks to a clean clamped wrist Z so live imitation
    // places hands smoothly in front of the avatar's body (never behind or exploding!)
    List<Landmark3D> normHandAnchored(
      List<Landmark3D> rawHand,
      Landmark3D anchorWrist,
    ) {
      final wRawZ = rawHand[0].z;
      final depth = HandDepth.measure(frame,
          left: identical(rawHand, frame.leftHand));
      final safeAnchorZ = depth?.avatarZ ?? anchorWrist.z.clamp(-1.4, -0.14);
      // Retarget the knuckles relative to the measured temple and eye line.
      // Translate the whole hand so finger angles and wrist motion survive.
      double shiftX = 0, shiftY = 0;
      if (outline != null) {
        final palm = rawHand[9];
        final gap = outline.gap(palm);
        final dy = (palm.y - outline.eyeY) / outline.height;
        final blend = ((1.05 - dy.abs()) * 2.2).clamp(0.0, 1.0) *
            ((1.4 - gap) * 1.8).clamp(0.0, 1.0);
        final x = (palm.x - outline.centerX) / outline.width;
        // GLB eyes are 0.78 shoulder widths above the shoulders.
        shiftX = (x * 0.72 - (palm.x * aspect - mid.x) / sw)
                .clamp(-0.5, 0.5) * blend;
        shiftY = (-0.78 + dy * 0.90 - (palm.y - mid.y) / sw)
                .clamp(-0.5, 0.5) * blend;
      }
      return rawHand.map((hp) {
        final vx = (((hp.x * aspect) - mid.x) / sw + shiftX).clamp(-1.8, 1.8);
        final vy = ((hp.y - mid.y) / sw + shiftY).clamp(-1.85, 1.55);
        final vz = (safeAnchorZ + ((hp.z - wRawZ) * aspect / sw) * 0.65)
            .clamp(-1.85, 0.25);
        return Landmark3D(vx, vy, vz);
      }).toList(growable: false);
    }

    final lHipRaw = pose[23];
    final rHipRaw = pose[24];
    final hipsVisible = lHipRaw.visibility > 0.35 && rHipRaw.visibility > 0.35;

    final poseLs = shouldersOk ? norm(rawLSh) : const Landmark3D(0.50, 0.0, 0.0);
    final poseRs = shouldersOk ? norm(rawRSh) : const Landmark3D(-0.50, 0.0, 0.0);
    final poseLw = pose[15].visibility > 0.40
        ? norm(pose[15])
        : const Landmark3D(0.56, 1.05, -0.18);
    final poseRw = pose[16].visibility > 0.40
        ? norm(pose[16])
        : const Landmark3D(-0.56, 1.05, -0.18);

    final leftHand = frame.hasLeftHand
        ? normHandAnchored(frame.leftHand, poseLw)
        : const <Landmark3D>[];
    final rightHand = frame.hasRightHand
        ? normHandAnchored(frame.rightHand, poseRw)
        : const <Landmark3D>[];

    // Compute contact before retargeting, using the real fingertip and
    // temple. Do not decide handedness again in avatar coordinates.
    double templeContact(List<Landmark3D> hand, double side) {
      if (outline == null || hand.length < 21) return 0;
      final tip = hand[8];
      if ((tip.x - outline.centerX) * side < 0 ||
          hand[9].y >= hand[0].y || tip.y >= hand[6].y) {
        return 0;
      }
      final gap = outline.gap(tip);
      final dy = (tip.y - outline.eyeY) / outline.height;
      final horizontal = (1.7 - gap.abs() * 6).clamp(0.0, 1.0);
      final vertical = (1.7 - (dy + 0.1).abs() * 5).clamp(0.0, 1.0);
      return horizontal * vertical;
    }

    // If a hand is NOT visible, relax that arm calmly instead of feeding hallucinated offscreen pose wrists
    final finalLw = leftHand.isNotEmpty
        ? leftHand[0]
        : const Landmark3D(0.56, 1.05, -0.18);
    final finalRw = rightHand.isNotEmpty
        ? rightHand[0]
        : const Landmark3D(-0.56, 1.05, -0.18);

    // Synthesize clean anatomical elbow when close-up elbows are offscreen
    final finalLe = shouldersOk && pose[13].visibility > 0.45
        ? norm(frame.pose[13])
        : clampBody(Landmark3D(
            (poseLs.x + finalLw.x) * 0.5 + 0.28,
            math.max(poseLs.y, finalLw.y) + 0.32,
            (poseLs.z + finalLw.z) * 0.5 + 0.12,
          ));
    final finalRe = shouldersOk && pose[14].visibility > 0.45
        ? norm(frame.pose[14])
        : clampBody(Landmark3D(
            (poseRs.x + finalRw.x) * 0.5 - 0.28,
            math.max(poseRs.y, finalRw.y) + 0.32,
            (poseRs.z + finalRw.z) * 0.5 + 0.12,
          ));

    double pitch = 0.0;
    double yaw = 0.0;
    double roll = 0.0;
    double mouthOpen = 0.08;
    double browRaise = 0.0;
    double smile = 0.15;
    if (frame.hasFace) {
      final lEye = iso(frame.face[HolisticConstants.faceIdxLeftEyeOuter]);
      final rEye = iso(frame.face[HolisticConstants.faceIdxRightEyeOuter]);
      final noseTip = iso(frame.face[HolisticConstants.faceIdxNoseTip]);
      final fh = iso(frame.face[HolisticConstants.faceIdxForehead]);
      final ch = iso(frame.face[HolisticConstants.faceIdxChin]);

      final eyeVec = rEye - lEye;
      final eyeMid = (lEye + rEye) * 0.5;
      final interocular = math.max(
        math.sqrt(eyeVec.x * eyeVec.x + eyeVec.y * eyeVec.y),
        0.02,
      );
      final faceHeight = math.max((ch.y - fh.y).abs(), 0.04);

      // Crisp 2D+3D head pose: nose horizontal shift = real yaw, nose vertical ratio = real pitch
      roll = (math.atan2(eyeVec.y, eyeVec.x) * 0.85).clamp(-0.55, 0.55);
      final noseRelX = (noseTip.x - eyeMid.x) / interocular;
      yaw = (noseRelX * 1.45 * xFlip).clamp(-0.65, 0.65);
      final noseRelY = (noseTip.y - fh.y) / faceHeight;
      pitch = ((noseRelY - 0.52) * 2.2).clamp(-0.55, 0.55);

      final uLip = iso(frame.face[HolisticConstants.faceIdxLipUpperInner]);
      final lLip = iso(frame.face[HolisticConstants.faceIdxLipLowerInner]);
      final lipGap = math.sqrt(
        math.pow(uLip.x - lLip.x, 2) + math.pow(uLip.y - lLip.y, 2),
      );
      mouthOpen = ((lipGap / interocular - 0.03) * 3.4).clamp(0.0, 1.0);

      final lCorner = iso(frame.face[HolisticConstants.faceIdxLipLeftCorner]);
      final rCorner = iso(frame.face[HolisticConstants.faceIdxLipRightCorner]);
      final mouthCenterY = (uLip.y + lLip.y) * 0.5;
      final cornerLift = (mouthCenterY - (lCorner.y + rCorner.y) * 0.5) / interocular;
      smile = (cornerLift * 6.5).clamp(-1.0, 1.0);

      final eyeUp = iso(frame.face[HolisticConstants.faceIdxLeftEyeUpper1]);
      final brow = iso(frame.face[HolisticConstants.faceIdxLeftBrowMid]);
      browRaise = (((eyeUp.y - brow.y) / interocular - 0.26) * 5.2).clamp(-1.0, 1.0);
    }

    return AvatarPose3D(
      timestampMs: ts,
      nose: frame.hasPose
          ? norm(pose[0])
          : const Landmark3D(0.0, -0.58, -0.10),
      leftShoulder: poseLs,
      rightShoulder: poseRs,
      leftElbow: finalLe,
      rightElbow: finalRe,
      leftWrist: finalLw,
      rightWrist: finalRw,
      leftHip: hipsVisible ? norm(lHipRaw) : const Landmark3D(0.34, 1.32, 0.0),
      rightHip:
          hipsVisible ? norm(rHipRaw) : const Landmark3D(-0.34, 1.32, 0.0),
      leftHand: leftHand,
      rightHand: rightHand,
      leftTempleContact: templeContact(frame.leftHand, 1),
      rightTempleContact: templeContact(frame.rightHand, -1),
      headPitch: pitch,
      headYaw: yaw,
      headRoll: roll,
      browRaise: browRaise,
      smile: smile,
      mouthOpen: mouthOpen,
    );
  }

  /// Reconstructs a full [HolisticFrame] from this 3D Avatar pose so the avatar
  /// can directly feed [HolisticFeatureExtractor] and train the ML model!
  HolisticFrame toHolisticFrame({
    int? overrideTimestampMs,
    int width = 360,
    int height = 480,
    double yawRad = 0.0,
    double pitchRad = 0.0,
    double scale = 1.0,
    bool mirrorLeftRight = false,
  }) {
    final aspect = width / height;
    final sw = 0.28 * aspect * scale;
    final origin = Landmark3D(0.5 * aspect, 0.44, 0.0);

    final cosY = math.cos(yawRad);
    final sinY = math.sin(yawRad);
    final cosP = math.cos(pitchRad);
    final sinP = math.sin(pitchRad);

    Landmark3D toImg(Landmark3D p) {
      final mx = mirrorLeftRight ? -p.x : p.x;
      // 3D rotation around Y then X
      final x1 = mx * cosY - p.z * sinY;
      final z1 = mx * sinY + p.z * cosY;
      final y2 = p.y * cosP - z1 * sinP;
      final z2 = p.y * sinP + z1 * cosP;

      final wx = origin.x + x1 * sw;
      final wy = origin.y + y2 * sw;
      final wz = origin.z + z2 * sw;
      return Landmark3D(wx / aspect, wy, wz / aspect);
    }

    final pose = List<PoseLandmark>.generate(33, (_) {
      final p = toImg(const Landmark3D(0, 0, 0));
      return PoseLandmark(p.x, p.y, p.z, visibility: 0.10, presence: 0.10);
    });

    void setP(int idx, Landmark3D pt, {double vis = 0.95}) {
      final p = toImg(pt);
      pose[idx] = PoseLandmark(p.x, p.y, p.z, visibility: vis, presence: vis);
    }

    final lSh = mirrorLeftRight ? rightShoulder : leftShoulder;
    final rSh = mirrorLeftRight ? leftShoulder : rightShoulder;
    final lEl = mirrorLeftRight ? rightElbow : leftElbow;
    final rEl = mirrorLeftRight ? leftElbow : rightElbow;
    final lWr = mirrorLeftRight ? rightWrist : leftWrist;
    final rWr = mirrorLeftRight ? leftWrist : rightWrist;
    final lHp = mirrorLeftRight ? rightHip : leftHip;
    final rHp = mirrorLeftRight ? leftHip : rightHip;

    final srcLeftHand = mirrorLeftRight ? rightHand : leftHand;
    final srcRightHand = mirrorLeftRight ? leftHand : rightHand;

    final eyeSign = mirrorLeftRight ? -1.0 : 1.0;
    // Complete 33-point anatomical MediaPipe Pose layout
    setP(0, nose);
    setP(1, Landmark3D(nose.x + 0.06 * eyeSign, nose.y - 0.07, nose.z));
    setP(2, Landmark3D(nose.x + 0.11 * eyeSign, nose.y - 0.07, nose.z));
    setP(3, Landmark3D(nose.x + 0.16 * eyeSign, nose.y - 0.07, nose.z + 0.02));
    setP(4, Landmark3D(nose.x - 0.06 * eyeSign, nose.y - 0.07, nose.z));
    setP(5, Landmark3D(nose.x - 0.11 * eyeSign, nose.y - 0.07, nose.z));
    setP(6, Landmark3D(nose.x - 0.16 * eyeSign, nose.y - 0.07, nose.z + 0.02));
    setP(7, Landmark3D(nose.x + 0.22 * eyeSign, nose.y - 0.04, nose.z + 0.08));
    setP(8, Landmark3D(nose.x - 0.22 * eyeSign, nose.y - 0.04, nose.z + 0.08));
    setP(9, Landmark3D(nose.x + 0.08 * eyeSign, nose.y + 0.09, nose.z + 0.01));
    setP(10, Landmark3D(nose.x - 0.08 * eyeSign, nose.y + 0.09, nose.z + 0.01));
    setP(11, lSh);
    setP(12, rSh);
    setP(13, lEl);
    setP(14, rEl);
    setP(15, lWr);
    setP(16, rWr);
    setP(17, srcLeftHand.length >= 21 ? srcLeftHand[17] : Landmark3D(lWr.x + 0.06 * eyeSign, lWr.y + 0.08, lWr.z));
    setP(18, srcRightHand.length >= 21 ? srcRightHand[17] : Landmark3D(rWr.x - 0.06 * eyeSign, rWr.y + 0.08, rWr.z));
    setP(19, srcLeftHand.length >= 21 ? srcLeftHand[5] : Landmark3D(lWr.x - 0.04 * eyeSign, lWr.y + 0.09, lWr.z - 0.02));
    setP(20, srcRightHand.length >= 21 ? srcRightHand[5] : Landmark3D(rWr.x + 0.04 * eyeSign, rWr.y + 0.09, rWr.z - 0.02));
    setP(21, srcLeftHand.length >= 21 ? srcLeftHand[2] : Landmark3D(lWr.x - 0.06 * eyeSign, lWr.y + 0.05, lWr.z - 0.03));
    setP(22, srcRightHand.length >= 21 ? srcRightHand[2] : Landmark3D(rWr.x + 0.06 * eyeSign, rWr.y + 0.05, rWr.z - 0.03));
    setP(23, lHp);
    setP(24, rHp);
    setP(25, Landmark3D(lHp.x, lHp.y + 0.95, lHp.z), vis: 0.15);
    setP(26, Landmark3D(rHp.x, rHp.y + 0.95, rHp.z), vis: 0.15);
    for (int k = 27; k <= 32; k++) {
      final baseHip = k.isOdd ? lHp : rHp;
      setP(k, Landmark3D(baseHip.x, baseHip.y + 1.85, baseHip.z), vis: 0.05);
    }

    // Reconstruct 52-point semantic RNM face subset so exported .jsonl clips
    // retain full facial RNM geometry (head angles, browRaise, smile, mouthOpen).
    final effYaw = mirrorLeftRight ? -headYaw : headYaw;
    final face52 = _buildSyntheticFace52(
      toImg: toImg,
      eyeSign: eyeSign,
      effYaw: effYaw,
    );

    final outLeftHand = srcLeftHand.length >= 21
        ? srcLeftHand.map(toImg).toList(growable: false)
        : const <Landmark3D>[];
    final outRightHand = srcRightHand.length >= 21
        ? srcRightHand.map(toImg).toList(growable: false)
        : const <Landmark3D>[];

    return HolisticFrame(
      timestampMs: overrideTimestampMs ?? timestampMs,
      frameWidth: width,
      frameHeight: height,
      isFrontCamera: true,
      pose: pose,
      face: face52,
      leftHand: outLeftHand,
      rightHand: outRightHand,
    );
  }

  List<Landmark3D> _buildSyntheticFace52({
    required Landmark3D Function(Landmark3D) toImg,
    required double eyeSign,
    required double effYaw,
  }) {
    final pts = List<Landmark3D>.filled(52, Landmark3D.zero);
    const interoc = 0.24;
    final halfEye = interoc * 0.5;
    final yawZ = math.tan(effYaw * math.pi) * interoc * 0.5;
    final pitchZ = math.tan(headPitch * math.pi) * 0.36;

    Landmark3D fPt(double dx, double dy, double dz) => toImg(
          Landmark3D(
            nose.x + dx * eyeSign,
            nose.y + dy,
            nose.z + dz + (dx >= 0 ? yawZ : -yawZ) * 0.5,
          ),
        );

    final browOffset = 0.28 + (browRaise / 4.0);
    final eyeY = -0.07;
    final browY = eyeY - browOffset * interoc;
    // Left eyebrow (0..4) & Right eyebrow (5..9)
    for (int i = 0; i < 5; i++) {
      final t = i / 4.0;
      pts[i] = fPt(0.18 - 0.14 * t, browY, 0.01);
      pts[5 + i] = fPt(-0.04 - 0.14 * t, browY, 0.01);
    }
    // Left eye (10..15): 10=outer, 11..12=upper, 13=inner, 14..15=lower
    pts[10] = fPt(halfEye, eyeY, 0.02);
    pts[11] = fPt(halfEye * 0.72, eyeY - 0.015, 0.01);
    pts[12] = fPt(halfEye * 0.55, eyeY - 0.015, 0.01);
    pts[13] = fPt(halfEye * 0.35, eyeY, 0.01);
    pts[14] = fPt(halfEye * 0.55, eyeY + 0.015, 0.01);
    pts[15] = fPt(halfEye * 0.72, eyeY + 0.015, 0.01);

    // Right eye (16..21): 16=inner, 17..18=upper, 19=outer, 20..21=lower
    pts[16] = fPt(-halfEye * 0.35, eyeY, 0.01);
    pts[17] = fPt(-halfEye * 0.55, eyeY - 0.015, 0.01);
    pts[18] = fPt(-halfEye * 0.72, eyeY - 0.015, 0.01);
    pts[19] = fPt(-halfEye, eyeY, 0.02);
    pts[20] = fPt(-halfEye * 0.72, eyeY + 0.015, 0.01);
    pts[21] = fPt(-halfEye * 0.55, eyeY + 0.015, 0.01);

    // Nose (22..27), 25 = nose tip
    for (int i = 22; i <= 27; i++) {
      pts[i] = fPt(0.0, -0.04 + (i - 22) * 0.01, (i == 25) ? -0.03 : 0.0);
    }

    // Outer & inner lips (28..43): 28=leftCorner, 34=rightCorner, 40=upperInner, 43=lowerInner
    final mouthCenterY = 0.09;
    final lipHalfGap = (mouthOpen / 2.2) * interoc * 0.5;
    final cornerY = mouthCenterY - (smile / 5.0) * interoc;
    for (int i = 28; i <= 43; i++) {
      pts[i] = fPt(0.0, mouthCenterY, 0.01);
    }
    pts[28] = fPt(0.09, cornerY, 0.02);
    pts[34] = fPt(-0.09, cornerY, 0.02);
    pts[40] = fPt(0.0, mouthCenterY - lipHalfGap, 0.0);
    pts[43] = fPt(0.0, mouthCenterY + lipHalfGap, 0.0);

    // Forehead (44), chin (45), contour/cheeks (46..51)
    pts[44] = fPt(0.0, -0.20, 0.02 + pitchZ * 0.5);
    pts[45] = fPt(0.0, 0.22, 0.02 - pitchZ * 0.5);
    pts[46] = fPt(0.21, -0.02, 0.08);
    pts[47] = fPt(-0.21, -0.02, 0.08);
    pts[48] = fPt(0.16, 0.14, 0.06);
    pts[49] = fPt(-0.16, 0.14, 0.06);
    pts[50] = fPt(0.13, 0.03, 0.03);
    pts[51] = fPt(-0.13, 0.03, 0.03);
    return pts;
  }

  /// Smoothly interpolates between two 3D avatar poses for natural 60 FPS playback.
  static AvatarPose3D lerp(AvatarPose3D a, AvatarPose3D b, double t) {
    final u = t.clamp(0.0, 1.0);
    Landmark3D lp(Landmark3D p1, Landmark3D p2) => Landmark3D(
          p1.x + (p2.x - p1.x) * u,
          p1.y + (p2.y - p1.y) * u,
          p1.z + (p2.z - p1.z) * u,
        );
    List<Landmark3D> lh(List<Landmark3D> h1, List<Landmark3D> h2) {
      if (h1.length == 21 && h2.length == 21) {
        return List<Landmark3D>.generate(
          21,
          (i) => lp(h1[i], h2[i]),
          growable: false,
        );
      }
      return u < 0.5 ? h1 : h2;
    }

    return AvatarPose3D(
      timestampMs: (a.timestampMs + (b.timestampMs - a.timestampMs) * u).round(),
      nose: lp(a.nose, b.nose),
      leftShoulder: lp(a.leftShoulder, b.leftShoulder),
      rightShoulder: lp(a.rightShoulder, b.rightShoulder),
      leftElbow: lp(a.leftElbow, b.leftElbow),
      rightElbow: lp(a.rightElbow, b.rightElbow),
      leftWrist: lp(a.leftWrist, b.leftWrist),
      rightWrist: lp(a.rightWrist, b.rightWrist),
      leftHip: lp(a.leftHip, b.leftHip),
      rightHip: lp(a.rightHip, b.rightHip),
      leftHand: lh(a.leftHand, b.leftHand),
      rightHand: lh(a.rightHand, b.rightHand),
      leftTempleContact: a.leftTempleContact + (b.leftTempleContact - a.leftTempleContact) * u,
      rightTempleContact: a.rightTempleContact + (b.rightTempleContact - a.rightTempleContact) * u,
      headPitch: a.headPitch + (b.headPitch - a.headPitch) * u,
      headYaw: a.headYaw + (b.headYaw - a.headYaw) * u,
      headRoll: a.headRoll + (b.headRoll - a.headRoll) * u,
      browRaise: a.browRaise + (b.browRaise - a.browRaise) * u,
      smile: a.smile + (b.smile - a.smile) * u,
      mouthOpen: a.mouthOpen + (b.mouthOpen - a.mouthOpen) * u,
    );
  }

  /// Generates a realistic 21-point procedural 3D hand around [wrist] with
  /// full 3D palm orientation (`palmYawRad`, `palmPitchRad`, `palmRollRad`).
  static List<Landmark3D> buildProceduralHand(
    Landmark3D wrist, {
    required bool isLeft,
    double curl = 0.15,
    double spread = 0.35,
    bool indexOnly = false,
    double palmYawRad = 0.0,
    double palmPitchRad = 0.0,
    double palmRollRad = 0.0,
  }) {
    final pts = List<Landmark3D>.filled(21, wrist);
    final signX = isLeft ? 1.0 : -1.0;
    const offsets = [-0.42, -0.20, 0.0, 0.20, 0.38];
    const lengths = [0.24, 0.34, 0.37, 0.34, 0.27];

    final cy = math.cos(palmYawRad), sy = math.sin(palmYawRad);
    final cp = math.cos(palmPitchRad), sp = math.sin(palmPitchRad);
    final cr = math.cos(palmRollRad), sr = math.sin(palmRollRad);

    Landmark3D rotLocal(double lx, double ly, double lz) {
      // Roll (Z) -> Pitch (X) -> Yaw (Y)
      final x1 = lx * cr - ly * sr;
      final y1 = lx * sr + ly * cr;
      final y2 = y1 * cp - lz * sp;
      final z2 = y1 * sp + lz * cp;
      final x3 = x1 * cy + z2 * sy;
      final z3 = -x1 * sy + z2 * cy;
      return Landmark3D(wrist.x + x3, wrist.y + y2, wrist.z + z3);
    }

    for (int f = 0; f < 5; f++) {
      final fCurl = indexOnly ? (f == 1 ? 0.04 : 0.94) : curl;
      final baseX = signX * offsets[f] * 0.24 * (0.75 + 0.55 * spread);
      final fLen = lengths[f];
      for (int j = 0; j < 4; j++) {
        final idx = 1 + f * 4 + j;
        final frac = (j + 1) / 4.0;
        final extension = 1.0 - fCurl;
        final reachY = j == 0
            ? fLen * 0.34
            : fLen * (0.34 + 0.66 * (j / 3.0) * (extension - 0.55 * fCurl));
        final curlZ =
            j == 0 ? 0.0 : -fLen * 0.32 * fCurl * math.sin(frac * math.pi);
        final thumbTuckX = (f == 0 && j > 0) ? -baseX * 0.85 * fCurl : 0.0;
        pts[idx] = rotLocal(
          baseX * (1.0 + 0.25 * spread * frac) + thumbTuckX,
          -math.max(0.04, reachY),
          curlZ,
        );
      }
    }
    return pts;
  }

  Map<String, dynamic> toJson() => {
        't': timestampMs,
        'n': nose.toJson(),
        'ls': leftShoulder.toJson(),
        'rs': rightShoulder.toJson(),
        'le': leftElbow.toJson(),
        're': rightElbow.toJson(),
        'lw': leftWrist.toJson(),
        'rw': rightWrist.toJson(),
        'lh': leftHip.toJson(),
        'rh': rightHip.toJson(),
        'lhand': leftHand.map((e) => e.toJson()).toList(),
        'rhand': rightHand.map((e) => e.toJson()).toList(),
        if (leftTempleContact > 0) 'ltc': leftTempleContact,
        if (rightTempleContact > 0) 'rtc': rightTempleContact,
        'hp': headPitch,
        'hy': headYaw,
        'hr': headRoll,
        'br': browRaise,
        'sm': smile,
        'mo': mouthOpen,
      };

  factory AvatarPose3D.fromJson(Map<String, dynamic> j) => AvatarPose3D(
        timestampMs: (j['t'] as num?)?.toInt() ?? 0,
        nose: Landmark3D.fromJson(j['n'] as List),
        leftShoulder: Landmark3D.fromJson(j['ls'] as List),
        rightShoulder: Landmark3D.fromJson(j['rs'] as List),
        leftElbow: Landmark3D.fromJson(j['le'] as List),
        rightElbow: Landmark3D.fromJson(j['re'] as List),
        leftWrist: Landmark3D.fromJson(j['lw'] as List),
        rightWrist: Landmark3D.fromJson(j['rw'] as List),
        leftHip: Landmark3D.fromJson(j['lh'] as List),
        rightHip: Landmark3D.fromJson(j['rh'] as List),
        leftHand: (j['lhand'] as List? ?? const [])
            .map((e) => Landmark3D.fromJson(e as List))
            .toList(growable: false),
        rightHand: (j['rhand'] as List? ?? const [])
            .map((e) => Landmark3D.fromJson(e as List))
            .toList(growable: false),
        leftTempleContact: (j['ltc'] as num?)?.toDouble() ?? 0,
        rightTempleContact: (j['rtc'] as num?)?.toDouble() ?? 0,
        headPitch: (j['hp'] as num?)?.toDouble() ?? 0.0,
        headYaw: (j['hy'] as num?)?.toDouble() ?? 0.0,
        headRoll: (j['hr'] as num?)?.toDouble() ?? 0.0,
        browRaise: (j['br'] as num?)?.toDouble() ?? 0.0,
        smile: (j['sm'] as num?)?.toDouble() ?? 0.15,
        mouthOpen: (j['mo'] as num?)?.toDouble() ?? 0.08,
      );
}

/// Marks the millisecond range of a single sign inside a concatenated 3D phrase clip.
class AvatarSegmentMarker {
  final String label;
  final int startMs;
  final int endMs;

  const AvatarSegmentMarker({
    required this.label,
    required this.startMs,
    required this.endMs,
  });
}

/// A millisecond-accurate 3D pose sequence playable by [HumanoidAvatar3D]
/// and convertible directly into ML training samples via [AvatarToMachineTrainer].
class AvatarClip3D {
  final String label;
  final String sourceTag;
  final List<AvatarPose3D> frames;
  final List<AvatarSegmentMarker> segments;

  const AvatarClip3D({
    required this.label,
    required this.sourceTag,
    required this.frames,
    this.segments = const [],
  });

  /// Returns the sign label active at [elapsedMs] when playing a multi-sign sequence.
  String activeLabelAt(double elapsedMs) {
    for (final seg in segments) {
      if (elapsedMs >= seg.startMs && elapsedMs <= seg.endMs) {
        return seg.label;
      }
    }
    return label;
  }

  /// Chains multiple 3D sign clips into one smooth continuous sentence clip
  /// with natural anatomical transitions between consecutive signs.
  factory AvatarClip3D.concatenate(
    List<AvatarClip3D> clips, {
    String label = 'Frase LSC',
    String sourceTag = 'Secuencia 3D LSC',
    int transitionMs = 220,
  }) {
    if (clips.isEmpty) {
      return AvatarClip3D(
        label: label,
        sourceTag: sourceTag,
        frames: [AvatarPose3D.neutral()],
      );
    }
    if (clips.length == 1) {
      final single = clips.first;
      return AvatarClip3D(
        label: single.label,
        sourceTag: single.sourceTag,
        frames: single.frames,
        segments: [
          AvatarSegmentMarker(
            label: single.label,
            startMs: 0,
            endMs: single.durationMs,
          ),
        ],
      );
    }

    final merged = <AvatarPose3D>[];
    final markers = <AvatarSegmentMarker>[];
    int cursorMs = 0;

    for (int cIdx = 0; cIdx < clips.length; cIdx++) {
      final clip = clips[cIdx];
      if (clip.frames.isEmpty) continue;

      if (merged.isNotEmpty && transitionMs > 0) {
        // Insert 3 smooth transition frames between previous sign's end and next sign's start
        final prevEnd = merged.last;
        final nextStart = clip.frames.first;
        for (int k = 1; k <= 3; k++) {
          final frac = k / 4.0;
          final interp = AvatarPose3D.lerp(prevEnd, nextStart, frac);
          merged.add(
            AvatarPose3D(
              timestampMs: cursorMs + (transitionMs * frac).round(),
              nose: interp.nose,
              leftShoulder: interp.leftShoulder,
              rightShoulder: interp.rightShoulder,
              leftElbow: interp.leftElbow,
              rightElbow: interp.rightElbow,
              leftWrist: interp.leftWrist,
              rightWrist: interp.rightWrist,
              leftHip: interp.leftHip,
              rightHip: interp.rightHip,
              leftHand: interp.leftHand,
              rightHand: interp.rightHand,
              leftTempleContact: interp.leftTempleContact,
              rightTempleContact: interp.rightTempleContact,
              headPitch: interp.headPitch,
              headYaw: interp.headYaw,
              headRoll: interp.headRoll,
              browRaise: interp.browRaise,
              smile: interp.smile,
              mouthOpen: interp.mouthOpen,
            ),
          );
        }
        cursorMs += transitionMs;
      }

      final segStart = cursorMs;
      final baseTs = clip.frames.first.timestampMs;
      for (final f in clip.frames) {
        final rel = math.max(0, f.timestampMs - baseTs);
        merged.add(
          AvatarPose3D(
            timestampMs: cursorMs + rel,
            nose: f.nose,
            leftShoulder: f.leftShoulder,
            rightShoulder: f.rightShoulder,
            leftElbow: f.leftElbow,
            rightElbow: f.rightElbow,
            leftWrist: f.leftWrist,
            rightWrist: f.rightWrist,
            leftHip: f.leftHip,
            rightHip: f.rightHip,
            leftHand: f.leftHand,
            rightHand: f.rightHand,
            leftTempleContact: f.leftTempleContact,
            rightTempleContact: f.rightTempleContact,
            headPitch: f.headPitch,
            headYaw: f.headYaw,
            headRoll: f.headRoll,
            browRaise: f.browRaise,
            smile: f.smile,
            mouthOpen: f.mouthOpen,
          ),
        );
      }
      final segEnd = merged.last.timestampMs;
      markers.add(
        AvatarSegmentMarker(
          label: clip.label,
          startMs: segStart,
          endMs: segEnd,
        ),
      );
      cursorMs = segEnd;
    }

    return AvatarClip3D(
      label: label,
      sourceTag: sourceTag,
      frames: merged,
      segments: markers,
    );
  }

  /// Exact recorded duration of this clip in milliseconds (minimum 500 ms for playback).
  int get durationMs {
    if (frames.length < 2) return 1400;
    final span = frames.last.timestampMs - frames.first.timestampMs;
    if (span <= 0) return frames.length * 40;
    return span.clamp(500, 30000);
  }

  /// Samples the clip at an exact elapsed millisecond offset using binary search
  /// over real recorded timestamps for 100% natural, jitter-free motion.
  AvatarPose3D sampleAtTimeMs(double elapsedMs) {
    if (frames.isEmpty) return AvatarPose3D.neutral();
    if (frames.length == 1) return frames.first;

    final startTs = frames.first.timestampMs.toDouble();
    final endTs = frames.last.timestampMs.toDouble();
    if (endTs <= startTs) {
      // Fallback for legacy clips without timestamps
      final frac = (elapsedMs / durationMs).clamp(0.0, 1.0);
      return _sampleUniform(frac);
    }

    final targetTs = (startTs + elapsedMs).clamp(startTs, endTs);

    // Binary search for bracketing frames [lo, lo + 1]
    int lo = 0;
    int hi = frames.length - 1;
    while (lo + 1 < hi) {
      final mid = (lo + hi) >> 1;
      if (frames[mid].timestampMs <= targetTs) {
        lo = mid;
      } else {
        hi = mid;
      }
    }

    final a = frames[lo];
    final b = frames[hi];
    final dt = (b.timestampMs - a.timestampMs).toDouble();
    final localT = dt > 1e-4 ? ((targetTs - a.timestampMs) / dt) : 0.0;
    return AvatarPose3D.lerp(a, b, localT);
  }

  /// Samples the clip smoothly at normalized progress `u` in `[0.0, 1.0]`
  /// honoring real recorded millisecond timestamps!
  AvatarPose3D sampleAt(double u) {
    if (frames.isEmpty) return AvatarPose3D.neutral();
    if (frames.length == 1) return frames.first;
    final span = frames.last.timestampMs - frames.first.timestampMs;
    if (span > 0) {
      return sampleAtTimeMs(u.clamp(0.0, 1.0) * span);
    }
    return _sampleUniform(u);
  }

  AvatarPose3D _sampleUniform(double u) {
    final pos = u.clamp(0.0, 1.0) * (frames.length - 1);
    final lo = pos.floor();
    final hi = math.min(lo + 1, frames.length - 1);
    return AvatarPose3D.lerp(frames[lo], frames[hi], pos - lo);
  }

  /// Captures a millisecond-accurate 3D clip from a raw [HolisticFrame] stream.
  /// Preserves up to [maxFrames] (default 64) real timestamped frames without
  /// destroying natural acceleration, holds, or micro-movements.
  factory AvatarClip3D.fromHolisticFrames(
    String label,
    List<HolisticFrame> rawFrames, {
    String sourceTag = 'Captura en vivo',
    int maxFrames = 64,
  }) {
    if (rawFrames.isEmpty) {
      return AvatarClip3D(
        label: label,
        sourceTag: sourceTag,
        frames: [AvatarPose3D.neutral()],
      );
    }

    final t0 = rawFrames.first.timestampMs;
    if (rawFrames.length <= maxFrames) {
      final out = List<AvatarPose3D>.generate(rawFrames.length, (i) {
        final relTs = math.max(0, rawFrames[i].timestampMs - t0);
        return AvatarPose3D.fromHolisticFrame(
          rawFrames[i],
          relativeTimestampMs: relTs,
        );
      }, growable: false);
      return AvatarClip3D(label: label, sourceTag: sourceTag, frames: out);
    }

    final out = <AvatarPose3D>[];
    for (int i = 0; i < maxFrames; i++) {
      final idx = ((i * (rawFrames.length - 1)) / (maxFrames - 1)).round();
      final relTs = math.max(0, rawFrames[idx].timestampMs - t0);
      out.add(
        AvatarPose3D.fromHolisticFrame(
          rawFrames[idx],
          relativeTimestampMs: relTs,
        ),
      );
    }
    return AvatarClip3D(label: label, sourceTag: sourceTag, frames: out);
  }

  /// Generates a clean anatomical 3D reference animation with natural millisecond
  /// timing (1600 ms, 32 keyframes @ ~20 FPS) for any LSC sign.
  factory AvatarClip3D.proceduralForSign(String label) {
    final lower = label.trim().toLowerCase();
    const steps = 24;
    const stepMs = 65; // ~1500 ms total natural duration
    final frames = <AvatarPose3D>[];

    for (int i = 0; i < steps; i++) {
      final u = i / (steps - 1);
      // Smooth ease-in-out curve for natural human acceleration/deceleration
      final ease = u * u * (3.0 - 2.0 * u);
      final s = math.sin(ease * math.pi);
      final wave = math.sin(u * 2.0 * math.pi * 2.0);
      final circleX = math.cos(ease * 2.0 * math.pi);
      final circleY = math.sin(ease * 2.0 * math.pi);

      var lWrist = const Landmark3D(0.64, 1.06, -0.06);
      var rWrist = const Landmark3D(-0.64, 1.06, -0.06);
      var lCurl = 0.25;
      var rCurl = 0.25;
      var rIndexOnly = false;
      var lIndexOnly = false;
      var rPalmYaw = 0.0;
      var rPalmPitch = 0.0;
      var lPalmYaw = 0.0;
      var lPalmPitch = 0.0;
      var brow = 0.0;
      var smile = 0.2;
      var headPitch = 0.0;
      var headYaw = 0.0;

      if (lower == 'hola' || lower == 'adiós') {
        rWrist = Landmark3D(-0.56 + 0.14 * wave, -0.45, -0.32);
        rCurl = 0.05;
        smile = 0.7;
        brow = 0.35;
      } else if (lower == 'gracias' || lower == 'bien') {
        // Fingertips start right at the chin (wrist just below chin), gliding forward/downward
        rWrist = Landmark3D(-0.04, -0.08 + 0.36 * ease, -0.28 - 0.40 * ease);
        rCurl = 0.04;
        rPalmYaw = math.pi * (1.0 - 0.15 * ease);
        rPalmPitch = -0.35 - 0.55 * ease;
        smile = 0.65;
        headPitch = 0.14 * s;
      } else if (lower == 'por favor' ||
          lower == 'con gusto' ||
          lower == 'feliz' ||
          lower == 'contento') {
        rWrist = Landmark3D(-0.04 + 0.18 * circleX, 0.36 + 0.15 * circleY, -0.26);
        rCurl = 0.08;
        rPalmYaw = math.pi;
        smile = 0.8;
        brow = 0.25;
      } else if (lower == 'hambre') {
        rWrist = Landmark3D(-0.04, 0.24 + 0.72 * ease, -0.28);
        rCurl = 0.55;
        rPalmYaw = math.pi;
        brow = -0.35;
        smile = -0.15;
      } else if (lower == 'buenos días' ||
          lower == 'buenas tardes' ||
          lower == 'buenas noches') {
        rWrist = Landmark3D(
            -0.10 - 0.32 * ease, -0.32 + 0.32 * (1 - s), -0.28 - 0.30 * s);
        lWrist = const Landmark3D(0.20, 0.55, -0.32);
        rCurl = 0.08;
        smile = 0.6;
      } else if (lower == 'café' || lower == 'trabajar') {
        lWrist = const Landmark3D(0.06, 0.50, -0.36);
        rWrist = Landmark3D(
          -0.02 + 0.10 * circleX,
          0.34 + 0.06 * circleY,
          -0.40,
        );
        lCurl = 0.92;
        rCurl = 0.92;
        smile = 0.35;
      } else if (lower == 'ayuda') {
        final lift = -0.34 * s;
        lWrist = Landmark3D(0.06, 0.58 + lift, -0.38);
        rWrist = Landmark3D(-0.04, 0.44 + lift, -0.40);
        lCurl = 0.10;
        lPalmPitch = -1.15;
        rCurl = 0.88;
        brow = 0.45;
      } else if (lower == 'yo') {
        // Right index points directly inward toward center of chest (sternum)
        rWrist = Landmark3D(-0.14, 0.24, -0.44 - 0.06 * (1 - s));
        rIndexOnly = true;
        rPalmYaw = math.pi * 0.85;
        rPalmPitch = 0.72;
      } else if (lower == 'tú') {
        rWrist = Landmark3D(-0.14, 0.26, -0.32 - 0.36 * s);
        rIndexOnly = true;
        rPalmPitch = -1.25;
      } else if (lower == 'ustedes') {
        rWrist = Landmark3D(-0.42 + 0.84 * ease, 0.28, -0.56);
        rIndexOnly = true;
        rPalmPitch = -1.25;
        headYaw = -0.20 + 0.40 * ease;
      } else if (lower.startsWith('¿')) {
        // Open palms rotated upward/outward with furrowed question RNM brows
        lWrist = Landmark3D(0.32 + 0.12 * s, 0.36, -0.44);
        rWrist = Landmark3D(-0.32 - 0.12 * s, 0.36, -0.44);
        lCurl = 0.14;
        rCurl = 0.14;
        lPalmPitch = -1.05;
        rPalmPitch = -1.05;
        lPalmYaw = 0.35;
        rPalmYaw = -0.35;
        brow = -0.65;
        smile = -0.05;
        headPitch = 0.10 * s;
      } else if (lower == 'triste' || lower == 'mal' || lower == 'aburrido') {
        lWrist = Landmark3D(0.20, -0.30 + 0.56 * ease, -0.30);
        rWrist = Landmark3D(-0.20, -0.30 + 0.56 * ease, -0.30);
        lCurl = 0.15;
        rCurl = 0.15;
        smile = -0.75;
        brow = -0.45;
        headPitch = 0.18 * ease;
      } else if (lower == 'mucho' || lower == 'familia' || lower == 'todos') {
        lWrist = Landmark3D(0.08 + 0.44 * s, 0.36, -0.42);
        rWrist = Landmark3D(-0.08 - 0.44 * s, 0.36, -0.42);
        lCurl = 0.35;
        rCurl = 0.35;
        brow = 0.40;
      } else if (lower == 'comer' || lower == 'aromática') {
        rWrist = Landmark3D(-0.06, -0.36 + 0.14 * wave.abs(), -0.32 - 0.14 * s);
        rCurl = 0.60;
      } else if (lower == 'diferente' ||
          lower == 'seña' ||
          lower == 'nombre' ||
          lower == 'hermano') {
        lWrist = Landmark3D(0.04 + 0.26 * s, 0.36, -0.42);
        rWrist = Landmark3D(-0.04 - 0.26 * s, 0.36, -0.42);
        lIndexOnly = true;
        rIndexOnly = true;
      } else {
        rWrist = Landmark3D(-0.28 + 0.32 * s, 0.40 - 0.28 * s, -0.36 - 0.18 * s);
        lWrist = Landmark3D(0.32, 0.68 - 0.12 * s, -0.28);
        rCurl = 0.15;
      }

      final lElbow = Landmark3D(
        0.50 + (lWrist.x - 0.50) * 0.55 + 0.22,
        math.max(0.45, (0.0 + lWrist.y) * 0.55 + 0.24),
        (lWrist.z) * 0.45 + 0.06,
      );
      final rElbow = Landmark3D(
        -0.50 + (rWrist.x + 0.50) * 0.55 - 0.22,
        math.max(0.45, (0.0 + rWrist.y) * 0.55 + 0.24),
        (rWrist.z) * 0.45 + 0.06,
      );

      frames.add(
        AvatarPose3D(
          timestampMs: i * stepMs,
          nose: const Landmark3D(0.0, -0.58, -0.10),
          leftShoulder: const Landmark3D(0.50, 0.0, 0.0),
          rightShoulder: const Landmark3D(-0.50, 0.0, 0.0),
          leftElbow: lElbow,
          rightElbow: rElbow,
          leftWrist: lWrist,
          rightWrist: rWrist,
          leftHip: const Landmark3D(0.34, 1.32, 0.0),
          rightHip: const Landmark3D(-0.34, 1.32, 0.0),
          leftHand: AvatarPose3D.buildProceduralHand(
            lWrist,
            isLeft: true,
            curl: lCurl,
            indexOnly: lIndexOnly,
            palmYawRad: lPalmYaw,
            palmPitchRad: lPalmPitch,
          ),
          rightHand: AvatarPose3D.buildProceduralHand(
            rWrist,
            isLeft: false,
            curl: rCurl,
            indexOnly: rIndexOnly,
            palmYawRad: rPalmYaw,
            palmPitchRad: rPalmPitch,
          ),
          headPitch: headPitch,
          headYaw: headYaw,
          browRaise: brow,
          smile: smile,
        ),
      );
    }

    return AvatarClip3D(
      label: label,
      sourceTag: 'Referencia 3D LSC',
      frames: frames,
    );
  }

  Map<String, dynamic> toJson() => {
        'label': label,
        'source_tag': sourceTag,
        'frames': frames.map((f) => f.toJson()).toList(),
      };

  factory AvatarClip3D.fromJson(Map<String, dynamic> json) => AvatarClip3D(
        label: json['label'] as String,
        sourceTag: (json['source_tag'] as String?) ?? 'Variante',
        frames: (json['frames'] as List<dynamic>)
            .map((e) => AvatarPose3D.fromJson(e as Map<String, dynamic>))
            .toList(growable: false),
      );
}
