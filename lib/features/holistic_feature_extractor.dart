import 'dart:math' as math;
import 'dart:typed_data';

import '../camera/hand_depth.dart';
import '../camera/holistic_frame.dart';
import 'holistic_constants.dart';

/// Stateful 3D holistic feature extractor converting raw [HolisticFrame] streams
/// into scale-, translation-, and camera-tilt-invariant 509-dim feature vectors.
///
/// Handles:
/// - Isotropic 3D projection (`x * aspect, y, z * aspect`)
/// - Shoulder-normalized body/hand placement & palm-normalized local hand pose
/// - Nose/interocular-normalized 52-pt Face Mesh + head `(pitch, yaw, roll)` + RNM metrics
/// - Rotation-invariant 3D body-face-hand & inter-hand relations
/// - Temporal velocity (`Δp/Δt`) and acceleration (`Δv/Δt`)
/// - Explicit tracking masks + short-gap interpolation (1–3 frames)
class HolisticFeatureExtractor {
  static const double _eps = 1e-6;

  /// When false (models trained on body+hands without FACE_LANDMARKS), face
  /// channels and `hasFace` are zeroed so untrained face-branch weights cannot
  /// inject noise during live Android inference.
  final bool useFaceFeatures;

  HolisticFeatureExtractor({this.useFaceFeatures = true});

  // Short-gap hold/interpolation state (up to 3 frames)
  List<Landmark3D>? _lastLeftHandIso;
  int _missingLeftCount = 0;

  List<Landmark3D>? _lastRightHandIso;
  int _missingRightCount = 0;

  List<Landmark3D>? _lastFaceIso;
  int _missingFaceCount = 0;

  // Previous kinematic state & velocity for temporal derivatives
  Float32List? _prevKinematic;
  Float32List? _prevVelocity;
  int? _prevTimestampMs;
  bool _prevHasLeft = false;
  bool _prevHasRight = false;
  bool _prevHasFace = false;
  bool _prevHasPose = false;
  int _prevRefMode = -1;
  HandDepth? _prevLeftDepth, _prevRightDepth;
  bool? _prevFrontCamera;

  void reset() {
    _lastLeftHandIso = null;
    _missingLeftCount = 0;
    _lastRightHandIso = null;
    _missingRightCount = 0;
    _lastFaceIso = null;
    _missingFaceCount = 0;
    _prevKinematic = null;
    _prevVelocity = null;
    _prevTimestampMs = null;
    _prevHasLeft = false;
    _prevHasRight = false;
    _prevHasFace = false;
    _prevHasPose = false;
    _prevRefMode = -1;
    _prevLeftDepth = _prevRightDepth = null;
    _prevFrontCamera = null;
  }

  /// Extracts a single 509-dim feature vector for [frame].
  Float32List extract(HolisticFrame frame) {
    final aspect = frame.aspectRatio;
    final out = Float32List(HolisticConstants.featureDim);

    // 1. Convert landmarks to isotropic 3D coordinates (x*aspect, y, z*aspect)
    final poseIso = frame.hasPose
        ? frame.pose
            .map((p) => PoseLandmark(
                  p.x * aspect,
                  p.y,
                  p.z * aspect,
                  visibility: p.visibility,
                  presence: p.presence,
                ))
            .toList(growable: false)
        : const <PoseLandmark>[];

    final rawLeftIso = frame.hasLeftHand
        ? frame.leftHand
            .map((p) => Landmark3D(p.x * aspect, p.y, p.z * aspect))
            .toList(growable: false)
        : null;

    final rawRightIso = frame.hasRightHand
        ? frame.rightHand
            .map((p) => Landmark3D(p.x * aspect, p.y, p.z * aspect))
            .toList(growable: false)
        : null;

    final rawFaceIso = (useFaceFeatures && frame.hasFace)
        ? frame.face
            .map((p) => Landmark3D(p.x * aspect, p.y, p.z * aspect))
            .toList(growable: false)
        : null;

    // 2. Short-gap interpolation / carry-over (1..3 frames) for transient tracking drops
    final leftState = _resolveWithGapFill(
      current: rawLeftIso,
      last: _lastLeftHandIso,
      missingCount: _missingLeftCount,
    );
    _lastLeftHandIso = leftState.updatedLast;
    _missingLeftCount = leftState.updatedMissing;

    final rightState = _resolveWithGapFill(
      current: rawRightIso,
      last: _lastRightHandIso,
      missingCount: _missingRightCount,
    );
    _lastRightHandIso = rightState.updatedLast;
    _missingRightCount = rightState.updatedMissing;

    final faceState = _resolveWithGapFill(
      current: rawFaceIso,
      last: _lastFaceIso,
      missingCount: _missingFaceCount,
    );
    _lastFaceIso = faceState.updatedLast;
    _missingFaceCount = faceState.updatedMissing;

    final leftHandIso = leftState.points;
    final rightHandIso = rightState.points;
    final faceIso = faceState.points;

    final hasPose = poseIso.length >= 33;
    final hasLeft = leftHandIso != null && leftHandIso.length >= 21;
    final hasRight = rightHandIso != null && rightHandIso.length >= 21;
    final hasFace = faceIso != null && faceIso.length >= 52;

    // 3. Body frame origin (shoulder midpoint) and scale (shoulder width)
    // Close-up resilience: when the user holds the phone close and shoulders are
    // offscreen or low-visibility, reconstruct exact anatomical shoulder origin/scale
    // from visible head/ears/eyes (or hand palm scale) so close-up signs stay 100% in-distribution!
    Landmark3D shoulderMid = Landmark3D(0.5 * aspect, 0.72, 0.0);
    double shoulderWidth = 0.34 * aspect;
    bool shouldersReliable = false;
    int refMode = 3;
    if (hasPose) {
      final lSh = poseIso[11];
      final rSh = poseIso[12];
      final rawL = frame.pose[11];
      final rawR = frame.pose[12];
      shouldersReliable = rawL.visibility > 0.42 &&
          rawR.visibility > 0.42 &&
          rawL.x > 0.01 &&
          rawL.x < 0.99 &&
          rawR.x > 0.01 &&
          rawR.x < 0.99 &&
          rawL.y > 0.05 &&
          rawL.y < 0.98 &&
          rawR.y > 0.05 &&
          rawR.y < 0.98;
      if (shouldersReliable) {
        refMode = 0;
        shoulderMid = (lSh + rSh) * 0.5;
        // Same 3D scale as training/features.py, including torso rotation.
        shoulderWidth = math.max(_dist3(lSh, rSh), 0.05);
      } else {
        // Close-up head-anchored anatomical reconstruction (ears / eyes / nose)
        final rawNose = frame.pose[0];
        final rawLEar = frame.pose[7];
        final rawREar = frame.pose[8];
        final rawLEye = frame.pose[2];
        final rawREye = frame.pose[5];
        if (rawNose.visibility > 0.35) {
          refMode = 1;
          final nose = poseIso[0];
          double? estSw;
          if (rawLEar.visibility > 0.35 && rawREar.visibility > 0.35) {
            final earDist = math.sqrt(
              math.pow(poseIso[7].x - poseIso[8].x, 2) +
                  math.pow(poseIso[7].y - poseIso[8].y, 2),
            );
            if (earDist > 0.03) estSw = earDist * 3.05;
          }
          if (estSw == null &&
              rawLEye.visibility > 0.35 &&
              rawREye.visibility > 0.35) {
            final eyeDist = math.sqrt(
              math.pow(poseIso[2].x - poseIso[5].x, 2) +
                  math.pow(poseIso[2].y - poseIso[5].y, 2),
            );
            if (eyeDist > 0.02) estSw = eyeDist * 5.2;
          }
          final sw = (estSw ?? math.max(_dist3(lSh, rSh), 0.28 * aspect))
              .clamp(0.10, 1.25);
          shoulderWidth = sw;
          shoulderMid = Landmark3D(
            nose.x,
            nose.y + sw * 0.56,
            nose.z + sw * 0.12,
          );
        } else {
          refMode = 2;
          shoulderMid = (lSh + rSh) * 0.5;
          shoulderWidth = math.max(_dist3(lSh, rSh), 0.08);
        }
      }
    } else if (hasLeft || hasRight) {
      // Keep a fixed reference when pose drops out. Using the wrist as
      // origin erased vertical motion and made scale depend on palm rotation.
      shoulderWidth = 0.60 * aspect;
    }

    // --- BLOCK A: Pose (39 dims) ---
    if (hasPose) {
      int ptr = HolisticConstants.poseOffset;
      for (final idx in HolisticConstants.poseKeyIndices) {
        final norm = (poseIso[idx] - shoulderMid) / shoulderWidth;
        out[ptr++] = norm.x;
        out[ptr++] = norm.y;
        out[ptr++] = norm.z;
      }
    }

    // --- BLOCK B1: Left Hand (85 dims) ---
    final leftTipsLocal = List<Landmark3D>.filled(5, Landmark3D.zero);
    Landmark3D leftWristShoulder = Landmark3D.zero;
    Landmark3D leftPalmShoulder = Landmark3D.zero;
    if (hasLeft) {
      final info = _writeHandBlock(
        out: out,
        offset: HolisticConstants.leftHandOffset,
        handIso: leftHandIso,
        shoulderMid: shoulderMid,
        shoulderWidth: shoulderWidth,
        isLeftHand: true,
      );
      leftWristShoulder = info.wristInShoulder;
      leftPalmShoulder = info.palmCenterInShoulder;
      for (int i = 0; i < 5; i++) {
        leftTipsLocal[i] = info.fingertipsLocal[i];
      }
    }

    // --- BLOCK B2: Right Hand (85 dims) ---
    final rightTipsLocal = List<Landmark3D>.filled(5, Landmark3D.zero);
    Landmark3D rightWristShoulder = Landmark3D.zero;
    Landmark3D rightPalmShoulder = Landmark3D.zero;
    if (hasRight) {
      final info = _writeHandBlock(
        out: out,
        offset: HolisticConstants.rightHandOffset,
        handIso: rightHandIso,
        shoulderMid: shoulderMid,
        shoulderWidth: shoulderWidth,
        isLeftHand: false,
      );
      rightWristShoulder = info.wristInShoulder;
      rightPalmShoulder = info.palmCenterInShoulder;
      for (int i = 0; i < 5; i++) {
        rightTipsLocal[i] = info.fingertipsLocal[i];
      }
    }

    // --- BLOCK C: Face RNM (166 dims) ---
    double headPitch = 0.0;
    double headYaw = 0.0;
    double headRoll = 0.0;
    if (hasFace) {
      final faceInfo = _writeFaceBlock(
        out: out,
        offset: HolisticConstants.faceOffset,
        faceIso: faceIso,
      );
      headPitch = faceInfo.pitch;
      headYaw = faceInfo.yaw;
      headRoll = faceInfo.roll;
    }

    // --- BLOCK D: Rotation-Invariant 3D Relations (22 dims) ---
    _writeRelationsBlock(
      out: out,
      offset: HolisticConstants.relationsOffset,
      hasPose: hasPose,
      poseIso: poseIso,
      hasFace: hasFace,
      faceIso: faceIso,
      hasLeft: hasLeft,
      leftHandIso: leftHandIso,
      leftPalmShoulder: leftPalmShoulder,
      hasRight: hasRight,
      rightHandIso: rightHandIso,
      rightPalmShoulder: rightPalmShoulder,
      shoulderMid: shoulderMid,
      shoulderWidth: shoulderWidth,
    );

    // --- BLOCK E: Temporal Dynamics (99 dims: 48 vel + 48 acc + 3 speeds) ---
    final kinematic = _buildKinematicState(
      hasPose: hasPose,
      poseIso: poseIso,
      shoulderMid: shoulderMid,
      shoulderWidth: shoulderWidth,
      hasLeft: hasLeft,
      leftWristShoulder: leftWristShoulder,
      leftTipsLocal: leftTipsLocal,
      hasRight: hasRight,
      rightWristShoulder: rightWristShoulder,
      rightTipsLocal: rightTipsLocal,
      headPitch: headPitch,
      headYaw: headYaw,
      headRoll: headRoll,
    );

    final velocity = Float32List(HolisticConstants.kinematicStateDim);
    final accel = Float32List(HolisticConstants.kinematicStateDim);
    final leftDepth = HandDepth.measure(frame, left: true);
    final rightDepth = HandDepth.measure(frame, left: false);

    if (_prevKinematic != null && _prevTimestampMs != null) {
      final rawDt = (frame.timestampMs - _prevTimestampMs!) / 1000.0;
      final dt = rawDt.clamp(1.0 / 60.0, 0.20);
      final prevK = _prevKinematic!;
      final sameRef = _prevRefMode == refMode;
      final validLeft = hasLeft && _prevHasLeft;
      final validRight = hasRight && _prevHasRight;
      final validPose = hasPose && _prevHasPose && sameRef;
      final validFace = hasFace && _prevHasFace;

      for (int i = 0; i < HolisticConstants.kinematicStateDim; i++) {
        if (!sameRef && i < 6) continue;
        if (_isKinematicChannelValid(
          i,
          hasLeft: validLeft,
          hasRight: validRight,
          hasFace: validFace,
          hasPose: validPose,
        )) {
          velocity[i] = ((kinematic[i] - prevK[i]) / dt).clamp(-15.0, 15.0);
        }
      }

      // HandLandmark Z is local to the wrist, so its origin cannot encode
      // reach. Use relative depth for the two wrist velocity channels only.
      final continuous = rawDt > 0 && rawDt <= 0.35 &&
          _prevFrontCamera == frame.isFrontCamera;
      velocity[2] = continuous && validLeft && leftDepth != null
          ? (leftDepth.changeFrom(_prevLeftDepth) / math.max(1 / 60, rawDt))
              .clamp(-15.0, 15.0)
          : 0.0;
      velocity[5] = continuous && validRight && rightDepth != null
          ? (rightDepth.changeFrom(_prevRightDepth) / math.max(1 / 60, rawDt))
              .clamp(-15.0, 15.0)
          : 0.0;
      if (_prevVelocity != null) {
        final prevV = _prevVelocity!;
        for (int i = 0; i < HolisticConstants.kinematicStateDim; i++) {
          if (!sameRef && i < 6) continue;
          if (_isKinematicChannelValid(
            i,
            hasLeft: validLeft,
            hasRight: validRight,
            hasFace: validFace,
            hasPose: validPose,
          )) {
            accel[i] = ((velocity[i] - prevV[i]) / dt).clamp(-40.0, 40.0);
          }
        }
      }
    }

    int dynPtr = HolisticConstants.dynamicsOffset;
    for (int i = 0; i < HolisticConstants.kinematicStateDim; i++) {
      out[dynPtr++] = velocity[i];
    }
    for (int i = 0; i < HolisticConstants.kinematicStateDim; i++) {
      out[dynPtr++] = accel[i];
    }
    // 3 scalar speed magnitudes: L wrist (0..2), R wrist (3..5), head angular (45..47)
    out[dynPtr++] = _norm3(velocity[0], velocity[1], velocity[2]);
    out[dynPtr++] = _norm3(velocity[3], velocity[4], velocity[5]);
    out[dynPtr++] = _norm3(velocity[45], velocity[46], velocity[47]);

    _prevKinematic = kinematic;
    _prevLeftDepth = leftDepth;
    _prevRightDepth = rightDepth;
    _prevFrontCamera = frame.isFrontCamera;
    _prevVelocity = velocity;
    _prevTimestampMs = frame.timestampMs;
    _prevHasLeft = hasLeft;
    _prevHasRight = hasRight;
    _prevHasFace = hasFace;
    _prevHasPose = hasPose;
    _prevRefMode = refMode;

    // --- BLOCK F: Explicit Tracking Masks & Visibility (13 dims) ---
    int maskPtr = HolisticConstants.masksOffset;
    out[maskPtr++] = hasLeft ? leftState.confidence : 0.0;
    out[maskPtr++] = hasRight ? rightState.confidence : 0.0;
    out[maskPtr++] = hasFace ? faceState.confidence : 0.0;

    if (hasPose) {
      double visSum = 0.0;
      for (final idx in HolisticConstants.poseKeyIndices) {
        visSum += poseIso[idx].visibility.clamp(0.0, 1.0);
      }
      out[maskPtr++] = visSum / HolisticConstants.poseKeyIndices.length;
      for (final idx in HolisticConstants.poseVisibilityJointIndices) {
        out[maskPtr++] = poseIso[idx].visibility.clamp(0.0, 1.0);
      }
    } else {
      maskPtr += 7;
    }

    out[maskPtr++] = leftState.isInterpolated ? 1.0 : 0.0;
    out[maskPtr++] = rightState.isInterpolated ? 1.0 : 0.0;
    out[maskPtr++] = faceState.isInterpolated ? 1.0 : 0.0;

    return out;
  }

  /// Temporally resamples a variable-length list of 509-dim frames to [targetLength]
  /// (default 48) using linear interpolation and returns a flat `[T * 509]` tensor.
  static Float32List resampleSequence(
    List<Float32List> frames, {
    int targetLength = HolisticConstants.sequenceLength,
  }) {
    const dim = HolisticConstants.featureDim;
    final flat = Float32List(targetLength * dim);
    if (frames.isEmpty) return flat;

    if (frames.length == 1) {
      for (int t = 0; t < targetLength; t++) {
        flat.setRange(t * dim, (t + 1) * dim, frames.first);
      }
      return flat;
    }

    final srcMax = frames.length - 1;
    for (int t = 0; t < targetLength; t++) {
      final pos = (t * srcMax) / (targetLength - 1);
      final lo = pos.floor();
      final hi = math.min(lo + 1, srcMax);
      final alpha = pos - lo;
      final a = frames[lo];
      final b = frames[hi];
      final base = t * dim;
      if (alpha <= 1e-6) {
        flat.setRange(base, base + dim, a);
      } else {
        final oneMinus = 1.0 - alpha;
        for (int d = 0; d < dim; d++) {
          flat[base + d] = a[d] * oneMinus + b[d] * alpha;
        }
      }
    }
    return flat;
  }

  _GapFillResult _resolveWithGapFill({
    required List<Landmark3D>? current,
    required List<Landmark3D>? last,
    required int missingCount,
  }) {
    if (current != null && current.isNotEmpty) {
      return _GapFillResult(
        points: current,
        updatedLast: current,
        updatedMissing: 0,
        isInterpolated: false,
        confidence: 1.0,
      );
    }
    if (last != null && missingCount < HolisticConstants.maxInterpolationGap) {
      final nextMissing = missingCount + 1;
      // Gentle confidence decay across the 1–3 frame bridge.
      final conf = 1.0 - (nextMissing * 0.2);
      return _GapFillResult(
        points: last,
        updatedLast: last,
        updatedMissing: nextMissing,
        isInterpolated: true,
        confidence: conf.clamp(0.2, 1.0),
      );
    }
    return _GapFillResult(
      points: null,
      updatedLast: null,
      updatedMissing: HolisticConstants.maxInterpolationGap,
      isInterpolated: false,
      confidence: 0.0,
    );
  }

  _HandBlockInfo _writeHandBlock({
    required Float32List out,
    required int offset,
    required List<Landmark3D> handIso,
    required Landmark3D shoulderMid,
    required double shoulderWidth,
    required bool isLeftHand,
  }) {
    final wrist = handIso[0];
    final middleMcp = handIso[9];
    final palmSize = math.max(_dist3(wrist, middleMcp), 0.02);

    final wristInShoulder = (wrist - shoulderMid) / shoulderWidth;
    final palmCenterIso = (wrist + middleMcp) * 0.5;
    final palmCenterInShoulder = (palmCenterIso - shoulderMid) / shoulderWidth;

    int ptr = offset;
    // 3 dims: wrist in shoulder-normalized frame
    out[ptr++] = wristInShoulder.x;
    out[ptr++] = wristInShoulder.y;
    out[ptr++] = wristInShoulder.z;

    // 60 dims: local joints 1..20 relative to wrist, scaled by palmSize
    final local = List<Landmark3D>.filled(21, Landmark3D.zero);
    for (int i = 1; i < 21; i++) {
      final p = (handIso[i] - wrist) / palmSize;
      local[i] = p;
      out[ptr++] = p.x;
      out[ptr++] = p.y;
      out[ptr++] = p.z;
    }

    // 5 dims: fingertip-to-wrist normalized distances
    final tipsLocal = List<Landmark3D>.filled(5, Landmark3D.zero);
    for (int i = 0; i < 5; i++) {
      final tip = local[HolisticConstants.fingertipIndices[i]];
      tipsLocal[i] = tip;
      out[ptr++] = _norm3(tip.x, tip.y, tip.z);
    }

    // 10 dims: finger flexion cosines (PIP & DIP/IP)
    for (final triplet in HolisticConstants.fingerAngleTriplets) {
      final a = local[triplet[0]];
      final b = local[triplet[1]];
      final c = local[triplet[2]];
      out[ptr++] = _angleCosine(a - b, c - b);
    }

    // 4 dims: inter-finger spread distances between adjacent fingertips
    for (int i = 0; i < 4; i++) {
      out[ptr++] = _dist3(tipsLocal[i], tipsLocal[i + 1]);
    }

    // 3 dims: unit palm normal vector (sign-consistent per hand)
    final vIndex = local[5]; // wrist -> index_mcp
    final vPinky = local[17]; // wrist -> pinky_mcp
    final cross = isLeftHand ? _cross(vPinky, vIndex) : _cross(vIndex, vPinky);
    final nLen = math.max(_norm3(cross.x, cross.y, cross.z), _eps);
    out[ptr++] = cross.x / nLen;
    out[ptr++] = cross.y / nLen;
    out[ptr++] = cross.z / nLen;

    return _HandBlockInfo(
      wristInShoulder: wristInShoulder,
      palmCenterInShoulder: palmCenterInShoulder,
      fingertipsLocal: tipsLocal,
    );
  }

  _FaceBlockInfo _writeFaceBlock({
    required Float32List out,
    required int offset,
    required List<Landmark3D> faceIso,
  }) {
    final noseTip = faceIso[HolisticConstants.faceIdxNoseTip];
    final leftEyeOuter = faceIso[HolisticConstants.faceIdxLeftEyeOuter];
    final rightEyeOuter = faceIso[HolisticConstants.faceIdxRightEyeOuter];
    final interocular = math.max(_dist3(leftEyeOuter, rightEyeOuter), 0.02);

    int ptr = offset;
    final local = List<Landmark3D>.filled(52, Landmark3D.zero);
    for (int i = 0; i < 52; i++) {
      final p = (faceIso[i] - noseTip) / interocular;
      local[i] = p;
      out[ptr++] = p.x;
      out[ptr++] = p.y;
      out[ptr++] = p.z;
    }

    // Head orientation angles (pitch, yaw, roll) normalized by pi
    final eyeVec = rightEyeOuter - leftEyeOuter;
    final roll = math.atan2(eyeVec.y, eyeVec.x) / math.pi;
    final yaw = math.atan2(-eyeVec.z, math.max(eyeVec.x.abs(), _eps)) / math.pi;

    final forehead = faceIso[HolisticConstants.faceIdxForehead];
    final chin = faceIso[HolisticConstants.faceIdxChin];
    final faceVertical = chin - forehead;
    final pitch =
        math.atan2(-faceVertical.z, math.max(faceVertical.y.abs(), _eps)) /
            math.pi;

    out[ptr++] = pitch.clamp(-1.0, 1.0);
    out[ptr++] = yaw.clamp(-1.0, 1.0);
    out[ptr++] = roll.clamp(-1.0, 1.0);

    // 7 RNM scalar metrics (in interocular-normalized units)
    final mouthOpen = _dist3(
      local[HolisticConstants.faceIdxLipUpperInner],
      local[HolisticConstants.faceIdxLipLowerInner],
    );
    final mouthWidth = _dist3(
      local[HolisticConstants.faceIdxLipLeftCorner],
      local[HolisticConstants.faceIdxLipRightCorner],
    );
    final leftBrowHeight = (local[HolisticConstants.faceIdxLeftEyeUpper1].y -
            local[HolisticConstants.faceIdxLeftBrowMid].y)
        .clamp(-1.5, 1.5);
    final rightBrowHeight = (local[HolisticConstants.faceIdxRightEyeUpper1].y -
            local[HolisticConstants.faceIdxRightBrowMid].y)
        .clamp(-1.5, 1.5);
    final browFurrow = _dist3(
      local[HolisticConstants.faceIdxLeftBrowInner],
      local[HolisticConstants.faceIdxRightBrowInner],
    );

    final leftEar = _computeEyeAspectRatio(
      outer: local[HolisticConstants.faceIdxLeftEyeOuter],
      inner: local[HolisticConstants.faceIdxLeftEyeInner],
      up1: local[HolisticConstants.faceIdxLeftEyeUpper1],
      up2: local[HolisticConstants.faceIdxLeftEyeUpper2],
      lo1: local[HolisticConstants.faceIdxLeftEyeLower1],
      lo2: local[HolisticConstants.faceIdxLeftEyeLower2],
    );
    final rightEar = _computeEyeAspectRatio(
      outer: local[HolisticConstants.faceIdxRightEyeOuter],
      inner: local[HolisticConstants.faceIdxRightEyeInner],
      up1: local[HolisticConstants.faceIdxRightEyeUpper1],
      up2: local[HolisticConstants.faceIdxRightEyeUpper2],
      lo1: local[HolisticConstants.faceIdxRightEyeLower1],
      lo2: local[HolisticConstants.faceIdxRightEyeLower2],
    );

    out[ptr++] = mouthOpen;
    out[ptr++] = mouthWidth;
    out[ptr++] = leftBrowHeight;
    out[ptr++] = rightBrowHeight;
    out[ptr++] = browFurrow;
    out[ptr++] = leftEar;
    out[ptr++] = rightEar;

    return _FaceBlockInfo(pitch: pitch, yaw: yaw, roll: roll);
  }

  void _writeRelationsBlock({
    required Float32List out,
    required int offset,
    required bool hasPose,
    required List<PoseLandmark> poseIso,
    required bool hasFace,
    required List<Landmark3D>? faceIso,
    required bool hasLeft,
    required List<Landmark3D>? leftHandIso,
    required Landmark3D leftPalmShoulder,
    required bool hasRight,
    required List<Landmark3D>? rightHandIso,
    required Landmark3D rightPalmShoulder,
    required Landmark3D shoulderMid,
    required double shoulderWidth,
  }) {
    // Build 8 anatomical anchor zones in shoulder-normalized 3D space:
    // 0: forehead, 1: eyesMid, 2: nose, 3: chin,
    // 4: leftShoulder, 5: rightShoulder, 6: chest, 7: stomach
    final anchors = List<Landmark3D>.filled(8, Landmark3D.zero);
    final anchorValid = List<bool>.filled(8, false);

    if (hasPose) {
      final nose = (poseIso[0] - shoulderMid) / shoulderWidth;
      final eyesMid =
          ((poseIso[2] + poseIso[5]) * 0.5 - shoulderMid) / shoulderWidth;
      final lSh = (poseIso[11] - shoulderMid) / shoulderWidth;
      final rSh = (poseIso[12] - shoulderMid) / shoulderWidth;
      final lHip = poseIso[23];
      final rHip = poseIso[24];
      final hipsVisible = lHip.visibility > 0.35 && rHip.visibility > 0.35;
      final hipsMid = hipsVisible
          ? ((lHip + rHip) * 0.5 - shoulderMid) / shoulderWidth
          : const Landmark3D(0.0, 1.35, 0.0);
      final chest = hipsMid * 0.35;
      final stomach = hipsMid * 0.72;

      anchors[1] = eyesMid;
      anchorValid[1] = true;
      anchors[2] = nose;
      anchorValid[2] = true;
      anchors[4] = lSh;
      anchorValid[4] = true;
      anchors[5] = rSh;
      anchorValid[5] = true;
      anchors[6] = chest;
      anchorValid[6] = true;
      anchors[7] = stomach;
      anchorValid[7] = true;

      // Fallbacks for forehead and chin if face not detected
      anchors[0] = Landmark3D(nose.x, nose.y - 0.25, nose.z);
      anchorValid[0] = true;
      anchors[3] = Landmark3D(nose.x, nose.y + 0.22, nose.z);
      anchorValid[3] = true;
    }

    if (hasFace && faceIso != null) {
      anchors[0] =
          (faceIso[HolisticConstants.faceIdxForehead] - shoulderMid) /
              shoulderWidth;
      anchorValid[0] = true;
      anchors[3] = (faceIso[HolisticConstants.faceIdxChin] - shoulderMid) /
          shoulderWidth;
      anchorValid[3] = true;
    }

    int ptr = offset;
    // 8 distances for left hand
    for (int z = 0; z < 8; z++) {
      out[ptr++] = (hasLeft && anchorValid[z])
          ? _dist3(leftPalmShoulder, anchors[z]).clamp(0.0, 5.0)
          : 0.0;
    }
    // 8 distances for right hand
    for (int z = 0; z < 8; z++) {
      out[ptr++] = (hasRight && anchorValid[z])
          ? _dist3(rightPalmShoulder, anchors[z]).clamp(0.0, 5.0)
          : 0.0;
    }

    // Inter-hand relations (6 dims)
    if (hasLeft && hasRight && leftHandIso != null && rightHandIso != null) {
      final palmDist = _dist3(leftPalmShoulder, rightPalmShoulder).clamp(0.0, 5.0);
      double minTipDist = 5.0;
      for (final li in HolisticConstants.fingertipIndices) {
        final lp = (leftHandIso[li] - shoulderMid) / shoulderWidth;
        for (final ri in HolisticConstants.fingertipIndices) {
          final rp = (rightHandIso[ri] - shoulderMid) / shoulderWidth;
          final d = _dist3(lp, rp);
          if (d < minTipDist) minTipDist = d;
        }
      }
      final lIdx = (leftHandIso[8] - shoulderMid) / shoulderWidth;
      final rIdx = (rightHandIso[8] - shoulderMid) / shoulderWidth;
      final idxDist = _dist3(lIdx, rIdx).clamp(0.0, 5.0);
      final rel = rightPalmShoulder - leftPalmShoulder;

      out[ptr++] = palmDist;
      out[ptr++] = minTipDist.clamp(0.0, 5.0);
      out[ptr++] = idxDist;
      out[ptr++] = rel.x.clamp(-5.0, 5.0);
      out[ptr++] = rel.y.clamp(-5.0, 5.0);
      out[ptr++] = rel.z.clamp(-5.0, 5.0);
    }
  }

  Float32List _buildKinematicState({
    required bool hasPose,
    required List<PoseLandmark> poseIso,
    required Landmark3D shoulderMid,
    required double shoulderWidth,
    required bool hasLeft,
    required Landmark3D leftWristShoulder,
    required List<Landmark3D> leftTipsLocal,
    required bool hasRight,
    required Landmark3D rightWristShoulder,
    required List<Landmark3D> rightTipsLocal,
    required double headPitch,
    required double headYaw,
    required double headRoll,
  }) {
    final k = Float32List(HolisticConstants.kinematicStateDim);
    int ptr = 0;

    // 0..2: L wrist
    if (hasLeft) {
      k[ptr++] = leftWristShoulder.x;
      k[ptr++] = leftWristShoulder.y;
      k[ptr++] = leftWristShoulder.z;
    } else {
      ptr += 3;
    }
    // 3..5: R wrist
    if (hasRight) {
      k[ptr++] = rightWristShoulder.x;
      k[ptr++] = rightWristShoulder.y;
      k[ptr++] = rightWristShoulder.z;
    } else {
      ptr += 3;
    }
    // 6..11: L & R elbows
    if (hasPose) {
      final lElb = (poseIso[13] - shoulderMid) / shoulderWidth;
      final rElb = (poseIso[14] - shoulderMid) / shoulderWidth;
      k[ptr++] = lElb.x;
      k[ptr++] = lElb.y;
      k[ptr++] = lElb.z;
      k[ptr++] = rElb.x;
      k[ptr++] = rElb.y;
      k[ptr++] = rElb.z;
    } else {
      ptr += 6;
    }
    // 12..26: 5 L fingertips local
    if (hasLeft) {
      for (int i = 0; i < 5; i++) {
        k[ptr++] = leftTipsLocal[i].x;
        k[ptr++] = leftTipsLocal[i].y;
        k[ptr++] = leftTipsLocal[i].z;
      }
    } else {
      ptr += 15;
    }
    // 27..41: 5 R fingertips local
    if (hasRight) {
      for (int i = 0; i < 5; i++) {
        k[ptr++] = rightTipsLocal[i].x;
        k[ptr++] = rightTipsLocal[i].y;
        k[ptr++] = rightTipsLocal[i].z;
      }
    } else {
      ptr += 15;
    }
    // 42..44: nose tip in shoulder frame
    if (hasPose) {
      final nose = (poseIso[0] - shoulderMid) / shoulderWidth;
      k[ptr++] = nose.x;
      k[ptr++] = nose.y;
      k[ptr++] = nose.z;
    } else {
      ptr += 3;
    }
    // 45..47: head orientation angles
    k[ptr++] = headPitch;
    k[ptr++] = headYaw;
    k[ptr++] = headRoll;

    return k;
  }

  bool _isKinematicChannelValid(
    int i, {
    required bool hasLeft,
    required bool hasRight,
    required bool hasFace,
    required bool hasPose,
  }) {
    if (i < 3) return hasLeft;
    if (i < 6) return hasRight;
    if (i < 12) return hasPose;
    if (i < 27) return hasLeft;
    if (i < 42) return hasRight;
    if (i < 45) return hasPose;
    return hasFace;
  }

  static double _dist3(Landmark3D a, Landmark3D b) {
    final dx = a.x - b.x;
    final dy = a.y - b.y;
    final dz = a.z - b.z;
    return math.sqrt(dx * dx + dy * dy + dz * dz);
  }

  static double _norm3(double x, double y, double z) =>
      math.sqrt(x * x + y * y + z * z);

  static Landmark3D _cross(Landmark3D a, Landmark3D b) => Landmark3D(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
      );

  static double _angleCosine(Landmark3D u, Landmark3D v) {
    final nu = _norm3(u.x, u.y, u.z);
    final nv = _norm3(v.x, v.y, v.z);
    if (nu < _eps || nv < _eps) return 0.0;
    final dot = u.x * v.x + u.y * v.y + u.z * v.z;
    return (dot / (nu * nv)).clamp(-1.0, 1.0);
  }

  static double _computeEyeAspectRatio({
    required Landmark3D outer,
    required Landmark3D inner,
    required Landmark3D up1,
    required Landmark3D up2,
    required Landmark3D lo1,
    required Landmark3D lo2,
  }) {
    final horiz = math.max(_dist3(outer, inner), _eps);
    final v1 = _dist3(up1, lo1);
    final v2 = _dist3(up2, lo2);
    return ((v1 + v2) / (2.0 * horiz)).clamp(0.0, 1.5);
  }
}

class _GapFillResult {
  final List<Landmark3D>? points;
  final List<Landmark3D>? updatedLast;
  final int updatedMissing;
  final bool isInterpolated;
  final double confidence;

  const _GapFillResult({
    required this.points,
    required this.updatedLast,
    required this.updatedMissing,
    required this.isInterpolated,
    required this.confidence,
  });
}

class _HandBlockInfo {
  final Landmark3D wristInShoulder;
  final Landmark3D palmCenterInShoulder;
  final List<Landmark3D> fingertipsLocal;

  const _HandBlockInfo({
    required this.wristInShoulder,
    required this.palmCenterInShoulder,
    required this.fingertipsLocal,
  });
}

class _FaceBlockInfo {
  final double pitch;
  final double yaw;
  final double roll;

  const _FaceBlockInfo({
    required this.pitch,
    required this.yaw,
    required this.roll,
  });
}
