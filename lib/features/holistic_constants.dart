/// Shared constants for the 509-dim 3D holistic feature vector.
///
/// Must stay 100% synchronized with `training/features.py` and
/// `CameraHolisticController.kt`.
class HolisticConstants {
  HolisticConstants._();

  static const int sequenceLength = 48;
  static const int featureDim = 509;
  static const int maxInterpolationGap = 3;

  // Block dimensions
  static const int poseDim = 39; // 13 * 3
  static const int handDim = 85; // 3 + 60 + 5 + 10 + 4 + 3
  static const int faceDim = 166; // 52 * 3 + 3 + 7
  static const int relationsDim = 22; // 16 + 1 + 1 + 1 + 3
  static const int kinematicStateDim = 48; // 6 + 6 + 30 + 6
  static const int dynamicsDim = 99; // 48 + 48 + 3
  static const int masksDim = 13; // 3 + 7 + 3

  // Block start offsets inside the 509-dim feature vector
  static const int poseOffset = 0;
  static const int leftHandOffset = poseOffset + poseDim; // 39
  static const int rightHandOffset = leftHandOffset + handDim; // 124
  static const int faceOffset = rightHandOffset + handDim; // 209
  static const int relationsOffset = faceOffset + faceDim; // 375
  static const int dynamicsOffset = relationsOffset + relationsDim; // 397
  static const int masksOffset = dynamicsOffset + dynamicsDim; // 496

  /// 13 key upper-body & torso pose landmark indices from MediaPipe Pose (33 pts).
  static const List<int> poseKeyIndices = [
    0, // nose
    2, // left eye
    5, // right eye
    7, // left ear
    8, // right ear
    11, // left shoulder
    12, // right shoulder
    13, // left elbow
    14, // right elbow
    15, // left wrist
    16, // right wrist
    23, // left hip
    24, // right hip
  ];

  /// 6 upper-limb joints whose individual visibility is included in Block F.
  static const List<int> poseVisibilityJointIndices = [
    11, 12, 13, 14, 15, 16,
  ];

  /// Exact 52-point semantic RNM subset indices into MediaPipe Face Mesh (468 pts).
  static const List<int> faceSubsetIndices = [
    // Left eyebrow (0..4)
    70, 63, 105, 66, 107,
    // Right eyebrow (5..9)
    336, 296, 334, 293, 300,
    // Left eye (10..15)
    33, 160, 158, 133, 153, 144,
    // Right eye (16..21)
    362, 385, 387, 263, 373, 380,
    // Nose (22..27)
    168, 6, 197, 1, 98, 327,
    // Outer lips (28..37)
    61, 40, 37, 0, 267, 270, 291, 314, 17, 84,
    // Inner lips (38..43)
    78, 81, 13, 311, 308, 14,
    // Contour / forehead / chin / cheeks (44..51)
    10, 152, 234, 454, 172, 397, 50, 280,
  ];

  // Key indices inside the 52-point face subset
  static const int faceIdxLeftBrowMid = 2; // 105
  static const int faceIdxLeftBrowInner = 4; // 107
  static const int faceIdxRightBrowInner = 5; // 336
  static const int faceIdxRightBrowMid = 7; // 334
  static const int faceIdxLeftEyeOuter = 10; // 33
  static const int faceIdxLeftEyeUpper1 = 11; // 160
  static const int faceIdxLeftEyeUpper2 = 12; // 158
  static const int faceIdxLeftEyeInner = 13; // 133
  static const int faceIdxLeftEyeLower2 = 14; // 153
  static const int faceIdxLeftEyeLower1 = 15; // 144
  static const int faceIdxRightEyeInner = 16; // 362
  static const int faceIdxRightEyeUpper1 = 17; // 385
  static const int faceIdxRightEyeUpper2 = 18; // 387
  static const int faceIdxRightEyeOuter = 19; // 263
  static const int faceIdxRightEyeLower2 = 20; // 373
  static const int faceIdxRightEyeLower1 = 21; // 380
  static const int faceIdxNoseTip = 25; // 1
  static const int faceIdxLipLeftCorner = 28; // 61
  static const int faceIdxLipRightCorner = 34; // 291
  static const int faceIdxLipUpperInner = 40; // 13
  static const int faceIdxLipLowerInner = 43; // 14
  static const int faceIdxForehead = 44; // 10
  static const int faceIdxChin = 45; // 152

  /// Fingertip indices in MediaPipe Hand (21 pts).
  static const List<int> fingertipIndices = [4, 8, 12, 16, 20];

  /// 10 finger joint angle triplets (a, b, c) computing cos(angle at b):
  /// 2 angles per finger (MCP/IP for thumb, PIP & DIP for index..pinky).
  static const List<List<int>> fingerAngleTriplets = [
    [1, 2, 3], // thumb MCP
    [2, 3, 4], // thumb IP
    [5, 6, 7], // index PIP
    [6, 7, 8], // index DIP
    [9, 10, 11], // middle PIP
    [10, 11, 12], // middle DIP
    [13, 14, 15], // ring PIP
    [14, 15, 16], // ring DIP
    [17, 18, 19], // pinky PIP
    [18, 19, 20], // pinky DIP
  ];
}
