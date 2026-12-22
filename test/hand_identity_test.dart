import 'package:flutter_test/flutter_test.dart';
import 'package:signia/camera/hand_identity_tracker.dart';
import 'package:signia/camera/holistic_frame.dart';
import 'package:signia/ml/avatar_pose_3d.dart';

List<Landmark3D> hand(double x, bool left) => AvatarPose3D.buildProceduralHand(
  Landmark3D(x, 0.48, 0),
  isLeft: left,
  curl: 0.04,
);

HolisticFrame frame(
  int t,
  List<Landmark3D> l,
  List<Landmark3D> r, {
  List<PoseLandmark> pose = const [],
  List<Landmark3D> face = const [],
}) => HolisticFrame(
  timestampMs: t,
  frameWidth: 480,
  frameHeight: 640,
  isFrontCamera: true,
  pose: pose,
  face: face,
  leftHand: l,
  rightHand: r,
);

void main() {
  test(
    'a single hand stays on its arm through a duplicate and a label swap',
    () {
      final tracker = HandIdentityTracker();
      tracker.update(frame(0, [], hand(0.28, false)));
      final duplicate = tracker.update(
        frame(70, hand(0.32, false), hand(0.31, false)),
      );
      expect(duplicate.hasLeftHand, isFalse);
      expect(duplicate.hasRightHand, isTrue);
      final swapped = tracker.update(frame(140, hand(0.36, false), []));
      final pose = AvatarPose3D.fromHolisticFrame(swapped);
      expect(pose.leftHand, isEmpty);
      expect(pose.rightHand, hasLength(21));
      expect(pose.leftWrist.y, greaterThan(1));
      final later = tracker.update(frame(510, hand(0.36, true), []));
      expect(later.hasLeftHand, isTrue);
    },
  );

  test('touching wrists and crossing trajectories retain both hands', () {
    final tracker = HandIdentityTracker();
    for (int i = 0; i <= 6; i++) {
      final l = hand(0.80 - 0.10 * i, true);
      final r = hand(0.20 + 0.10 * i, false);
      final input = i == 4 ? frame(i * 80, r, l) : frame(i * 80, l, r);
      final out = tracker.update(input);
      expect(out.leftHand, same(l), reason: 'left at $i');
      expect(out.rightHand, same(r), reason: 'right at $i');
    }
  });

  test('body wrists resolve swapped labels before avatar transforms', () {
    final body = List.filled(33, const PoseLandmark(0.5, 0.55, 0));
    body[15] = const PoseLandmark(0.72, 0.48, 0);
    body[16] = const PoseLandmark(0.27, 0.48, 0);
    final l = hand(0.72, true), r = hand(0.27, false);
    final result = HandIdentityTracker().update(frame(0, r, l, pose: body));
    expect(result.leftHand, same(l));
    expect(result.rightHand, same(r));
  });

  test('only the hand reaching the temple receives the contact target', () {
    final face = List.filled(52, const Landmark3D(0.5, 0.20, 0));
    face[44] = const Landmark3D(0.5, 0.08, 0);
    face[45] = const Landmark3D(0.5, 0.38, 0);
    face[46] = const Landmark3D(0.38, 0.22, 0);
    face[47] = const Landmark3D(0.62, 0.22, 0);
    final pose = AvatarPose3D.fromHolisticFrame(
      frame(0, [], hand(0.33, false), face: face),
    );
    expect(pose.rightTempleContact, greaterThan(0.95));
    expect(pose.leftTempleContact, 0);
    final far = AvatarPose3D.fromHolisticFrame(
      frame(75, [], hand(0.10, false), face: face),
    );
    expect(far.rightTempleContact, 0);
    expect(
      AvatarPose3D.fromJson(pose.toJson()).rightTempleContact,
      pose.rightTempleContact,
    );
  });

  test('self-corrects after a noisy mislabeled entry frame instead of locking forever', () {
    final tracker = HandIdentityTracker();
    // Frame 0: noisy entry frame puts right hand into left slot
    tracker.update(frame(0, hand(0.30, false), []));
    // Frames 1..4: detector consistently reports it as rightHand
    HolisticFrame latest = frame(0, [], []);
    for (int i = 1; i <= 4; i++) {
      latest = tracker.update(frame(i * 50, [], hand(0.30 + i * 0.005, false)));
    }
    expect(latest.hasRightHand, isTrue);
    expect(latest.hasLeftHand, isFalse);
  });

  test('switching from right hand to opposite left hand quickly does not confuse them', () {
    final tracker = HandIdentityTracker();
    final f0 = tracker.update(frame(0, [], hand(0.25, false)));
    expect(f0.hasRightHand, isTrue);
    // 120 ms later, right hand disappears and left hand appears on the opposite side (x=0.76)
    final f1 = tracker.update(frame(120, hand(0.76, true), []));
    expect(f1.hasLeftHand, isTrue);
    expect(f1.hasRightHand, isFalse);
  });
}
