// Run from the repo root with: dart training/build_hand_templates.dart
// Uses the same local LSC50 landmark files as training/dataset.py.
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:signia/camera/holistic_frame.dart';
import 'package:signia/ml/hand_motion_matcher.dart';

List<List<Landmark3D>> _read(File file) {
  final lines = file.readAsLinesSync();
  return [for (int i = 1; i < lines.length; i += 3) _parse(lines[i])];
}

List<Landmark3D> _parse(String row) {
  final p = row
      .split(',')
      .skip(1)
      .take(63)
      .map((x) => double.tryParse(x) ?? double.nan)
      .toList();
  if (p.length != 63 || !p.every((v) => v.isFinite) || p.every((v) => v == 0)) {
    return [];
  }
  return [for (int j = 0; j < 63; j += 3) Landmark3D(p[j], p[j + 1], p[j + 2])];
}

void main(List<String> args) {
  final names =
      jsonDecode(File('training/lsc50_labels.json').readAsStringSync()) as List;
  final labels =
      jsonDecode(File('assets/ml/labels.json').readAsStringSync())['labels']
          as List;
  const base = 'training/data/lsc50/LANDMARKS/HANDS_LANDMARKS';
  final files =
      Directory('$base/LEFT_HAND_LANDMARKS')
          .listSync()
          .whereType<File>()
          .where((f) => f.path.endsWith('.csv'))
          .toList()
        ..sort((a, b) => a.path.compareTo(b.path));
  final output = <double>[];
  final samples = <({int who, int label, HandMotion motion})>[];
  for (final file in files) {
    final name = file.uri.pathSegments.last;
    final parts = name.split('_');
    final label = labels.indexWhere(
      (entry) => entry['name'] == names[int.parse(parts.first)],
    );
    if (label <= 0) throw StateError('Unmapped class $name');
    final left = _read(file),
        right = _read(File('$base/RIGHT_HAND_LANDMARKS/$name'));
    final frames = [
      for (int i = 0; i < left.length && i < right.length; i++)
        HolisticFrame(
          timestampMs: i * 99,
          frameWidth: 1280,
          frameHeight: 720,
          isFrontCamera: false,
          pose: const [],
          face: const [],
          leftHand: left[i],
          rightHand: right[i],
        ),
    ];
    final motion = HandMotion.extract(frames);
    if (motion == null) continue;
    samples.add((who: int.parse(parts[1]), label: label, motion: motion));
    output.add(label.toDouble());
    output.addAll(motion.values);
  }
  if (samples.map((s) => s.label).toSet().length != names.length) {
    throw StateError('Missing LSC50 classes');
  }
  if (args.contains('--validate')) {
    for (final who in samples.map((s) => s.who).toSet()) {
      final matcher = HandMotionMatcher(
        Float32List.fromList([
          for (final s in samples)
            if (s.who != who) ...[s.label.toDouble(), ...s.motion.values],
        ]),
      );
      for (final s in samples.where((s) => s.who == who)) {
        final m = matcher.nearest(s.motion);
        stdout.writeln(
          '$who ${s.label} ${m.index} ${m.error} ${m.ratio} ${s.motion.motion} ${s.motion.count}',
        );
      }
    }
  }
  final data = Float32List.fromList(output);
  File('assets/ml/hand_motion.bin').writeAsBytesSync(data.buffer.asUint8List());
  stderr.writeln('${samples.length} templates');
}
