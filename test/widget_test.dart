import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:signia/main.dart';

void main() {
  testWidgets('SigniaApp renders 3-tab shell and switches cleanly', (tester) async {
    await tester.pumpWidget(const SigniaApp());
    await tester.pump();

    // Initial tab: Traducir (full-bleed camera + live 3D avatar + voice dock)
    expect(find.text('Signia LSC'), findsOneWidget);
    expect(find.text('Hablar'), findsOneWidget);

    // Switch to Aprender tab
    await tester.tap(find.text('Aprender'));
    await tester.pumpAndSettle();
    expect(find.text('Aprender LSC'), findsOneWidget);
    expect(find.text('Lecciones por tema'), findsOneWidget);

    // Switch to Calibrar tab
    await tester.tap(find.text('Calibrar'));
    await tester.pumpAndSettle();
    expect(find.text('Calibrar y Enseñar Señas'), findsOneWidget);
  });

  testWidgets('SigniaApp renders without horizontal overflow on narrow 320px phone', (tester) async {
    tester.view.physicalSize = const Size(320, 680);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(() {
      tester.view.resetPhysicalSize();
      tester.view.resetDevicePixelRatio();
    });

    // Use fixed pumps: the looping 3D avatar animation is visible on this
    // taller viewport, so pumpAndSettle would never settle.
    await tester.pumpWidget(const SigniaApp());
    await tester.pump();
    expect(find.text('Signia LSC'), findsOneWidget);
    expect(tester.takeException(), isNull);

    await tester.tap(find.text('Aprender'));
    await tester.pump(const Duration(milliseconds: 400));
    expect(find.text('Aprender LSC'), findsOneWidget);
    expect(tester.takeException(), isNull);

    await tester.tap(find.text('Calibrar'));
    await tester.pump(const Duration(milliseconds: 400));
    expect(find.text('Calibrar y Enseñar Señas'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });
}
