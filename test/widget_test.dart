import 'package:flutter_test/flutter_test.dart';
import 'package:signia/main.dart';

void main() {
  testWidgets('SigniaApp renders translator shell cleanly', (tester) async {
    await tester.pumpWidget(const SigniaApp());
    await tester.pump();
    expect(find.text('Signia LSC'), findsOneWidget);
    expect(find.text('Listo para traducir'), findsOneWidget);
  });
}
