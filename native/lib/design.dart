import 'package:material_ui/material_ui.dart';

const ink = Color(0xff102e2b),
    teal = Color(0xff00685b),
    lime = Color(0xffd8fb82),
    paper = Color(0xfff4f6f3),
    rust = Color(0xffb23e2f);
const gap = SizedBox(height: 16);
const small = SizedBox(height: 8);
Widget head(String title) => Text(
  title,
  style: const TextStyle(
    fontSize: 20,
    fontWeight: FontWeight.w800,
    letterSpacing: -.5,
    color: ink,
  ),
);
Widget label(String title) => Text(
  title,
  style: const TextStyle(
    fontWeight: FontWeight.w800,
    fontSize: 12,
    letterSpacing: 1.7,
    color: teal,
  ),
);
Widget panel(List<Widget> children, {Color color = Colors.white}) => Container(
  width: double.infinity,
  padding: const EdgeInsets.all(19),
  decoration: BoxDecoration(
    color: color,
    borderRadius: BorderRadius.circular(20),
    border: Border.all(color: const Color(0xffdce5df)),
  ),
  child: Column(
    crossAxisAlignment: CrossAxisAlignment.start,
    children: children,
  ),
);
Widget note(String text) => panel([
  Text(text, style: const TextStyle(color: Color(0xff74380f), fontSize: 14)),
], color: const Color(0xffffefd8));
Widget actions(List<Widget> children) => Wrap(
  spacing: 10,
  runSpacing: 8,
  crossAxisAlignment: WrapCrossAlignment.center,
  children: children,
);
Widget field(
  TextEditingController c,
  String name, {
  String? unit,
  bool number = true,
  ValueChanged<String>? changed,
}) => TextField(
  controller: c,
  keyboardType: number
      ? const TextInputType.numberWithOptions(decimal: true)
      : TextInputType.text,
  onChanged: changed,
  decoration: InputDecoration(labelText: name, suffixText: unit),
);
String describe(Object e) => e is FormatException ? e.message : '$e';
void tell(BuildContext c, Object message) {
  if (!c.mounted) return;
  ScaffoldMessenger.of(c)
    ..hideCurrentSnackBar()
    ..showSnackBar(
      SnackBar(
        content: Text(
          describe(message),
          maxLines: 5,
          overflow: TextOverflow.ellipsis,
        ),
      ),
    );
}

Future<bool> confirm(
  BuildContext c,
  String title,
  String body,
  String action,
) async =>
    await showDialog<bool>(
      context: c,
      builder: (ctx) => AlertDialog(
        title: Text(title),
        content: Text(body),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx, false),
            child: const Text('Cancel'),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(ctx, true),
            child: Text(action),
          ),
        ],
      ),
    ) ??
    false;

class Ball extends CustomPainter {
  const Ball();
  @override
  void paint(Canvas c, Size s) {
    c.scale(s.width / 100, s.height / 100);
    c.drawCircle(
      const Offset(50, 50),
      48,
      Paint()..color = const Color(0xfffa604a),
    );
    c.translate(50, 50);
    c.rotate(.52);
    final pen = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2.3
      ..color = Colors.white;
    for (final x in [-4.0, 4.0]) {
      c.drawPath(
        Path()
          ..moveTo(x, -47)
          ..quadraticBezierTo(x + 14, 0, x, 47),
        pen,
      );
    }
    for (int y = -39; y <= 39; y += 6) {
      final x = 7 * (1 - y * y / (47 * 47));
      c.drawLine(
        Offset(x - 7, y.toDouble()),
        Offset(x + 7, y + 1),
        pen..strokeWidth = 1.9,
      );
    }
  }

  @override
  bool shouldRepaint(covariant Ball old) => false;
}

class Pitch extends CustomPainter {
  const Pitch();
  @override
  void paint(Canvas c, Size s) {
    final w = s.width, h = s.height;
    final paint = Paint()
      ..style = PaintingStyle.stroke
      ..color = Colors.white24
      ..strokeWidth = 1.4;
    for (int i = 0; i < 6; i++) {
      c.drawLine(
        Offset(.35 * w + i * 7, h * .12),
        Offset(i * w * .19, h * 1.16),
        paint,
      );
    }
    for (final f in [.2, .36, .6, .95]) {
      c.drawLine(Offset(0, h * f), Offset(w, h * f), paint);
    }
    final path = Path()
      ..moveTo(-10, h * .32)
      ..quadraticBezierTo(w * .35, -h * .04, w * .50, h * .74)
      ..quadraticBezierTo(w * .72, h * .16, w * .97, h * .45);
    c.drawPath(
      path,
      paint
        ..color = lime
        ..strokeWidth = 2.5,
    );
    c.drawCircle(Offset(w * .5, h * .74), 5, Paint()..color = lime);
    c.save();
    c.translate(w * .7 - 17, h * .37 - 17);
    const Ball().paint(c, const Size.square(34));
    c.restore();
  }

  @override
  bool shouldRepaint(covariant Pitch old) => false;
}
