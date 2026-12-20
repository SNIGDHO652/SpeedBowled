import 'dart:isolate';
import 'dart:io';
import 'dart:math';
import 'package:material_ui/material_ui.dart';
import 'profiles.dart';
import 'vision.dart';
import 'media.dart';
import 'design.dart';

class Editor extends StatefulWidget {
  final Profile? current;
  final Photo? frame;
  const Editor(this.current, {this.frame, super.key});
  @override
  State<Editor> createState() => _EditorState();
}

class _EditorState extends State<Editor> {
  final fields = <TextEditingController>[];
  Profile? get old => widget.current;
  Photo? photo;
  double? measuredFocal;
  int? measuredWidth, measuredHeight;
  Measured? measurement;
  bool busy = false, manual = false;
  String? error;
  @override
  void initState() {
    super.initState();
    manual = old != null;
    for (final v in [
      old?.name ?? '',
      old?.diameter ?? 7.25,
      old?.focal ?? '',
      ...old?.rule.hsv ?? [0, 220, 190],
      ...old?.rule.tolerance ?? [10, 40, 40],
    ]) {
      fields.add(TextEditingController(text: '$v'));
    }
  }

  @override
  void dispose() {
    for (final c in fields) {
      c.dispose();
    }
    super.dispose();
  }

  double number(int i) {
    final n = double.tryParse(fields[i].text.trim());
    if (n == null || !n.isFinite)
      throw const FormatException('Enter a number for each camera setting.');
    return n;
  }

  int whole(int i) {
    final v = number(i);
    if (v != v.round())
      throw const FormatException('Use whole HSV values.');
    return v.round();
  }

  List<double> get tolerance {
    final t = [number(6), number(7), number(8)];
    if (t.any((x) => x < 0 || x > 100))
      throw const FormatException('Use tolerances from 0 to 100%.');
    return t;
  }

  Future<void> load(String kind) async {
    setState(() {
      busy = true;
      error = null;
    });
    Media? f;
    try {
      f = kind == 'snap' ? await capture(context, false) : await pick(kind);
      if (f == null) return;
      final path = f.path;
      photo = kind == 'video'
          ? await Isolate.run(() => inspect(path).preview)
          : await Isolate.run(() => readPhoto(File(path).readAsBytesSync()));
      measurement = null;
    } catch (e) {
      error = describe(e);
    } finally {
      await f?.clean();
      if (mounted) setState(() => busy = false);
    }
  }

  Future<void> measure(Offset tap, double layoutWidth) async {
    final pic = photo!;
    final scale = pic.width / layoutWidth;
    final x = min(pic.width - 1, (tap.dx * scale).round()),
        y = min(pic.height - 1, (tap.dy * scale).round());
    setState(() {
      busy = true;
      measurement = null;
      error = null;
    });
    try {
      final d = number(1), tol = tolerance;
      final m = await Isolate.run(() => calibrate(pic, x, y, d, tol));
      if (!mounted) return;
      measurement = m;
      measuredFocal = m.focal;
      measuredWidth = pic.width;
      measuredHeight = pic.height;
      final vals = [m.focal, ...m.rule.hsv];
      for (int i = 0; i < vals.length; i++) {
        fields[i + 2].text = vals[i].toString();
      }
    } catch (e) {
      error = describe(e);
    } finally {
      if (mounted) setState(() => busy = false);
    }
  }

  void save() {
    try {
      if (!manual && measurement == null)
        throw const FormatException('Tap the ball to measure it first.');
      final focal = number(2);
      final keepReference = focal == (measuredFocal ?? old?.focal);
      final p = Profile(
        old?.id ?? DateTime.now().microsecondsSinceEpoch.toString(),
        fields[0].text.trim(),
        focal,
        number(1),
        (keepReference ? measuredWidth ?? old?.width : null) ?? widget.frame?.width,
        (keepReference ? measuredHeight ?? old?.height : null) ?? widget.frame?.height,
        (hsv: [whole(3), whole(4), whole(5)], tolerance: tolerance),
      );
      Navigator.pop(context, Profile.from(p.toJson()));
    } catch (e) {
      setState(() => error = describe(e));
    }
  }

  void invalidate(String _) {
    if (!manual) setState(() => measurement = null);
  }

  Widget row(int first, List<String> names, {bool percent = false}) => Row(
    children: [
      for (int i = 0; i < names.length; i++) ...[
        if (i > 0) const SizedBox(width: 8),
        Expanded(
          child: field(
            fields[first + i],
            names[i],
            unit: percent ? '%' : null,
            changed: invalidate,
          ),
        ),
      ],
    ],
  );
  @override
  Widget build(BuildContext c) {
    final pic = photo, m = measurement;
    return Scaffold(
      appBar: AppBar(title: Text(old == null ? 'New camera' : 'Edit camera')),
      body: SafeArea(
        child: AbsorbPointer(
          absorbing: busy,
          child: SingleChildScrollView(
            padding: const EdgeInsets.all(16),
            child: Center(
              child: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 630),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    panel([
                      label('CAMERA PROFILE'),
                      gap,
                      field(fields[0], 'Camera name', number: false),
                      gap,
                      field(
                        fields[1],
                        'Ball diameter',
                        unit: 'cm',
                        changed: invalidate,
                      ),
                      gap,
                      SegmentedButton<bool>(
                        showSelectedIcon: false,
                        segments: const [
                          ButtonSegment(value: false, label: Text('Calibrate')),
                          ButtonSegment(
                            value: true,
                            label: Text('Enter pixels'),
                          ),
                        ],
                        selected: {manual},
                        onSelectionChanged: (v) => setState(() {
                          manual = v.first;
                          measurement = null;
                          error = null;
                        }),
                      ),
                    ]),
                    gap,
                    panel([
                      if (manual) ...[
                        head('Lens settings'),
                        small,
                        const Text(
                          'Use the focal length in pixels for your video. Frame dimensions are read automatically.',
                        ),
                        gap,
                        field(fields[2], 'Focal length', unit: 'px'),
                        gap,
                        const Text(
                          'Ball color in OpenCV HSV. Default is red. For a different ball, calibrate from a photo.',
                        ),
                        gap,
                        row(3, ['H 0–179', 'S 0–255', 'V 0–255']),
                      ] else ...[
                        head('Place the ball 1 m away'),
                        small,
                        const Text(
                          'Use the same lens, orientation and zoom as the delivery. For a matching video crop, import a reference clip with the ball in its first frame.',
                        ),
                        gap,
                        actions([
                          FilledButton.icon(
                            onPressed: () => load('snap'),
                            icon: const Icon(Icons.camera_alt_outlined),
                            label: const Text('Take photo'),
                          ),
                          OutlinedButton(
                            onPressed: () => load('image'),
                            child: const Text('Photo file'),
                          ),
                          OutlinedButton(
                            onPressed: () => load('video'),
                            child: const Text('Video frame'),
                          ),
                        ]),
                        if (pic != null) ...[
                          gap,
                          label('TAP THE CENTER OF THE BALL'),
                          small,
                          LayoutBuilder(
                            builder: (c, b) => GestureDetector(
                              onTapUp: (d) =>
                                  measure(d.localPosition, b.maxWidth),
                              child: AspectRatio(
                                aspectRatio: pic.width / pic.height,
                                child: Stack(
                                  fit: StackFit.expand,
                                  children: [
                                    Image.memory(pic.bytes, fit: BoxFit.fill),
                                    if (m != null)
                                      CustomPaint(
                                        painter: _Ring(
                                          m.circle.x,
                                          m.circle.y,
                                          m.circle.r,
                                          pic.width,
                                        ),
                                      ),
                                  ],
                                ),
                              ),
                            ),
                          ),
                          if (m != null) ...[
                            gap,
                            head('${m.focal.toStringAsFixed(2)} px'),
                            Text(
                              'Ø ${(2 * m.circle.r).toStringAsFixed(2)} px    •    ${pic.width} × ${pic.height}    •    HSV ${m.rule.hsv}',
                            ),
                            if (m.circularity < .60)
                              note(
                                'The region looks irregular. Check the ring before saving.',
                              ),
                          ],
                        ],
                      ],
                      gap,
                      const Text('HSV tolerances'),
                      small,
                      row(6, ['Hue', 'Sat.', 'Value'], percent: true),
                      if (busy) ...[gap, const LinearProgressIndicator()],
                      if (error != null) ...[gap, note(error!)],
                      gap,
                      SizedBox(
                        width: double.infinity,
                        child: FilledButton.icon(
                          onPressed: busy ? null : save,
                          icon: const Icon(Icons.check),
                          label: const Text('Save camera'),
                        ),
                      ),
                    ]),
                  ],
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _Ring extends CustomPainter {
  final double x, y, r;
  final int width;
  _Ring(this.x, this.y, this.r, this.width);
  @override
  void paint(Canvas c, Size s) {
    final k = s.width / width, p = Offset(x * k, y * k);
    c.drawCircle(
      p,
      r * k,
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2.5
        ..color = lime,
    );
    c.drawCircle(p, 2, Paint()..color = Colors.white);
  }

  @override
  bool shouldRepaint(covariant _Ring other) => true;
}
