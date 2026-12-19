import 'dart:math';
import 'package:material_ui/material_ui.dart';
import 'design.dart';
import 'metrics.dart';

String val(double? n) => n == null ? '—' : n.toStringAsFixed(1);

class ReportView extends StatelessWidget {
  final Report report;
  const ReportView(this.report, {super.key});
  @override
  Widget build(BuildContext context) {
    final r = report;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        panel([
          label('DELIVERY REPORT'),
          small,
          head('${val(average(r.clean))} km/h average'),
          Text(
            '${r.detected} of ${r.frames} frames tracked   ·   ${r.focal.toStringAsFixed(1)} px effective focal length',
          ),
          if (r.refined > 0) Text('ONNX refined ${r.refined} frames.'),
          if (r.detected / r.frames < .55 || r.clean.length < 3) ...[
            gap,
            note(
              'Tracking was intermittent or too few reliable samples remain. Check lighting and framing before relying on speed.',
            ),
          ],
          gap,
          Text(
            'Possible bounces  ·  ${r.events.length}',
            style: const TextStyle(fontWeight: FontWeight.bold),
          ),
          for (final e in r.events)
            Text('${e.t.toStringAsFixed(3)} s   •   ${val(e.angle)}° change'),
          small,
          const Text(
            'Sharp turns can indicate a bounce. Speed summaries exclude ±0.15 s around these events. Direction change includes gravity.',
          ),
        ]),
        gap,
        for (final (title, unit, data) in [
          ('Speed', 'km/h', r.speed),
          ('Acceleration', 'm/s²', r.acceleration),
          ('3D direction change', '°/s', r.turn),
        ]) ...[Plot(title, unit, data, r), gap],
      ],
    );
  }
}

class Plot extends StatefulWidget {
  final String title, unit;
  final List<Sample> points;
  final Report report;
  const Plot(this.title, this.unit, this.points, this.report, {super.key});
  @override
  State<Plot> createState() => _PlotState();
}

class _PlotState extends State<Plot> {
  double? start, end, cursor;
  @override
  Widget build(BuildContext c) {
    final pts = widget.points;
    if (pts.isEmpty)
      return panel([
        head(widget.title),
        small,
        const Text('More continuous detections needed.'),
      ]);
    final left = pts.first.t, right = pts.last.t;
    final a = min(start ?? left, end ?? right),
        b = max(start ?? left, end ?? right);
    final filtered = pts
        .where(
          (p) =>
              p.t >= a &&
              p.t <= b &&
              (widget.title != 'Speed' || !widget.report.nearBounce(p.t)),
        )
        .toList();
    final values = filtered.map((p) => p.value);
    final nearest = cursor == null
        ? null
        : pts.reduce(
            (x, y) => (x.t - cursor!).abs() < (y.t - cursor!).abs() ? x : y,
          );
    return panel([
      head(widget.title),
      Text(widget.unit),
      small,
      Text(
        filtered.isEmpty
            ? 'No eligible samples in range'
            : 'Min ${val(values.reduce(min))}    Avg ${val(average(filtered))}    Max ${val(values.reduce(max))}    ·    ${filtered.length} points',
      ),
      gap,
      LayoutBuilder(
        builder: (ctx, box) {
          double time(Offset x) =>
              left + (right - left) * (x.dx / box.maxWidth).clamp(0, 1);
          return MouseRegion(
            onHover: (e) => setState(() => cursor = time(e.localPosition)),
            child: GestureDetector(
              behavior: HitTestBehavior.opaque,
              onTapUp: (e) => setState(() => cursor = time(e.localPosition)),
              onHorizontalDragStart: (e) =>
                  setState(() => end = start = time(e.localPosition)),
              onHorizontalDragUpdate: (e) =>
                  setState(() => cursor = end = time(e.localPosition)),
              child: CustomPaint(
                size: Size(box.maxWidth, 128),
                painter: _Line(pts, widget.report.events, nearest, a, b),
              ),
            ),
          );
        },
      ),
      small,
      Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Text('${left.toStringAsFixed(2)} s'),
          Text('${right.toStringAsFixed(2)} s'),
        ],
      ),
      Text(
        nearest == null
            ? 'Tap a point or drag to select a range.'
            : '${nearest.t.toStringAsFixed(3)} s    ·    ${val(nearest.value)} ${widget.unit}',
      ),
      if (start != null)
        TextButton(
          onPressed: () => setState(() => start = end = cursor = null),
          child: Text(
            'Clear range  ${a.toStringAsFixed(2)}–${b.toStringAsFixed(2)} s',
          ),
        ),
    ]);
  }
}

class _Line extends CustomPainter {
  final List<Sample> series;
  final List<Bounce> events;
  final Sample? current;
  final double a, b;
  _Line(this.series, this.events, this.current, this.a, this.b);
  @override
  void paint(Canvas c, Size s) {
    final first = series.first.t,
        last = series.last.t,
        peak = max(.001, series.map((p) => p.value).reduce(max));
    double x(double t) => (t - first) * s.width / max(1e-8, last - first);
    Offset coord(Sample p) =>
        Offset(x(p.t), s.height - 4 - (s.height - 10) * p.value / peak);
    final pen = Paint()..color = const Color(0xffdee6e2);
    for (int i = 0; i <= 4; i++) {
      c.drawLine(
        Offset(0, i * s.height / 4),
        Offset(s.width, i * s.height / 4),
        pen,
      );
    }
    if (a > first || b < last)
      c.drawRect(Rect.fromLTRB(x(a), 0, x(b), s.height), pen..color = lime);
    for (final e in events.where((e) => e.t >= first && e.t <= last)) {
      c.drawLine(
        Offset(x(e.t), 0),
        Offset(x(e.t), s.height),
        pen
          ..color = rust
          ..strokeWidth = 1.6,
      );
    }
    final path = Path()..moveTo(0, coord(series.first).dy);
    for (final p in series) {
      final pt = coord(p);
      path.lineTo(pt.dx, pt.dy);
    }
    c.drawPath(
      path,
      pen
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2.6
        ..color = teal,
    );
    if (current != null || series.length == 1)
      c.drawCircle(
        coord(current ?? series.first),
        5,
        pen
          ..style = PaintingStyle.fill
          ..color = rust,
      );
  }

  @override
  bool shouldRepaint(covariant _Line old) => true;
}
