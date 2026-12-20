import 'dart:async';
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
          const Text(
            'Speed summaries exclude 0.15 s on each side of a bounce. Horizontal swing measures the rate of change in horizontal direction. Positive is right and negative is left.',
          ),
        ]),
        gap,
        panel([
          head('Bounce analysis'),
          small,
          if (r.events.isEmpty)
            const Text('No bounce detected in this interval.')
          else ...[
            for (final (i, event) in r.events.indexed) ...[
              if (i > 0) const Divider(height: 32),
              label('BOUNCE ${i + 1}   ·   ${event.t.toStringAsFixed(3)} s'),
              small,
              _reading('Lateral movement', _direction(event.lateralDeg)),
              _reading(
                'Coefficient of restitution (e)',
                event.restitution.toStringAsFixed(3),
              ),
              if (needsRestitutionWarning(event.restitution))
                note(
                  '⚠ Coefficient of restitution is outside the expected 0–1 range. '
                  'This may be due to insufficient sampling or video resolution.',
                ),
              _reading('Bounce drop from pitch', '${val(event.dropPercent)}%'),
              small,
              Text(
                'Vertical speed before ${event.verticalBefore.toStringAsFixed(2)} m/s'
                '   ·   after ${event.verticalAfter.toStringAsFixed(2)} m/s',
              ),
            ],
            gap,
            const Text(
              'Lateral movement is the horizontal turn at impact. Divide the vertical speed after contact by the speed before it to get e. Bounce drop is 100 × (1 − e²)%.',
            ),
          ],
        ]),
        gap,
        Trail(r, key: ObjectKey(r)),
        gap,
        for (final (title, unit, data) in [
          ('Speed', 'km/h', r.speed),
          ('Horizontal swing', '°/s', r.turn),
        ]) ...[Plot(title, unit, data, r), gap],
      ],
    );
  }

  String _direction(double? degrees) {
    if (degrees == null) return 'Unavailable';
    if (degrees.abs() < .05) return '0.0°';
    return '${val(degrees.abs())}° ${degrees > 0 ? 'right' : 'left'}';
  }

  Widget _reading(String name, String value) => Padding(
    padding: const EdgeInsets.symmetric(vertical: 4),
    child: Row(
      children: [
        Expanded(child: Text(name)),
        const SizedBox(width: 12),
        Text(
          value,
          style: const TextStyle(color: teal, fontWeight: FontWeight.bold),
        ),
      ],
    ),
  );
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
        low = min(0.0, series.map((p) => p.value).reduce(min)),
        peak = max(.001, series.map((p) => p.value).reduce(max));
    double x(double t) => (t - first) * s.width / max(1e-8, last - first);
    Offset coord(Sample p) => Offset(
      x(p.t),
      s.height - 4 - (s.height - 10) * (p.value - low) / (peak - low),
    );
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
    if (low < 0) {
      final zero = coord((t: first, value: 0.0)).dy;
      c.drawLine(
        Offset(0, zero),
        Offset(s.width, zero),
        pen..color = Colors.blueGrey,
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

class Trail extends StatefulWidget {
  final Report data;
  const Trail(this.data, {super.key});
  @override
  State<Trail> createState() => _TrailState();
}

class _TrailState extends State<Trail> {
  int? cursor;
  Timer? playback;
  @override
  void dispose() {
    playback?.cancel();
    super.dispose();
  }

  void togglePlayback(int last) {
    if (playback?.isActive == true) {
      playback?.cancel();
      setState(() {});
      return;
    }
    setState(() => cursor = 0);
    playback = Timer.periodic(const Duration(milliseconds: 35), (timer) {
      if (!mounted) {
        timer.cancel();
        return;
      }
      final next = (cursor ?? 0) + 1;
      if (next >= last) {
        timer.cancel();
        setState(() => cursor = last);
      } else {
        setState(() => cursor = next);
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    final d = widget.data, last = d.path.length - 1, index = cursor ?? last;
    final p = d.path[index];
    return panel([
      Row(
        children: [
          Expanded(child: head('Ball path')),
          IconButton(
            tooltip: playback?.isActive == true
                ? 'Stop replay'
                : 'Replay path',
            onPressed: () => togglePlayback(last),
            icon: Icon(
              playback?.isActive == true ? Icons.stop : Icons.play_arrow,
            ),
          ),
        ],
      ),
      small,
      const Text(
        'Scrub through time to see the center and radius in the source frame.',
      ),
      small,
      Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxHeight: 300),
          child: AspectRatio(
            aspectRatio: d.width / d.height,
            child: CustomPaint(painter: _Trail(d, index)),
          ),
        ),
      ),
      Slider(
        value: index.toDouble(),
        max: last.toDouble(),
        divisions: last,
        label: '${p.t.toStringAsFixed(3)} s',
        onChanged: (v) {
          playback?.cancel();
          setState(() => cursor = v.round());
        },
      ),
      Text(
        '${p.t.toStringAsFixed(3)} s   ·   Center (${val(p.ball.x)}, ${val(p.ball.y)}) px   ·   Radius ${val(p.ball.r)} px',
      ),
    ]);
  }
}

class _Trail extends CustomPainter {
  final Report d;
  final int index;
  _Trail(this.d, this.index);
  @override
  void paint(Canvas c, Size s) {
    c.save();
    c.clipRect(Offset.zero & s);
    c.drawColor(Colors.white, BlendMode.src);
    final k = s.width / d.width;
    final stroke = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1;
    for (int i = 0; i <= index; i++) {
      final p = d.path[i], b = p.ball, here = Offset(k * b.x, k * b.y);
      stroke.color = i == index ? rust : const Color(0x60158372);
      if (i > 0 &&
          p.track == d.path[i - 1].track &&
          p.t - d.path[i - 1].t <= .25) {
        final a = d.path[i - 1].ball;
        c.drawLine(Offset(k * a.x, k * a.y), here, stroke);
      }
      c.drawCircle(here, b.r * k, stroke);
      c.drawCircle(
        here,
        i == index ? 2.4 : 1.0,
        Paint()..color = i == index ? rust : teal,
      );
    }
    c.restore();
  }

  @override
  bool shouldRepaint(_Trail old) => index != old.index || d != old.d;
}
