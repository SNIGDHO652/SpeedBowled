import 'dart:convert';
import 'dart:io';
import 'dart:isolate';
import 'dart:math';

import 'package:archive/archive.dart' show getCrc32;
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import 'design.dart';
import 'learning.dart';
import 'media.dart';
import 'vision.dart';

const modelNames = {
  'starter': 'Starter · synthetic cricket balls',
  'refiner': 'Imported model',
  'personal': 'Trained copy',
};
File modelFile(Directory root, String id) =>
    File('${root.path}/${id == 'starter' ? 'starter-v1' : id}.onnx');

Future<void> _write(File file, List<int> bytes) async {
  final tmp = File('${file.path}.part');
  try {
    await tmp.writeAsBytes(bytes, flush: true);
    await tmp.rename(file.path);
  } finally {
    if (await tmp.exists()) await tmp.delete();
  }
}

Future<void> ensureStarter(Directory root) async {
  final file = modelFile(root, 'starter');
  if (!await file.exists()) {
    final b = await rootBundle.load('assets/starter.onnx');
    await _write(file, b.buffer.asUint8List(b.offsetInBytes, b.lengthInBytes));
  }
}

Future<bool> importOnnx(BuildContext context, Directory root) async {
  if (!await confirm(
    context,
    'Load a trusted ONNX file?',
    'Use your own SpeedBowled export or a file you trust, up to 64 MiB. A successful import replaces the previous imported copy. The built-in model stays available.',
    'Choose file',
  ))
    return false;
  final f = await pick('model');
  if (f == null) return false;
  final dest = modelFile(root, 'refiner'), tmp = File('${dest.path}.part');
  try {
    await File(f.path).copy(tmp.path);
    final path = tmp.path;
    try {
      await Isolate.run(() => testModel(path));
    } catch (_) {
      throw const FormatException(
        'Cannot run this network. Choose a SpeedBowled ONNX model with a 64 × 64 RGB input and three or four float outputs.',
      );
    }
    await tmp.rename(dest.path);
    return true;
  } finally {
    await f.clean();
    if (await tmp.exists()) await tmp.delete();
  }
}

const guide = [
  '1. Choose a model. The starter learned from synthetic cricket-ball crops. For another model, load a trusted SpeedBowled ONNX export. OpenCV always locates candidates. The model can only rank or correct those candidates.',
  '2. Open a video or use the current clip. No analysis or camera profile is needed to label a frame. Keep the camera still and upright, use high resolution, short exposure and good lighting. Avoid digital zoom.',
  '3. Drag the slider, step one frame at a time or enter a frame number. Choose clear frames throughout the delivery, including places where the tracker missed or mismeasured the ball.',
  '4. Tap the ball in the full frame. In the enlarged view tap the exact center, then the outside edge. Check the ring, adjust the radius in pixels or redraw. Skip occluded or severely blurred balls.',
  '5. Choose Training or Validation before the first save in each clip. Save to create five crops. Return to a frame to replace or delete its label. One clip stays in one group. Use a separate delivery for validation.',
  '6. Aim for a few dozen varied labels across distances and lighting. Train a copy to update only the final center and radius weights. The classifier stays fixed. SpeedBowled uses OpenCL where supported and falls back to CPU.',
  '7. Compare errors on 64 × 64 crops. Lower is better. Training errors can look good even when a model performs poorly on new footage. Discard a worse result. Export a backup before replacing a trained copy.',
  '8. Apply the copy, return to Analyze and run the delivery again. Compare with assistance off in Model. A missed OpenCV candidate still requires checking ball color and tolerances. Correct labels cannot fix calibration errors.',
  '9. Labels and crops stay on this device. Re-select your saved model after restarting. Export ONNX to use it on other devices. Export a ZIP of crops and labels.csv for external training. Removing the app may erase local data.',
];

class ImprovePage extends StatefulWidget {
  final Directory root;
  final String initial;
  final String? path;
  final Movie? movie;
  final double time;
  final ValueChanged<String> onSelect;
  final Future<void> Function(Media, Movie) onVideo;
  const ImprovePage({
    super.key,
    required this.root,
    required this.initial,
    required this.path,
    required this.movie,
    required this.time,
    required this.onSelect,
    required this.onVideo,
  });
  @override
  State<ImprovePage> createState() => _ImprovePageState();
}

class _ImprovePageState extends State<ImprovePage> {
  late String selected = widget.initial;
  late String? path = widget.path;
  late Movie? movie = widget.movie;
  late File db = File('${widget.root.path}/labels-v1.json');
  final position = TextEditingController();
  List<Item> rows = [];
  String clip = '', split = 'train';
  int index = 0;
  double? slider;
  Offset? focus, center;
  double? radius;
  Photo? image;
  bool busy = false;
  String? problem;
  Result? trial;
  String get keyId => '$clip/$index';
  Item? get saved => rows.where((row) => row['key'] == keyId).firstOrNull;
  File get base => modelFile(widget.root, selected);
  @override
  void initState() {
    super.initState();
    try {
      rows = readLabels(db.path);
    } catch (_) {
      problem = 'Cannot read saved labels. Restore the label file or clear it before saving new ones.';
    }
    final v = movie;
    if (v != null) {
      try {
        setClip(v, clipKey(v, path!));
      } on FileSystemException {
        movie = null;
        path = null;
        WidgetsBinding.instance.addPostFrameCallback((_) {
          if (mounted) tell(context, 'Reopen the clip to label it.');
        });
        return;
      }
      final i = (widget.time * v.fps).round().clamp(0, v.count - 1);
      if (i > 0)
        WidgetsBinding.instance.addPostFrameCallback((_) {
          if (mounted) seek(i);
        });
    }
  }

  @override
  void dispose() {
    position.dispose();
    super.dispose();
  }

  Future<void> work(Future<void> Function() task) async {
    if (busy) return;
    setState(() => busy = true);
    try {
      await task();
    } catch (e) {
      if (mounted) tell(context, e);
    } finally {
      if (mounted) setState(() => busy = false);
    }
  }

  // File pickers on Android may return a new path on each open. Use small
  // samples of the recording, including frames beyond a shared intro.
  String clipKey(Movie v, String source) {
    final file = File(source).openSync();
    try {
      final size = file.lengthSync(), chunk = min(size, 16384);
      final parts = [size, v.count, v.preview.width, v.preview.height];
      for (final start in [0, (size - chunk) ~/ 2, size - chunk]) {
        file.setPositionSync(start);
        parts.add(getCrc32(file.readSync(chunk)));
      }
      return parts.join('/');
    } finally {
      file.closeSync();
    }
  }

  void setClip(Movie v, String key) {
    movie = v;
    clip = key;
    split =
        rows.where((r) => r['clip'] == clip).firstOrNull?['split'] ?? 'train';
    showFrame(0, v.preview);
  }

  void showFrame(int n, Photo photo) {
    image = photo;
    index = n;
    slider = null;
    position.text = '${n + 1}';
    final row = saved;
    focus = center = row == null ? null : Offset(row['x'], row['y']);
    radius = row?['r'];
  }

  void seek(int i) => work(() async {
    final file = path!, v = movie!, seconds = i / v.fps;
    try {
      showFrame(
        i,
        i == 0 ? v.preview : await Isolate.run(() => frameAt(file, seconds)),
      );
    } finally {
      slider = null;
      position.text = '${index + 1}';
    }
  });
  void jump() {
    final n = int.tryParse(position.text.trim());
    if (n == null || n < 1 || n > movie!.count) {
      position.text = '${index + 1}';
      tell(context, 'Enter a frame between 1 and ${movie!.count}.');
      return;
    }
    seek(n - 1);
  }

  void open() => work(() async {
    final file = await pick('video');
    if (file == null) return;
    try {
      final p = file.path;
      final v = await Isolate.run(() => inspect(p));
      final key = clipKey(v, p);
      await widget.onVideo(file, v);
      path = p;
      setClip(v, key);
    } catch (_) {
      await file.clean();
      rethrow;
    }
  });
  void choose(String id) {
    selected = id;
    trial = null;
    widget.onSelect(id);
  }

  Future<void> update(List<Item> next) async {
    await _write(db, utf8.encode(jsonEncode(next)));
    rows = next;
    problem = null;
    trial = null;
  }

  void save() => work(() async {
    final photo = image!, c = (x: center!.dx, y: center!.dy, r: radius!);
    final views = await Isolate.run(() => labelViews(photo, c));
    await update([
      ...rows.where((r) => r['key'] != keyId),
      {
        'key': keyId,
        'clip': clip,
        'frame': index,
        'split': split,
        'x': c.x,
        'y': c.y,
        'r': c.r,
        'crops': views,
      },
    ]);
    if (mounted) tell(context, 'Frame ${index + 1} saved · 5 crops');
  });
  void train() => work(() async {
    if (selected == 'starter') await ensureStarter(widget.root);
    final source = base.path, data = rows;
    trial = await Isolate.run(() => trainCopy(source, data));
  });
  void apply() => work(() async {
    final dest = modelFile(widget.root, 'personal');
    if (dest.existsSync() &&
        !await confirm(
          context,
          'Replace trained copy?',
          'Export your previous copy first if you need a backup.',
          'Replace',
        ))
      return;
    await _write(dest, trial!.bytes);
    choose('personal');
    if (mounted)
      tell(
        context,
        'Trained copy enabled. Run Analyze again to see the results.',
      );
  });
  Future<void> exportBytes(Uint8List bytes, String name, String mime) async {
    final tmp = File(
      '${widget.root.path}/export-${DateTime.now().microsecondsSinceEpoch}.tmp',
    );
    try {
      await tmp.writeAsBytes(bytes);
      if (await exportFile(tmp, name, mime) && mounted)
        tell(context, 'Export saved.');
    } finally {
      if (await tmp.exists()) await tmp.delete();
    }
  }

  void backup() => work(() async {
    if (selected == 'starter') await ensureStarter(widget.root);
    if (await exportFile(
          base,
          'speedbowled-$selected.onnx',
          'application/octet-stream',
        ) &&
        mounted)
      tell(context, 'Model exported.');
  });
  Widget models() => panel([
    label('01   STARTING MODEL'),
    small,
    DropdownButton<String>(
      isExpanded: true,
      value: selected,
      items: [
        for (final e in modelNames.entries)
          if (e.key == 'starter' || modelFile(widget.root, e.key).existsSync())
            DropdownMenuItem(
              value: e.key,
              child: Text(e.value, overflow: TextOverflow.ellipsis),
            ),
      ],
      onChanged: (id) {
        if (id != null) setState(() => choose(id));
      },
    ),
    const Text(
      'OpenCV finds the ball. The starter ranks candidates and adjusts the center and radius. Training updates a separate copy.',
    ),
    small,
    actions([
      FilledButton.tonal(
        onPressed: () => work(() async {
          if (await importOnnx(context, widget.root)) choose('refiner');
        }),
        child: const Text('Load another model'),
      ),
      TextButton(onPressed: backup, child: const Text('Export model')),
      if (selected != 'starter')
        TextButton(
          onPressed: () => setState(() => choose('starter')),
          child: const Text('Use starter'),
        ),
      if (selected != 'starter')
        TextButton(
          onPressed: () => work(() async {
            if (await confirm(
              context,
              'Remove this model?',
              'Only the selected local copy will be removed.',
              'Remove',
            )) {
              await base.delete();
              choose('starter');
            }
          }),
          child: const Text('Remove model'),
        ),
    ]),
  ]);
  Widget frame(Photo p) => LayoutBuilder(
    builder: (context, box) {
      final w = min(box.maxWidth, 360.0 * p.width / p.height),
          scale = w / p.width;
      return Center(
        child: GestureDetector(
          onTapUp: (e) => setState(() {
            focus = e.localPosition / scale;
            center = null;
            radius = null;
          }),
          child: SizedBox(
            width: w,
            height: p.height * scale,
            child: CustomPaint(
              foregroundPainter: _Mark(center, radius, scale, Offset.zero),
              child: Image.memory(p.bytes, fit: BoxFit.fill),
            ),
          ),
        ),
      );
    },
  );
  Widget zoom(Photo p) => LayoutBuilder(
    builder: (context, box) {
      final side = min(320.0, box.maxWidth),
          scale = side / max(38.0, min(p.width, p.height) * .20),
          shift = Offset(side / 2, side / 2) - focus! * scale;
      return Center(
        child: GestureDetector(
          behavior: HitTestBehavior.opaque,
          onTapUp: (event) {
            final a = (event.localPosition - shift) / scale;
            if (a.dx < 0 || a.dy < 0 || a.dx >= p.width || a.dy >= p.height)
              return;
            setState(() {
              if (center == null || radius != null) {
                center = a;
                radius = null;
              } else {
                radius = (a - center!).distance;
              }
            });
          },
          child: SizedBox.square(
            key: const ValueKey('zoomFrame'),
            dimension: side,
            child: ColoredBox(
              color: ink,
              child: CustomPaint(
                foregroundPainter: _Mark(center, radius, scale, shift),
                child: ClipRect(
                  child: Stack(
                    children: [
                      Positioned(
                        left: shift.dx,
                        top: shift.dy,
                        width: p.width * scale,
                        height: p.height * scale,
                        child: Image.memory(
                          p.bytes,
                          filterQuality: FilterQuality.none,
                          fit: BoxFit.fill,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        ),
      );
    },
  );
  Widget labeler() {
    final v = movie, p = image;
    final locked = rows.any((r) => r['clip'] == clip);
    return panel([
      label('02   MARK A FRAME'),
      small,
      OutlinedButton.icon(
        onPressed: open,
        icon: const Icon(Icons.video_library_outlined),
        label: Text(v == null ? 'Open video' : 'Change video'),
      ),
      if (v != null && p != null) ...[
        small,
        head('Frame ${(slider?.round() ?? index) + 1} of ${v.count}'),
        Text(
          '${((slider ?? index) / v.fps).toStringAsFixed(3)} s · ${p.width} × ${p.height} px${saved == null ? '' : ' · Saved'}',
        ),
        if (v.count > 1)
          Slider(
            min: 0,
            max: v.count - 1.0,
            value: slider ?? index.toDouble(),
            onChanged: (a) => setState(() => slider = a),
            onChangeEnd: (a) => seek(a.round()),
          ),
        Row(
          children: [
            IconButton(
              tooltip: 'Previous frame',
              onPressed: index > 0 ? () => seek(index - 1) : null,
              icon: const Icon(Icons.chevron_left),
            ),
            Expanded(
              child: TextField(
                controller: position,
                keyboardType: TextInputType.number,
                onSubmitted: (_) => jump(),
                decoration: const InputDecoration(labelText: 'Frame'),
              ),
            ),
            TextButton(onPressed: jump, child: const Text('Go')),
            IconButton(
              tooltip: 'Next frame',
              onPressed: index + 1 < v.count ? () => seek(index + 1) : null,
              icon: const Icon(Icons.chevron_right),
            ),
          ],
        ),
        gap,
        const Text('Tap the ball to magnify it.'),
        small,
        frame(p),
        if (focus != null) ...[
          gap,
          Text(
            center == null
                ? 'Tap the exact center in the enlarged view.'
                : radius == null
                ? 'Tap the outer edge of the ball.'
                : 'Check the circle. Tap again to redraw.',
          ),
          small,
          zoom(p),
          if (center != null)
            Text(
              'Center  (${center!.dx.toStringAsFixed(1)}, ${center!.dy.toStringAsFixed(1)}) px',
            ),
          actions([
            if (radius != null) ...[
              IconButton(
                tooltip: 'Reduce radius',
                onPressed: () =>
                    setState(() => radius = max(1.0, radius! - .1)),
                icon: const Icon(Icons.remove_circle_outline),
              ),
              Text('r  ${radius!.toStringAsFixed(1)} px'),
              IconButton(
                tooltip: 'Increase radius',
                onPressed: () => setState(() => radius = radius! + .1),
                icon: const Icon(Icons.add_circle_outline),
              ),
            ],
            TextButton(
              onPressed: () => setState(() {
                center = null;
                radius = null;
              }),
              child: const Text('Redraw'),
            ),
          ]),
        ],
        gap,
        const Text('Use this clip for'),
        DropdownButton<String>(
          isExpanded: true,
          value: split,
          items: const [
            DropdownMenuItem(value: 'train', child: Text('Training')),
            DropdownMenuItem(value: 'val', child: Text('Validation')),
          ],
          onChanged: locked ? null : (s) => setState(() => split = s!),
        ),
        if (locked) const Text('Use a separate video for the other group.'),
        actions([
          FilledButton(
            onPressed: radius != null && problem == null ? save : null,
            child: Text(saved == null ? 'Save label' : 'Update label'),
          ),
          if (saved != null)
            TextButton(
              onPressed: () => work(() async {
                if (!await confirm(
                  context,
                  'Delete this label?',
                  'This removes the five crops for frame ${index + 1}.',
                  'Delete',
                ))
                  return;
                await update(rows.where((r) => r['key'] != keyId).toList());
                showFrame(index, p);
              }),
              child: const Text('Delete label'),
            ),
        ]),
      ] else
        const Text('Choose a clip to label any frame, even before analysis.'),
    ]);
  }

  Widget training() {
    final n = rows.where((r) => r['split'] == 'train').length, t = trial;
    return panel([
      label('03   TRAIN & COMPARE'),
      small,
      head('$n training · ${rows.length - n} validation'),
      small,
      Text(
        '${rows.length * 5} crops stored locally. Use a separate validation delivery to check for overfitting.',
      ),
      gap,
      actions([
        FilledButton(
          onPressed: n > 0 ? train : null,
          child: const Text('Train a copy'),
        ),
        OutlinedButton(
          onPressed: rows.isEmpty
              ? null
              : () => work(() async {
                  final data = rows;
                  await exportBytes(
                    await Isolate.run(() => trainingZip(data)),
                    'speedbowled-labels.zip',
                    'application/zip',
                  );
                }),
          child: const Text('Export labels'),
        ),
        if (rows.isNotEmpty || problem != null)
          TextButton(
            onPressed: () => work(() async {
              if (await confirm(
                context,
                'Clear all labels?',
                'This deletes saved crops from every clip. Your models will stay.',
                'Clear all',
              )) {
                await update([]);
                split = 'train';
                if (image != null) showFrame(index, image!);
              }
            }),
            child: const Text('Clear labels'),
          ),
      ]),
      if (t != null) ...[
        gap,
        head(t.validation ? 'Validation errors' : 'Training errors'),
        Text('${t.backend} · ${t.count} training crops · 64 × 64 px'),
        for (final (i, name) in [(0, 'Center'), (1, 'Radius')])
          Text(
            '$name   ${t.before[i].toStringAsFixed(2)} → ${t.after[i].toStringAsFixed(2)} px',
          ),
        small,
        Text(
          !t.validation
              ? 'Training errors alone cannot show whether this helps on new clips.'
              : t.after[0] > t.before[0] || t.after[1] > t.before[1]
              ? 'At least one error increased. Consider discarding this copy.'
              : 'Lower is better. Check tracking on new footage too.',
        ),
        actions([
          FilledButton(onPressed: apply, child: const Text('Apply copy')),
          OutlinedButton(
            onPressed: () => work(
              () => exportBytes(
                t.bytes,
                'speedbowled-trained.onnx',
                'application/octet-stream',
              ),
            ),
            child: const Text('Export copy'),
          ),
          TextButton(
            onPressed: () => setState(() => trial = null),
            child: const Text('Discard'),
          ),
        ]),
      ],
    ]);
  }

  @override
  Widget build(BuildContext context) => PopScope(
    canPop: !busy,
    child: Scaffold(
      appBar: AppBar(
        title: const Text('Improve your app'),
        bottom: busy
            ? const PreferredSize(
                preferredSize: Size.fromHeight(4),
                child: LinearProgressIndicator(),
              )
            : null,
      ),
      body: SafeArea(
        child: AbsorbPointer(
          absorbing: busy,
          child: SingleChildScrollView(
            padding: const EdgeInsets.all(14),
            child: Center(
              child: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 860),
                child: Column(
                  children: [
                    ExpansionTile(
                      title: const Text('How to use this tool'),
                      leading: const Icon(Icons.help_outline),
                      children: [
                        for (final step in guide)
                          Padding(
                            padding: const EdgeInsets.only(bottom: 14),
                            child: Text(step),
                          ),
                      ],
                    ),
                    gap,
                    if (problem != null) note(problem!),
                    models(),
                    gap,
                    labeler(),
                    gap,
                    training(),
                    gap,
                    const Text(
                      'Your labels stay here. Apply or export a trial before leaving this screen.',
                    ),
                  ],
                ),
              ),
            ),
          ),
        ),
      ),
    ),
  );
}

class _Mark extends CustomPainter {
  final Offset? point;
  final double? radius;
  final double scale;
  final Offset shift;
  _Mark(this.point, this.radius, this.scale, this.shift);
  @override
  void paint(Canvas c, Size size) {
    if (point == null) return;
    c.clipRect(Offset.zero & size);
    final p = point! * scale + shift;
    for (final shadow in [true, false]) {
      final pen = Paint()
        ..style = PaintingStyle.stroke
        ..color = shadow ? Colors.black : lime
        ..strokeWidth = shadow ? 3.5 : 1.7;
      if (radius != null) c.drawCircle(p, radius! * scale, pen);
      c.drawLine(p - const Offset(5, 0), p + const Offset(5, 0), pen);
      c.drawLine(p - const Offset(0, 5), p + const Offset(0, 5), pen);
    }
  }

  @override
  bool shouldRepaint(_Mark old) => true;
}
