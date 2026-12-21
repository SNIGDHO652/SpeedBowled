import 'dart:io';
import 'dart:isolate';
import 'dart:math';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';
import 'package:path_provider/path_provider.dart';

import 'design.dart';
import 'editor.dart';
import 'media.dart';
import 'improve.dart';
import 'metrics.dart';
import 'profiles.dart';
import 'report.dart';
import 'vision.dart';

const version = String.fromEnvironment(
  'SPEEDBOWLED_VERSION',
  defaultValue: '1.0.0',
);
const sampleProfile = Profile(
  'sample-camera',
  'Sample camera',
  1450,
  7.25,
  960,
  540,
  (hsv: [2, 211, 222], tolerance: [8, 46, 47]),
);
Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  try {
    final root = await getApplicationSupportDirectory();
    final data = await Cameras.read(File('${root.path}/cameras.json'));
    runApp(SpeedBowled(root, data));
  } catch (e) {
    runApp(
      MaterialApp(
        home: Scaffold(
          body: SafeArea(
            child: Center(
              child: Text(
                'Cannot open local camera storage. Your data was left intact.\n${describe(e)}',
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class SpeedBowled extends StatelessWidget {
  final Directory root;
  final Cameras initial;
  const SpeedBowled(this.root, this.initial, {super.key});
  @override
  Widget build(BuildContext c) => MaterialApp(
    debugShowCheckedModeBanner: false,
    title: 'SpeedBowled',
    theme: ThemeData(
      useMaterial3: true,
      colorScheme: ColorScheme.fromSeed(
        seedColor: teal,
        primary: teal,
        surface: paper,
      ),
      scaffoldBackgroundColor: paper,
      appBarTheme: const AppBarTheme(
        backgroundColor: paper,
        foregroundColor: ink,
        scrolledUnderElevation: 0,
      ),
      filledButtonTheme: FilledButtonThemeData(
        style: FilledButton.styleFrom(
          minimumSize: const Size(48, 48),
          padding: const EdgeInsets.symmetric(horizontal: 20),
        ),
      ),
      inputDecorationTheme: InputDecorationTheme(
        border: OutlineInputBorder(borderRadius: BorderRadius.circular(13)),
        filled: true,
        fillColor: Colors.white,
      ),
    ),
    home: Home(root, initial),
  );
}

class Home extends StatefulWidget {
  final Directory root;
  final Cameras initial;
  const Home(this.root, this.initial, {super.key});
  @override
  State<Home> createState() => _HomeState();
}

class _HomeState extends State<Home> {
  late Cameras cams = widget.initial;
  late final db = File('${widget.root.path}/cameras.json'),
      model = File('${widget.root.path}/refiner.onnx');
  bool busy = false, sift = false, stopping = false, useModel = true;
  String activeNet = 'starter';
  int tab = 0;
  double? progress;
  Media? media;
  Movie? movie;
  Report? report;
  final from = TextEditingController(text: '0'), to = TextEditingController();
  final toleranceFields = List.generate(3, (_) => TextEditingController());
  List<int> runHsv = [0, 220, 190];
  Photo? previewFrame;
  double previewTime = 0, previewSelection = 0;
  bool sampling = false;
  Profile? demoProfile;
  File? cancel;
  String? problem;
  Profile? get activeProfile => demoProfile ?? cams.active;

  @override
  void initState() {
    super.initState();
    useRunProfile(cams.active);
  }

  @override
  void dispose() {
    from.dispose();
    to.dispose();
    for (final field in toleranceFields) {
      field.dispose();
    }
    media?.clean();
    super.dispose();
  }

  void useRunProfile(Profile? profile) {
    if (profile == null) return;
    runHsv = List<int>.of(profile.rule.hsv);
    for (int i = 0; i < toleranceFields.length; i++) {
      toleranceFields[i].text = profile.rule.tolerance[i].toString();
    }
  }

  Future<void> guard(Future<void> Function() fn) async {
    if (busy) return;
    setState(() {
      busy = true;
      problem = null;
    });
    try {
      await fn();
    } catch (e) {
      if (mounted) problem = describe(e);
    } finally {
      if (mounted)
        setState(() {
          busy = false;
          progress = null;
          stopping = false;
        });
    }
  }

  Future<void> store(Cameras value) async {
    await value.write(db);
    cams = value;
    report = null;
  }

  void edit([Profile? old]) => guard(() async {
    final p = await Navigator.push<Profile>(
      context,
      MaterialPageRoute(builder: (_) => Editor(old, frame: movie?.preview)),
    );
    if (p != null) {
      await store(cams.save(p));
      demoProfile = null;
      useRunProfile(p);
      tab = 0;
    }
  });
  void backup() => guard(() async {
    if (await exportCameras(cams.encode()) && mounted)
      tell(context, 'Camera backup saved.');
  });
  void restore() => guard(() async {
    final f = await pick('backup');
    if (f == null) return;
    try {
      final data = Cameras.decode(await File(f.path).readAsString());
      if (mounted &&
          await confirm(
            context,
            'Restore ${data.list.length} cameras?',
            'Profiles with matching IDs will be replaced. Other profiles will stay.',
            'Restore',
          ))
        await store(cams.merge(data));
    } finally {
      await f.clean();
    }
  });
  void selectModel(String id) {
    activeNet = id;
    useModel = true;
    report = null;
  }

  void install() => guard(() async {
    if (await importOnnx(context, widget.root)) selectModel('refiner');
  });
  Future<void> replaceVideo(Media f, Movie v) async {
    await media?.clean();
    media = f;
    movie = v;
    report = null;
    previewFrame = v.preview;
    previewTime = 0;
    previewSelection = 0;
    sampling = false;
    demoProfile = null;
    useRunProfile(cams.active);
    from.text = '0';
    to.text = (v.count / v.fps).toStringAsFixed(5);
  }

  void improve() => guard(() async {
    await Navigator.push(
      context,
      MaterialPageRoute(
        builder: (_) => ImprovePage(
          root: widget.root,
          initial: activeNet,
          path: media?.path,
          movie: movie,
          time: previewTime,
          onSelect: selectModel,
          onVideo: replaceVideo,
        ),
      ),
    );
  });
  Widget improveButton() => FilledButton.tonalIcon(
    onPressed: improve,
    icon: const Icon(Icons.tune),
    label: const Text('Improve your app'),
  );
  void load(bool camera) => guard(() async {
    final f = camera ? await capture(context, true) : await pick('video');
    if (f == null) return;
    try {
      final path = f.path;
      final v = await Isolate.run(() => inspect(path));
      await replaceVideo(f, v);
    } catch (_) {
      await f.clean();
      rethrow;
    }
  });
  void loadSample() => guard(() async {
    final bytes = await rootBundle.load('assets/example.webm');
    final directory = await getTemporaryDirectory();
    final file = File(
      '${directory.path}/speedbowled-sample-${DateTime.now().microsecondsSinceEpoch}.webm',
    );
    final sample = Media(file.path, true);
    try {
      final data = bytes.buffer.asUint8List(
        bytes.offsetInBytes,
        bytes.lengthInBytes,
      );
      await file.writeAsBytes(data, flush: true);
      final v = await Isolate.run(() => inspect(file.path));
      await media?.clean();
      media = sample;
      movie = v;
      previewFrame = v.preview;
      previewTime = 0;
      previewSelection = 0;
      sampling = false;
      demoProfile = sampleProfile;
      useRunProfile(sampleProfile);
      report = null;
      from.text = '0';
      to.text = (v.count / v.fps).toStringAsFixed(5);
    } catch (_) {
      await sample.clean();
      rethrow;
    }
  });
  void seekPreview(double seconds) => guard(() async {
    final path = media?.path;
    if (path == null) return;
    try {
      final frame = seconds == 0
          ? movie!.preview
          : await Isolate.run(() => frameAt(path, seconds));
      previewFrame = frame;
      previewTime = seconds;
      previewSelection = seconds;
      sampling = false;
    } catch (_) {
      previewSelection = previewTime;
      rethrow;
    }
  });
  void sampleAt(Offset position, double width) => guard(() async {
    final frame = previewFrame;
    if (!sampling || frame == null) return;
    final x = (position.dx * frame.width / width)
        .round()
        .clamp(0, frame.width - 1)
        .toInt();
    final y = (position.dy * frame.width / width)
        .round()
        .clamp(0, frame.height - 1)
        .toInt();
    runHsv = await Isolate.run(() => sampleColor(frame, x, y));
    sampling = false;
    report = null;
    if (mounted)
      tell(context, 'Sampled HSV ${runHsv.join(' / ')} for this run.');
  });
  void exportCsv() => guard(() async {
    final current = report;
    if (current == null) return;
    final directory = await getTemporaryDirectory();
    final file = File(
      '${directory.path}/speedbowled-delivery-${DateTime.now().microsecondsSinceEpoch}.csv',
    );
    try {
      await file.writeAsString(current.toCsv(), flush: true);
      if (await exportFile(file, 'speedbowled-delivery.csv', 'text/csv') &&
          mounted)
        tell(context, 'Delivery CSV exported.');
    } finally {
      if (await file.exists()) await file.delete();
    }
  });
  void compute() => guard(() async {
    var profile = activeProfile;
    if (profile == null)
      throw const FormatException('Choose or add a camera profile first.');
    final start = double.tryParse(from.text.trim()),
        end = double.tryParse(to.text.trim()),
        clip = movie!;
    if (start == null ||
        end == null ||
        !(start >= 0 && start < end && end <= clip.count / clip.fps + .00001))
      throw const FormatException(
        'Choose a valid time interval inside the clip.',
      );
    profile.forFrame(clip.preview.width, clip.preview.height);
    if (profile.width == null) {
      profile = Profile.from({
        ...profile.toJson(),
        'width': clip.preview.width,
        'height': clip.preview.height,
      });
      if (demoProfile == null) await store(cams.save(profile));
    }
    final tolerances = <double>[];
    for (final field in toleranceFields) {
      final value = double.tryParse(field.text.trim());
      if (value == null || !value.isFinite || value < 0 || value > 100)
        throw const FormatException('Use HSV tolerances from 0 to 100%.');
      tolerances.add(value);
    }
    profile = Profile.from({
      ...profile.toJson(),
      'hsv': runHsv,
      'tolerance': tolerances,
    });
    if (useModel && activeNet == 'starter') {
      try {
        await ensureStarter(widget.root);
      } catch (_) {
        if (mounted)
          tell(context, 'Starter unavailable. Continuing with OpenCV.');
      }
    }
    final job = (
      path: media!.path,
      profile: profile,
      start: start,
      end: end,
      stabilize: sift,
      model: useModel ? modelFile(widget.root, activeNet).path : null,
    );
    final rx = ReceivePort(), tx = rx.sendPort;
    final signal =
        '${widget.root.path}/cancel-${DateTime.now().microsecondsSinceEpoch}';
    cancel = File(signal);
    rx.listen((n) {
      if (mounted && busy) setState(() => progress = n as double);
    });
    setState(() {
      progress = 0;
      report = null;
    });
    try {
      report = await runWorker(job, tx, signal);
      if (stopping) report = null;
    } finally {
      rx.close();
      if (cancel!.existsSync()) cancel!.deleteSync();
      cancel = null;
    }
  });
  Widget analysis() {
    final p = activeProfile, v = movie, image = previewFrame ?? movie?.preview;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        improveButton(),
        gap,
        if (p == null) ...[
          panel([
            head('Set up your first camera'),
            small,
            const Text(
              'Measure the ball at one metre or enter a focal length in pixels. Save a separate profile for each lens and zoom.',
            ),
            gap,
            FilledButton.icon(
              onPressed: () => edit(),
              icon: const Icon(Icons.add_a_photo_outlined),
              label: const Text('Add camera'),
            ),
            gap,
            OutlinedButton.icon(
              onPressed: loadSample,
              icon: const Icon(Icons.play_circle_outline),
              label: const Text('Try sample clip'),
            ),
          ]),
          gap,
          OutlinedButton(
            onPressed: restore,
            child: const Text('Restore a camera backup'),
          ),
        ] else ...[
          panel([
            label('01    CAMERA'),
            small,
            if (demoProfile != null) ...[
              Row(
                children: [
                  const Expanded(
                    child: Text('Sample camera · practice clip only'),
                  ),
                  if (cams.active != null)
                    TextButton(
                      onPressed: () => setState(() {
                        demoProfile = null;
                        useRunProfile(cams.active);
                        report = null;
                      }),
                      child: const Text('Use saved camera'),
                    ),
                ],
              ),
            ] else ...[
              Row(
                children: [
                  Expanded(
                    child: DropdownButton<String>(
                      value: p.id,
                      isExpanded: true,
                      items: [
                        for (final q in cams.list)
                          DropdownMenuItem(
                            value: q.id,
                            child: Text(
                              q.name,
                              overflow: TextOverflow.ellipsis,
                            ),
                          ),
                      ],
                      onChanged: (id) {
                        if (id != null)
                          guard(() async {
                            await store(cams.choose(id));
                            useRunProfile(cams.active);
                          });
                      },
                    ),
                  ),
                  IconButton(
                    onPressed: () => edit(p),
                    tooltip: 'Edit camera',
                    icon: const Icon(Icons.tune),
                  ),
                  IconButton(
                    onPressed: () => edit(),
                    tooltip: 'Add camera',
                    icon: const Icon(Icons.add),
                  ),
                ],
              ),
            ],
            Text('${p.focal.toStringAsFixed(2)} px    ·    Ø ${p.diameter} cm'),
            small,
            const Text(
              'Calibration and recording reuse the last lens you chose. Keep the zoom unchanged.',
            ),
          ]),
          gap,
          panel([
            label('02    DELIVERY'),
            gap,
            actions([
              FilledButton.icon(
                onPressed: () => load(true),
                icon: const Icon(Icons.videocam_outlined),
                label: const Text('Record'),
              ),
              TextButton(
                onPressed: () => guard(() async {
                  await chooseLens(context);
                }),
                child: const Text('Change lens'),
              ),
              OutlinedButton.icon(
                onPressed: () => load(false),
                icon: const Icon(Icons.folder_open),
                label: const Text('Open video'),
              ),
              OutlinedButton.icon(
                onPressed: loadSample,
                icon: const Icon(Icons.play_circle_outline),
                label: const Text('Try sample'),
              ),
            ]),
            if (v != null && image != null) ...[
              gap,
              LayoutBuilder(
                builder: (context, constraints) {
                  final width = min(
                    constraints.maxWidth,
                    240 * image.width / image.height,
                  ).toDouble();
                  return Center(
                    child: SizedBox(
                      width: width,
                      child: GestureDetector(
                        onTapUp: sampling
                            ? (event) => sampleAt(event.localPosition, width)
                            : null,
                        child: AspectRatio(
                          aspectRatio: image.width / image.height,
                          child: Image.memory(image.bytes, fit: BoxFit.contain),
                        ),
                      ),
                    ),
                  );
                },
              ),
              Slider(
                value: previewSelection
                    .clamp(0, max(0.0, (v.count - 1) / v.fps))
                    .toDouble(),
                max: max(0.001, (v.count - 1) / v.fps).toDouble(),
                label: '${previewTime.toStringAsFixed(3)} s',
                onChanged: (time) => setState(() => previewSelection = time),
                onChangeEnd: seekPreview,
              ),
              Text(
                'Frame ${previewTime.toStringAsFixed(3)} s · tap the image to sample its color',
                textAlign: TextAlign.center,
              ),
              gap,
              actions([
                OutlinedButton.icon(
                  onPressed: () => setState(() {
                    sampling = !sampling;
                  }),
                  icon: const Icon(Icons.colorize),
                  label: Text(
                    sampling ? 'Cancel color sample' : 'Sample ball color',
                  ),
                ),
                TextButton(
                  onPressed: () {
                    setState(() {
                      useRunProfile(p);
                      sampling = false;
                    });
                  },
                  child: const Text('Use camera color'),
                ),
              ]),
              if (sampling)
                const Text(
                  'Tap the center of the ball in the frame above. This color is used for this analysis only.',
                ),
              Text('Run HSV: ${runHsv.join(' / ')}'),
              const Text('Tracking tolerance (%)'),
              Row(
                children: [
                  for (int i = 0; i < toleranceFields.length; i++) ...[
                    if (i > 0) const SizedBox(width: 8),
                    Expanded(
                      child: field(
                        toleranceFields[i],
                        ['Hue', 'Sat.', 'Value'][i],
                        unit: '%',
                        changed: invalidate,
                      ),
                    ),
                  ],
                ],
              ),
              small,
              Text(
                '${v.preview.width} × ${v.preview.height}    ·    ${v.fps.toStringAsFixed(2)} fps    ·    ${(v.count / v.fps).toStringAsFixed(2)} s',
              ),
              gap,
              Row(
                children: [
                  Expanded(
                    child: field(from, 'Start', unit: 's', changed: invalidate),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: field(to, 'End', unit: 's', changed: invalidate),
                  ),
                ],
              ),
              Material(
                color: Colors.transparent,
                child: SwitchListTile(
                  contentPadding: EdgeInsets.zero,
                  title: const Text('SIFT alignment'),
                  subtitle: const Text(
                    'Compensates for slight shake during detection. Slower on phones.',
                  ),
                  value: sift,
                  onChanged: (x) => setState(() {
                    sift = x;
                    report = null;
                  }),
                ),
              ),
              Text(
                useModel
                    ? 'OpenCV + ${modelNames[activeNet]}'
                    : 'Classical OpenCV tracking',
              ),
              small,
              SizedBox(
                width: double.infinity,
                child: FilledButton.icon(
                  onPressed: compute,
                  icon: const Icon(Icons.analytics_outlined),
                  label: const Text('Analyze delivery'),
                ),
              ),
              Center(
                child: TextButton(
                  onPressed: () => guard(() async {
                    await media?.clean();
                    movie = null;
                    media = null;
                    previewFrame = null;
                    previewTime = 0;
                    previewSelection = 0;
                    demoProfile = null;
                    sampling = false;
                    report = null;
                  }),
                  child: const Text('Clear video'),
                ),
              ),
            ] else ...[
              gap,
              const Text(
                'Use a steady, real-time video with the calibrated ball. Slow-motion playback or variable frame rates can distort speed estimates.',
              ),
            ],
          ]),
          if (report != null) ...[
            gap,
            OutlinedButton.icon(
              onPressed: exportCsv,
              icon: const Icon(Icons.download_outlined),
              label: const Text('Export report CSV'),
            ),
            gap,
            ReportView(report!, key: ObjectKey(report)),
          ],
        ],
      ],
    );
  }

  void invalidate(String _) {
    if (report != null) setState(() => report = null);
  }

  Widget profiles() => Column(
    crossAxisAlignment: CrossAxisAlignment.stretch,
    children: [
      actions([
        FilledButton.icon(
          onPressed: () => edit(),
          icon: const Icon(Icons.add),
          label: const Text('Add camera'),
        ),
        OutlinedButton(
          onPressed: cams.list.isEmpty ? null : backup,
          child: const Text('Export'),
        ),
        OutlinedButton(onPressed: restore, child: const Text('Restore')),
      ]),
      gap,
      if (cams.list.isEmpty) ...[
        panel([
          head('No cameras saved'),
          small,
          const Text('Profiles are private to this device.'),
        ]),
        gap,
      ],
      for (final p in cams.list) ...[
        panel([
          if (p.id == cams.active?.id) label('SELECTED'),
          head(p.name),
          Text('${p.focal.toStringAsFixed(2)} px    ·    Ø ${p.diameter} cm'),
          small,
          actions([
            FilledButton.tonal(
              onPressed: () => guard(() async {
                await store(cams.choose(p.id));
                demoProfile = null;
                useRunProfile(p);
                tab = 0;
              }),
              child: const Text('Use camera'),
            ),
            TextButton(onPressed: () => edit(p), child: const Text('Edit')),
            TextButton(
              onPressed: () => guard(() async {
                if (await confirm(
                  context,
                  'Delete ${p.name}?',
                  'This removes the profile from this device.',
                  'Delete',
                ))
                  await store(cams.remove(p.id));
              }),
              child: const Text('Delete', style: TextStyle(color: rust)),
            ),
          ]),
        ]),
        gap,
      ],
      note(warning),
    ],
  );
  Widget models() => Column(
    children: [
      panel([
        label('LOCAL INFERENCE'),
        small,
        head(modelNames[activeNet]!),
        small,
        const Text(
          'OpenCV finds candidates. The starter model ranks them and refines the center and radius. Open the training tool to label frames or switch models.',
        ),
        gap,
        actions([
          improveButton(),
          OutlinedButton.icon(
            onPressed: install,
            icon: const Icon(Icons.file_open_outlined),
            label: Text(model.existsSync() ? 'Replace model' : 'Import ONNX'),
          ),
        ]),
        Material(
          color: Colors.transparent,
          child: SwitchListTile(
            contentPadding: EdgeInsets.zero,
            title: const Text('Enable model assistance'),
            subtitle: const Text('Starts with the bundled model each session.'),
            value: useModel,
            onChanged: (v) => setState(() {
              useModel = v;
              report = null;
            }),
          ),
        ),
      ]),
      gap,
      panel([
        head('Model format'),
        small,
        const Text(
          'One ONNX file up to 64 MiB. Input is a 64 × 64 RGB crop in NCHW order with values from 0 to 1. Outputs are center offsets and radius, in fractions of the crop width. An optional fourth output is the ball logit. On-device training requires a SpeedBowled trainer export.',
        ),
      ]),
      gap,
      note(warning),
    ],
  );
  @override
  Widget build(BuildContext c) {
    final wide = MediaQuery.sizeOf(c).width >= 800;
    final titles = ['Analyze', 'Cameras', 'Model'],
        icons = [
          Icons.sports_cricket_outlined,
          Icons.camera_alt_outlined,
          Icons.memory_outlined,
        ];
    void jump(int i) => setState(() {
      tab = i;
      problem = null;
    });
    return Scaffold(
      appBar: AppBar(
        title: const Row(
          children: [
            CustomPaint(size: Size.square(30), painter: Ball()),
            SizedBox(width: 10),
            Flexible(
              child: FittedBox(
                fit: BoxFit.scaleDown,
                child: Text(
                  'SpeedBowled',
                  style: TextStyle(
                    fontWeight: FontWeight.w900,
                    letterSpacing: -.9,
                  ),
                ),
              ),
            ),
          ],
        ),
        actions: [
          IconButton(
            tooltip: 'About and update notice',
            onPressed: () => showAboutDialog(
              context: context,
              applicationName: 'SpeedBowled',
              applicationVersion: 'v$version',
              children: [const Text(warning)],
            ),
            icon: const Icon(Icons.info_outline),
          ),
          const SizedBox(width: 10),
        ],
      ),
      bottomNavigationBar: wide
          ? null
          : NavigationBar(
              selectedIndex: tab,
              onDestinationSelected: busy ? null : jump,
              destinations: [
                for (int i = 0; i < 3; i++)
                  NavigationDestination(icon: Icon(icons[i]), label: titles[i]),
              ],
            ),
      body: SafeArea(
        child: Row(
          children: [
            if (wide)
              NavigationRail(
                selectedIndex: tab,
                onDestinationSelected: busy ? null : jump,
                extended: true,
                backgroundColor: paper,
                destinations: [
                  for (int i = 0; i < 3; i++)
                    NavigationRailDestination(
                      icon: Icon(icons[i]),
                      label: Text(titles[i]),
                    ),
                ],
              ),
            Expanded(
              child: Column(
                children: [
                  if (busy) ...[
                    LinearProgressIndicator(value: progress),
                    if (progress != null)
                      TextButton(
                        onPressed: stopping
                            ? null
                            : () {
                                cancel?.writeAsStringSync('stop');
                                setState(() => stopping = true);
                              },
                        child: Text(
                          stopping
                              ? 'Stopping…'
                              : 'Cancel  ·  ${(progress! * 100).floor()}%',
                        ),
                      ),
                  ],
                  if (problem != null)
                    ListTile(
                      tileColor: const Color(0xffffefd8),
                      title: Text(
                        problem!,
                        maxLines: 4,
                        overflow: TextOverflow.ellipsis,
                      ),
                      trailing: IconButton(
                        onPressed: () => setState(() => problem = null),
                        icon: const Icon(Icons.close),
                      ),
                    ),
                  Expanded(
                    child: AbsorbPointer(
                      absorbing: busy,
                      child: SingleChildScrollView(
                        key: ValueKey(tab),
                        padding: const EdgeInsets.fromLTRB(16, 6, 16, 28),
                        child: Center(
                          child: ConstrainedBox(
                            constraints: const BoxConstraints(maxWidth: 710),
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.stretch,
                              children: [
                                ClipRRect(
                                  borderRadius: BorderRadius.circular(22),
                                  child: ColoredBox(
                                    color: ink,
                                    child: Stack(
                                      children: [
                                        const Positioned(
                                          right: 0,
                                          top: 0,
                                          bottom: 0,
                                          child: FractionallySizedBox(
                                            heightFactor: 1,
                                            child: SizedBox(
                                              width: 115,
                                              child: CustomPaint(
                                                painter: Pitch(),
                                              ),
                                            ),
                                          ),
                                        ),
                                        Padding(
                                          padding: const EdgeInsets.fromLTRB(
                                            20,
                                            23,
                                            88,
                                            23,
                                          ),
                                          child: Column(
                                            crossAxisAlignment:
                                                CrossAxisAlignment.start,
                                            children: [
                                              const Text(
                                                'ON DEVICE    /    v$version',
                                                style: TextStyle(
                                                  color: lime,
                                                  fontWeight: FontWeight.bold,
                                                  letterSpacing: 1.3,
                                                  fontSize: 11,
                                                ),
                                              ),
                                              small,
                                              Text(
                                                [
                                                  'Delivery lab',
                                                  'My cameras',
                                                  'Ball model',
                                                ][tab],
                                                style: const TextStyle(
                                                  fontWeight: FontWeight.w900,
                                                  color: Colors.white,
                                                  fontSize: 29,
                                                  letterSpacing: -1.2,
                                                ),
                                              ),
                                            ],
                                          ),
                                        ),
                                      ],
                                    ),
                                  ),
                                ),
                                gap,
                                switch (tab) {
                                  1 => profiles(),
                                  2 => models(),
                                  _ => analysis(),
                                },
                                gap,
                                const Text(
                                  'Videos stay on this device. Results are estimates.',
                                  textAlign: TextAlign.center,
                                ),
                              ],
                            ),
                          ),
                        ),
                      ),
                    ),
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}
