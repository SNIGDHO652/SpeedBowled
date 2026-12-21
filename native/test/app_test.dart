import 'dart:convert';

import 'package:speedbowled/improve.dart';

import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:speedbowled/main.dart';
import 'package:speedbowled/metrics.dart';
import 'package:speedbowled/profiles.dart';
import 'package:speedbowled/report.dart';

const p = Profile('id', 'Back', 1000, 7.25, 1280, 720, (
  hsv: [0, 220, 190],
  tolerance: [10, 40, 40],
));

// Project a known 3D trajectory into the camera. Unequal time steps on
// either side of contact check that speeds use the actual elapsed time.
Report delivery({
  double side = 2,
  double depth = 2,
  double rebound = 1,
  bool split = false,
}) {
  final path = List<Detection>.generate(41, (i) {
    final dt = (i - 20) / (i < 20 ? 60 : 48);
    final z = 5 + depth * dt;
    final x = dt <= 0 ? 0.0 : side * dt;
    final y = dt <= 0 ? 2 * dt : -rebound * dt;
    return (
      t: 1 + dt,
      track: split && i > 20 ? 1 : 0,
      ball: (x: 320 + x * 1000 / z, y: 180 + y * 1000 / z, r: 36.25 / z),
    );
  });
  return summarize(path, path.length, 640, 360, 1000, 7.25);
}

void main() {
  test('a bounce uses separate incoming and outgoing velocities', () {
    final r = delivery();
    final bounce = r.events.single;
    expect(bounce.t, 1);
    expect(bounce.lateralDeg, closeTo(45, 1e-8));
    expect(bounce.verticalBefore, closeTo(2, 1e-8));
    expect(bounce.verticalAfter, closeTo(1, 1e-8));
    expect(bounce.restitution, closeTo(.5, 1e-8));
    expect(bounce.dropPercent, closeTo(75, 1e-8));
    final csv = r.toCsv().split('\r\n');
    expect(csv.length, r.path.length + 1);
    expect(csv.first, contains('coefficient_of_restitution,bounce_drop_pct'));
    final rows = csv.skip(1).map((line) => line.split(',')).toList();
    expect(csv.first.split(',').length, 13);
    expect(rows.every((row) => row.length == 13), isTrue);
    final contact = rows.singleWhere((row) => row[8].isNotEmpty);
    expect(double.parse(contact[10]), closeTo(45, 1e-8));
    expect(double.parse(contact[11]), closeTo(.5, 1e-8));
    expect(double.parse(contact[12]), closeTo(75, 1e-8));
    expect(
      rows.where((row) => row[8].isEmpty).every((row) => row[12].isEmpty),
      isTrue,
    );
    expect(r.clean, isNotEmpty);
    expect(r.clean.every((v) => (v.t - bounce.t).abs() > .15), isTrue);
    final left = delivery(side: -2, rebound: 2.5).events.single;
    expect(left.lateralDeg, closeTo(-45, 1e-8));
    expect(left.dropPercent, closeTo(-56.25, 1e-8));
  });

  test('a turn alone or a break in the track cannot mark a bounce', () {
    expect(delivery(rebound: -1).events, isEmpty);
    expect(delivery(split: true).events, isEmpty);
    expect(delivery(side: 0).events.single.lateralDeg, 0);
    expect(delivery(side: 0, depth: 0).events.single.lateralDeg, isNull);
  });

  test('restitution warning includes only values outside zero to one', () {
    expect(needsRestitutionWarning(0), isFalse);
    expect(needsRestitutionWarning(.5), isFalse);
    expect(needsRestitutionWarning(1), isFalse);
    expect(needsRestitutionWarning(-.01), isTrue);
    expect(needsRestitutionWarning(1.01), isTrue);
    expect(needsRestitutionWarning(double.nan), isTrue);
  });

  testWidgets('label the center and edge on a phone before tracking', (
    tester,
  ) async {
    tester.view.physicalSize = const Size(320, 680);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.reset);
    final dir = Directory.systemTemp.createTempSync();
    addTearDown(() => dir.deleteSync(recursive: true));
    final image = base64Decode(
      'iVBORw0KGgoAAAANSUhEUgAAABAAAAAJCAIAAAC0SDtlAAAAH0lEQVQYGZXBAQEAAABAIP6ftkHJJJNMMskkk0wyyRQKVgAKPTDDMAAAAABJRU5ErkJggg==',
    );
    final source = File('${dir.path}/sample')..writeAsBytesSync(image);
    await tester.pumpWidget(
      MaterialApp(
        home: ImprovePage(
          root: dir,
          initial: 'starter',
          path: source.path,
          movie: (
            preview: (bytes: image, width: 960, height: 540),
            fps: 60.0,
            count: 72,
          ),
          time: 0,
          onSelect: (_) {},
          onVideo: (_, _) async {},
        ),
      ),
    );
    await tester.pumpAndSettle();
    expect(find.text('Frame 1 of 72'), findsOneWidget);
    final full = find.byType(Image).first;
    await tester.ensureVisible(full);
    await tester.pumpAndSettle();
    await tester.tap(full);
    await tester.pumpAndSettle();
    final zoom = find.byKey(const ValueKey('zoomFrame'));
    expect(zoom, findsOneWidget);
    await tester.ensureVisible(zoom);
    await tester.pumpAndSettle();
    await tester.tap(zoom);
    await tester.pumpAndSettle();
    expect(find.textContaining('Tap the outer edge'), findsOneWidget);
    await tester.tapAt(tester.getCenter(zoom) + const Offset(14, 0));
    await tester.pumpAndSettle();
    expect(find.textContaining('Center  ('), findsOneWidget);
    expect(
      tester
          .widget<FilledButton>(find.widgetWithText(FilledButton, 'Save label'))
          .onPressed,
      isNotNull,
    );
  });

  testWidgets('out-of-range restitution explains sampling and resolution', (
    tester,
  ) async {
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: SingleChildScrollView(
            child: ReportView(delivery(rebound: 2.5)),
          ),
        ),
      ),
    );
    expect(
      find.textContaining('insufficient sampling or video resolution'),
      findsOneWidget,
    );
  });

  testWidgets('the report shows each bounce and the two time series', (
    tester,
  ) async {
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: SizedBox(
            width: 288,
            child: SingleChildScrollView(child: ReportView(delivery())),
          ),
        ),
      ),
    );
    expect(find.text('Bounce analysis'), findsOneWidget);
    expect(find.text('45.0° right'), findsOneWidget);
    expect(find.text('0.500'), findsOneWidget);
    expect(find.text('75.0%'), findsOneWidget);
    expect(find.byType(Plot), findsNWidgets(2));
    await tester.ensureVisible(find.byTooltip('Replay path'));
    await tester.tap(find.byTooltip('Replay path'));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 40));
    expect(find.byTooltip('Stop replay'), findsOneWidget);
  });

  test(
    'signed X swing ignores vertical changes and straight-line speed changes',
    () {
      const p = (x: 0.0, y: 1.0, z: -10.0);
      expect(swingRate(p, (x: 0.0, y: -5.0, z: -9.0), .5), 0);
      expect(
        swingRate(p, (x: 10.0, y: 100.0, z: -10.0), .5),
        closeTo(90, 1e-8),
      );
      expect(
        swingRate(p, (x: -10.0, y: 100.0, z: -10.0), .5),
        closeTo(-90, 1e-8),
      );
      expect(
        swingRate((x: 2.0, y: 0.0, z: 5.0), (x: 4.0, y: 9.0, z: 10.0), .2),
        closeTo(0, 1e-8),
      );
      expect(swingRate((x: 0.0, y: 20.0, z: 0.0), p, .1), isNull);
    },
  );
  test('profile CRUD, restart, backup and invalid data', () async {
    final temp = Directory.systemTemp.createTempSync();
    addTearDown(() => temp.deleteSync(recursive: true));
    final file = File('${temp.path}/cameras.json');
    var c = const Cameras().save(p);
    await c.write(file);
    c = await Cameras.read(file);
    expect(c.active!.focal, 1000);
    final edited = Profile.from({...p.toJson(), 'focalPx': 1456});
    c = c.save(edited);
    expect(c.list.length, 1);
    expect(c.active!.forFrame(640, 360), 728);
    expect(p.forFrame(800, 600), 625);
    expect(p.forFrame(720, 1280), 1000);
    expect(() => p.forFrame(0, 600), throwsFormatException);
    final manual = Profile.from({...p.toJson(), 'width': null, 'height': null});
    expect(manual.forFrame(1920, 1080), 1000);
    expect(
      () => Profile.from({...p.toJson(), 'width': null}),
      throwsFormatException,
    );
    final backup = c.encode();
    await c.remove(p.id).write(file);
    expect((await Cameras.read(file)).active, isNull);
    expect(const Cameras().merge(Cameras.decode(backup)).active!.focal, 1456);
    expect(
      () => Profile.from({...p.toJson(), 'focalPx': 0}),
      throwsFormatException,
    );
  });
  test(
    '3D speed depends on selected lens and ignores track discontinuities',
    () {
      List<Detection> track(bool split) => List.generate(
        30,
        (i) => (
          t: i / 30,
          ball: (x: 320.0, y: 180.0, r: 36.25 / (2 + i / 30)),
          track: split ? i : 1,
        ),
      );
      for (final f in [1000.0, 2000.0]) {
        final r = summarize(track(false), 30, 640, 360, f, 7.25);
        expect(average(r.clean), closeTo(3.6 * f / 1000, 1e-6));
        expect(r.events, isEmpty);
      }
      expect(
        () => summarize(track(true), 30, 640, 360, 1000, 7.25),
        throwsFormatException,
      );
    },
  );
  for (final size in [
    const Size(320, 680),
    const Size(360, 780),
    const Size(1280, 720),
  ]) {
    testWidgets('navigation and local editing at $size', (tester) async {
      tester.view.physicalSize = size;
      tester.view.devicePixelRatio = 1;
      addTearDown(tester.view.reset);
      final dir = Directory.systemTemp.createTempSync();
      addTearDown(() => dir.deleteSync(recursive: true));
      await tester.pumpWidget(SpeedBowled(dir, const Cameras()));
      await tester.pumpAndSettle();
      expect(find.text('Delivery lab'), findsOneWidget);
      expect(find.text('Try sample clip'), findsOneWidget);
      await tester.tap(find.text('Add camera'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Enter pixels'));
      await tester.pumpAndSettle();
      expect(find.text('Lens settings'), findsOneWidget);
      expect(find.text('Width'), findsNothing);
      expect(find.text('Height'), findsNothing);
      await tester.pageBack();
      await tester.pumpAndSettle();
      await tester.tap(find.text('Cameras'));
      await tester.pumpAndSettle();
      expect(find.text(warning), findsOneWidget);
      await tester.tap(find.text('Model'));
      await tester.pumpAndSettle();
      expect(find.text('Import ONNX'), findsOneWidget);
      await tester.ensureVisible(find.text('Improve your app'));
      await tester.tap(find.text('Improve your app'));
      await tester.pumpAndSettle();
      expect(find.text('How to use this tool'), findsOneWidget);
      expect(find.text('Load another model'), findsOneWidget);
      expect(find.text('Train a copy'), findsOneWidget);
      await tester.tap(find.text('How to use this tool'));
      await tester.pumpAndSettle();
      expect(find.textContaining('OpenCV always locates'), findsOneWidget);
      await tester.pageBack();
      await tester.pumpAndSettle();
      await tester.pumpWidget(const SizedBox());
      await tester.pumpWidget(SpeedBowled(dir, const Cameras([p])));
      await tester.pumpAndSettle();
      expect(find.text('Open video'), findsOneWidget);
    });
  }
}
