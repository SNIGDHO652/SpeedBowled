import 'dart:convert';
import 'dart:io';
import 'dart:math';

typedef ColorRule = ({List<int> hsv, List<double> tolerance});
const warning =
    'Updates or reinstalling may erase saved cameras and model weights. Export cameras and keep your original ONNX file before updating.';

class Profile {
  final String id, name;
  final double focal, diameter;
  final int? width, height;
  final ColorRule rule;
  const Profile(
    this.id,
    this.name,
    this.focal,
    this.diameter,
    this.width,
    this.height,
    this.rule,
  );
  Map<String, dynamic> toJson() => {
    'id': id,
    'name': name,
    'focalPx': focal,
    'diameterCm': diameter,
    'width': width,
    'height': height,
    'hsv': rule.hsv,
    'tolerance': rule.tolerance,
  };
  factory Profile.from(Map m) {
    final p = Profile(
      m['id'],
      (m['name'] as String).trim(),
      (m['focalPx'] as num).toDouble(),
      (m['diameterCm'] as num).toDouble(),
      m['width'],
      m['height'],
      (
        hsv: List<int>.from(m['hsv']),
        tolerance: List<num>.from(
          m['tolerance'],
        ).map((x) => x.toDouble()).toList(),
      ),
    );
    final hsv = p.rule.hsv, t = p.rule.tolerance;
    if (p.id.isEmpty ||
        p.id.length > 80 ||
        p.name.isEmpty ||
        p.name.length > 60 ||
        !(p.focal >= 10 &&
            p.focal <= 50000 &&
            p.diameter >= 1 &&
            p.diameter <= 50) ||
        (p.width == null) != (p.height == null) ||
        (p.width != null && (p.width! < 1 || p.width! > 32000)) ||
        (p.height != null && (p.height! < 1 || p.height! > 32000)) ||
        hsv.length != 3 ||
        hsv.any((x) => x < 0 || x > 255) ||
        hsv.first > 179 ||
        t.length != 3 ||
        t.any((x) => !x.isFinite || x < 0 || x > 100)) {
      throw const FormatException(
        'Check the camera name, diameter, focal length and color limits.',
      );
    }
    return p;
  }
  double forFrame(int w, int h) {
    if (w <= 0 || h <= 0) {
      throw const FormatException('The video has invalid frame dimensions.');
    }
    if (width == null) return focal;
    // Rotation swaps the axes. Assume a fixed field of view on the long edge.
    return focal * max(w, h) / max(width!, height!);
  }
}

// One private JSON file. The model is a separate, replaceable local resource.
class Cameras {
  final List<Profile> list;
  final String? selected;
  const Cameras([this.list = const [], this.selected]);
  Profile? get active =>
      list.where((p) => p.id == selected).firstOrNull ?? list.firstOrNull;
  Cameras choose(String id) => Cameras(list, id);
  Cameras save(Profile p) =>
      Cameras([p, ...list.where((v) => v.id != p.id)], p.id);
  Cameras remove(String id) => Cameras(
    list.where((p) => p.id != id).toList(),
    selected == id ? null : selected,
  );
  Cameras merge(Cameras other) => Cameras([
    ...other.list,
    ...list.where((p) => !other.list.any((x) => x.id == p.id)),
  ], other.active?.id ?? selected);
  String encode() =>
      jsonEncode({'speedbowled': 1, 'selected': active?.id, 'cameras': list});
  factory Cameras.decode(String text) {
    final j = jsonDecode(text);
    if (j is! Map ||
        j['speedbowled'] != 1 ||
        j['cameras'] is! List ||
        j['cameras'].length > 1000)
      throw const FormatException('Choose a SpeedBowled camera backup.');
    final rows = [for (final m in j['cameras']) Profile.from(m)];
    if (rows.map((p) => p.id).toSet().length != rows.length)
      throw const FormatException('Duplicate camera IDs.');
    return Cameras(rows, j['selected']);
  }
  static Future<Cameras> read(File f) async => await f.exists()
      ? Cameras.decode(await f.readAsString())
      : const Cameras();
  Future<void> write(File f) async {
    final temp = File('${f.path}.tmp');
    await temp.writeAsString(encode(), flush: true);
    await temp.rename(f.path);
  }
}
