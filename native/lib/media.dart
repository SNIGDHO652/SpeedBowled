import 'dart:io';
import 'package:camera/camera.dart';
import 'package:path_provider/path_provider.dart';
import 'package:file_selector/file_selector.dart' as fs;
import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';

const _files = MethodChannel('dev.speedbowled/files');

class Media {
  final String path;
  final bool temporary;
  Media(this.path, this.temporary);
  Future<void> clean() async {
    if (temporary) {
      try {
        await File(path).delete();
      } on FileSystemException {
        /* already purged by OS */
      }
    }
  }
}

Future<Media?> pick(String kind) async {
  final (type, ext, limit) = switch (kind) {
    'video' => ('video/*', ['mp4', 'mov', 'avi', 'mkv', 'webm', 'm4v'], 1024),
    'image' => ('image/*', ['jpg', 'jpeg', 'png', 'bmp', 'webp'], 40),
    'model' => ('*/*', ['onnx'], 64),
    _ => ('*/*', ['json'], 1),
  };
  if (Platform.isAndroid) {
    final path = await _files.invokeMethod<String>('open', {
      'type': type,
      'limit': limit * 1024 * 1024,
    });
    return path == null ? null : Media(path, true);
  }
  final result = await fs.openFile(
    acceptedTypeGroups: [fs.XTypeGroup(label: kind, extensions: ext)],
  );
  if (result == null) return null;
  if (await result.length() > limit * 1024 * 1024)
    throw FormatException('File is too large. Limit is $limit MiB.');
  return Media(result.path, false);
}

Future<bool> exportCameras(String value) async {
  if (Platform.isAndroid)
    return await _files.invokeMethod<bool>('save', {'data': value}) ?? false;
  final loc = await fs.getSaveLocation(
    suggestedName: 'SpeedBowled-cameras.json',
    acceptedTypeGroups: [
      const fs.XTypeGroup(label: 'Camera backup', extensions: ['json']),
    ],
  );
  if (loc == null) return false;
  await File(loc.path).writeAsString(value, flush: true);
  return true;
}

Future<bool> exportFile(File source, String name, String mimeType) async {
  final extension = name.split('.').last;
  if (Platform.isAndroid)
    return await _files.invokeMethod<bool>('save', {
          'source': source.path,
          'name': name,
          'mime': mimeType,
        }) ??
        false;
  final loc = await fs.getSaveLocation(
    suggestedName: name,
    acceptedTypeGroups: [
      fs.XTypeGroup(
        label: extension.toUpperCase(),
        extensions: [extension],
      ),
    ],
  );
  if (loc == null) return false;
  await source.copy(loc.path);
  return true;
}

Future<CameraDescription?> chooseLens(
  BuildContext context, {
  bool reuse = false,
}) async {
  final cams = await availableCameras();
  if (cams.isEmpty)
    throw const FormatException('No camera available. Import a file instead.');
  final root = await getApplicationSupportDirectory();
  final preference = File('${root.path}/capture-lens.txt');
  if (reuse && await preference.exists()) {
    final name = await preference.readAsString();
    final previous = cams.where((item) => item.name == name).firstOrNull;
    if (previous != null) return previous;
  }
  if (!context.mounted) return null;
  if (cams.length == 1) {
    await preference.writeAsString(cams.first.name);
    return cams.first;
  }
  final camera = await showModalBottomSheet<CameraDescription>(
    context: context,
    showDragHandle: true,
    builder: (c) => SafeArea(
      child: ListView(
        shrinkWrap: true,
        children: [
          const ListTile(
            title: Text('Choose a lens'),
            subtitle: Text(
              'Use the same lens and zoom for calibration and bowling.',
            ),
          ),
          for (final item in cams)
            ListTile(
              leading: const Icon(Icons.camera_alt_outlined),
              title: Text('${item.lensDirection.name}  ·  ${item.name}'),
              onTap: () => Navigator.pop(c, item),
            ),
        ],
      ),
    ),
  );
  if (camera != null) await preference.writeAsString(camera.name);
  return camera;
}

Future<Media?> capture(BuildContext context, bool movie) async {
  final camera = await chooseLens(context, reuse: true);
  if (!context.mounted || camera == null) return null;
  return Navigator.push<Media>(
    context,
    MaterialPageRoute(builder: (_) => CameraScreen(camera, movie)),
  );
}

class CameraScreen extends StatefulWidget {
  final CameraDescription lens;
  final bool movie;
  const CameraScreen(this.lens, this.movie, {super.key});
  @override
  State<CameraScreen> createState() => _CameraScreenState();
}

class _CameraScreenState extends State<CameraScreen>
    with WidgetsBindingObserver {
  late final cam = CameraController(
    widget.lens,
    ResolutionPreset.high,
    enableAudio: false,
  );
  String? error;
  bool busy = true, recording = false;
  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    cam
        .initialize()
        .then((_) {
          if (mounted) setState(() => busy = false);
        })
        .catchError((e) {
          if (mounted)
            setState(
              () => error =
                  'Camera unavailable. Check permissions or import a file.\n$e',
            );
        });
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.paused &&
        mounted &&
        ModalRoute.of(context)?.isCurrent == true)
      Navigator.pop(context);
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    cam.dispose();
    super.dispose();
  }

  Future<void> shoot() async {
    setState(() => busy = true);
    try {
      if (widget.movie && !recording) {
        await cam.startVideoRecording();
        if (mounted)
          setState(() {
            recording = true;
            busy = false;
          });
        return;
      }
      final file = recording
          ? await cam.stopVideoRecording()
          : await cam.takePicture();
      if (mounted) Navigator.pop(context, Media(file.path, true));
    } catch (e) {
      if (mounted) setState(() => error = 'Could not capture. $e');
    }
  }

  @override
  Widget build(BuildContext context) => Scaffold(
    backgroundColor: Colors.black,
    appBar: AppBar(
      title: Text(widget.movie ? 'Record delivery' : 'Calibration photo'),
    ),
    body: SafeArea(
      child: Column(
        children: [
          Expanded(
            child: Center(
              child: error != null
                  ? Padding(
                      padding: const EdgeInsets.all(24),
                      child: Text(
                        error!,
                        style: const TextStyle(color: Colors.white),
                      ),
                    )
                  : cam.value.isInitialized
                  ? CameraPreview(cam)
                  : const CircularProgressIndicator(),
            ),
          ),
          if (error == null)
            Padding(
              padding: const EdgeInsets.all(20),
              child: FilledButton.icon(
                onPressed: busy ? null : shoot,
                icon: Icon(
                  recording
                      ? Icons.stop
                      : widget.movie
                      ? Icons.videocam
                      : Icons.camera_alt,
                ),
                label: Text(
                  recording
                      ? 'Stop recording'
                      : widget.movie
                      ? 'Record'
                      : 'Take photo',
                ),
              ),
            ),
        ],
      ),
    ),
  );
}
