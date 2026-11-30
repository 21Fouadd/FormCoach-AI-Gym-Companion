import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter_tts/flutter_tts.dart';

import '../services/backend_config.dart';
import '../theme/app_theme.dart';

/// Guided 3-Angle Face ID enrollment screen (Forward -> Left -> Right)
/// matching the FastAPI `/api/users/register` multi-angle SFace endpoint.
class FaceIdEnrollScreen extends StatefulWidget {
  final String name;
  final int age;
  final double heightCm;
  final double weightKg;

  const FaceIdEnrollScreen({
    super.key,
    required this.name,
    required this.age,
    required this.heightCm,
    required this.weightKg,
  });

  @override
  State<FaceIdEnrollScreen> createState() => _FaceIdEnrollScreenState();
}

class _FaceIdEnrollScreenState extends State<FaceIdEnrollScreen> {
  static const _steps = [
    ('front', '1. Forward', 'Look straight forward at the camera'),
    ('left', '2. Left', 'Turn your head slightly to the LEFT'),
    ('right', '3. Right', 'Turn your head slightly to the RIGHT'),
  ];

  CameraController? _cam;
  final FlutterTts _tts = FlutterTts();
  final Map<String, String> _captured = {};
  int _stepIndex = 0;
  bool _initializing = true;
  bool _busy = false;
  String? _error;

  @override
  void initState() {
    super.initState();
    _initCamera();
  }

  Future<void> _initCamera() async {
    try {
      await _tts.setLanguage('en-US');
      await _tts.setSpeechRate(0.5);
      final cameras = await availableCameras();
      if (cameras.isEmpty) {
        setState(() {
          _error = 'No camera available on this device.';
          _initializing = false;
        });
        return;
      }
      final chosen = cameras.firstWhere(
        (c) => c.lensDirection == CameraLensDirection.front,
        orElse: () => cameras.first,
      );
      final ctrl = CameraController(
        chosen,
        ResolutionPreset.medium,
        enableAudio: false,
      );
      await ctrl.initialize();
      if (!mounted) {
        await ctrl.dispose();
        return;
      }
      setState(() {
        _cam = ctrl;
        _initializing = false;
      });
      _speak(_steps[0].$3);
    } catch (e) {
      if (mounted) {
        setState(() {
          _error = 'Camera error: $e';
          _initializing = false;
        });
      }
    }
  }

  Future<void> _speak(String text) async {
    if (!BackendConfig.voiceEnabled) return;
    try {
      await _tts.stop();
      await _tts.speak(text);
    } catch (_) {}
  }

  Future<void> _captureCurrentAngle() async {
    final cam = _cam;
    if (cam == null || !cam.value.isInitialized || _busy) return;
    if (_stepIndex >= _steps.length) return;

    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      final shot = await cam.takePicture();
      final key = _steps[_stepIndex].$1;
      _captured[key] = shot.path;
      if (_stepIndex + 1 < _steps.length) {
        setState(() => _stepIndex += 1);
        _speak(_steps[_stepIndex].$3);
      } else {
        setState(() => _stepIndex = _steps.length);
        _speak('All three angles captured! Tap Register Face ID.');
      }
    } catch (e) {
      setState(() => _error = 'Capture failed: $e');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  void _retakeAll() {
    setState(() {
      _captured.clear();
      _stepIndex = 0;
      _error = null;
    });
    _speak(_steps[0].$3);
  }

  Future<void> _submit() async {
    final front = _captured['front'];
    if (front == null) return;
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      final res = await BackendConfig.registerFaceProfile(
        name: widget.name,
        age: widget.age,
        heightCm: widget.heightCm,
        weightKg: widget.weightKg,
        fitnessLevel: 'Auto',
        photoPath: front,
        photoLeftPath: _captured['left'],
        photoRightPath: _captured['right'],
      );
      if (mounted) {
        Navigator.pop(context, res);
      }
    } catch (e) {
      if (mounted) {
        setState(() => _error = 'Enrollment failed: $e');
      }
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  void dispose() {
    _cam?.dispose();
    _tts.stop();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final allDone = _captured.length == 3;
    final prompt = allDone
        ? 'All 3 Face ID angles captured!'
        : 'Pose ${_stepIndex + 1}/3: ${_steps[_stepIndex].$3}';

    return Scaffold(
      appBar: AppBar(title: const Text('3-Angle Live Face ID')),
      body: Padding(
        padding: const EdgeInsets.all(AppSpace.md),
        child: Column(
          children: [
            const SizedBox(height: 8),
            // Circular Apple-Face-ID style viewfinder
            Container(
              width: 240,
              height: 240,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                border: Border.all(
                  color: allDone ? AppColors.ok : AppColors.accent,
                  width: 4,
                ),
                color: Colors.black,
              ),
              clipBehavior: Clip.antiAlias,
              child: _initializing
                  ? const Center(child: CircularProgressIndicator())
                  : (_cam != null && _cam!.value.isInitialized)
                      ? FittedBox(
                          fit: BoxFit.cover,
                          child: SizedBox(
                            width: _cam!.value.previewSize?.height ?? 240,
                            height: _cam!.value.previewSize?.width ?? 240,
                            child: CameraPreview(_cam!),
                          ),
                        )
                      : const Center(
                          child: Icon(Icons.videocam_off,
                              size: 48, color: Colors.white54),
                        ),
            ),
            const SizedBox(height: 16),
            Wrap(
              spacing: 8,
              children: [
                for (var i = 0; i < _steps.length; i++)
                  Chip(
                    avatar: Icon(
                      _captured.containsKey(_steps[i].$1)
                          ? Icons.check_circle
                          : Icons.face,
                      size: 18,
                      color: _captured.containsKey(_steps[i].$1)
                          ? AppColors.ok
                          : (i == _stepIndex
                              ? AppColors.accent
                              : AppColors.textDim),
                    ),
                    label: Text(_steps[i].$2),
                  ),
              ],
            ),
            const SizedBox(height: 12),
            Text(
              prompt,
              textAlign: TextAlign.center,
              style: const TextStyle(fontSize: 16, fontWeight: FontWeight.w700),
            ),
            if (_error != null) ...[
              const SizedBox(height: 8),
              Text(
                _error!,
                textAlign: TextAlign.center,
                style: const TextStyle(color: AppColors.bad, fontSize: 13),
              ),
            ],
            const SizedBox(height: 14),
            // Thumbnails of captured angles
            Row(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                for (final st in _steps)
                  Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 6),
                    child: Column(
                      children: [
                        Container(
                          width: 68,
                          height: 68,
                          decoration: BoxDecoration(
                            borderRadius: BorderRadius.circular(10),
                            border: Border.all(
                              color: _captured.containsKey(st.$1)
                                  ? AppColors.ok
                                  : AppColors.line,
                            ),
                            color: AppColors.surface,
                          ),
                          clipBehavior: Clip.antiAlias,
                          child: _captured.containsKey(st.$1)
                              ? Image.file(
                                  File(_captured[st.$1]!),
                                  fit: BoxFit.cover,
                                )
                              : const Icon(Icons.person_outline,
                                  color: AppColors.textDim),
                        ),
                        const SizedBox(height: 4),
                        Text(st.$1.toUpperCase(),
                            style: const TextStyle(
                                fontSize: 10, color: AppColors.textDim)),
                      ],
                    ),
                  ),
              ],
            ),
            const Spacer(),
            Row(
              children: [
                Expanded(
                  child: OutlinedButton.icon(
                    onPressed: _busy || _captured.isEmpty ? null : _retakeAll,
                    icon: const Icon(Icons.refresh),
                    label: const Text('Retake'),
                  ),
                ),
                const SizedBox(width: 10),
                Expanded(
                  flex: 2,
                  child: FilledButton.icon(
                    onPressed: _busy
                        ? null
                        : (allDone ? _submit : _captureCurrentAngle),
                    icon: Icon(allDone ? Icons.verified_user : Icons.camera),
                    label: Text(
                      _busy
                          ? 'Working...'
                          : (allDone
                              ? 'Register 3-Angle Face ID'
                              : 'Capture ${_steps[_stepIndex].$2}'),
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 12),
          ],
        ),
      ),
    );
  }
}
