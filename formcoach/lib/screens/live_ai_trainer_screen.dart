import 'dart:async';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';

import '../models/models.dart';
import '../services/backend_config.dart';
import '../services/backend_pose_analyzer.dart';
import '../theme/app_theme.dart';
import '../widgets/common.dart';
import 'shell.dart' as shell show analyzer;

/// Mobile equivalent of `http://localhost:8000` Tab 1 (Live Camera Trainer):
/// real-time workout detection (Auto-Detect + all 7 exercises), live skeleton &
/// bounding-box HUD, Face ID athlete card, Reps / Form Score / Joint Angle tiles,
/// and live TTS coaching cues as you exercise.
class LiveAiTrainerScreen extends StatefulWidget {
  const LiveAiTrainerScreen({super.key});

  @override
  State<LiveAiTrainerScreen> createState() => _LiveAiTrainerScreenState();
}

class _LiveAiTrainerScreenState extends State<LiveAiTrainerScreen> {
  static const List<(String, String)> _exerciseOptions = [
    ('auto', 'Auto-Detect Exercise (AI)'),
    ('squat', 'Squat'),
    ('pushup', 'Push-Up'),
    ('curl', 'Bicep Curl'),
    ('ohp', 'Shoulder Press / OHP'),
    ('row', 'Bent-Over Row / Deadlift'),
    ('lunge', 'Lunge'),
    ('arm_abduction', 'Arm Abduction (Lateral Raise)'),
  ];

  static const Map<String, String> _exDisplayNames = {
    'auto': 'Auto-Detecting...',
    'squat': 'Squat',
    'push': 'Push-Up',
    'curl': 'Bicep Curl',
    'shoulder': 'Shoulder Press / OHP',
    'row': 'Bent-Over Row / Deadlift',
    'lunge': 'Lunge',
    'arm_abduction': 'Arm Abduction',
  };

  String _selectedId = 'auto';
  bool _voiceOn = BackendConfig.voiceEnabled;
  bool _useFrontCam = true;
  bool _running = false;
  bool _cameraReady = false;
  bool _sending = false;
  String? _cameraError;

  CameraController? _cam;
  List<CameraDescription> _cameras = const [];
  StreamSubscription<FrameAnalysis>? _sub;
  Timer? _frameTimer;
  FrameAnalysis _frame = FrameAnalysis.empty;

  @override
  void initState() {
    super.initState();
    _initCamera();
  }

  Future<void> _initCamera() async {
    try {
      _cameras = await availableCameras();
      if (_cameras.isEmpty) {
        if (mounted) {
          setState(() => _cameraError = 'No camera found on this device.');
        }
        return;
      }
      await _openCamera();
    } catch (e) {
      if (mounted) setState(() => _cameraError = 'Camera error: $e');
    }
  }

  Future<void> _openCamera() async {
    await _cam?.dispose();
    final targetDir =
        _useFrontCam ? CameraLensDirection.front : CameraLensDirection.back;
    final chosen = _cameras.firstWhere(
      (c) => c.lensDirection == targetDir,
      orElse: () => _cameras.first,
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
      _cameraReady = true;
      _cameraError = null;
    });
  }

  Future<void> _flipCamera() async {
    if (_cameras.length < 2) return;
    setState(() {
      _useFrontCam = !_useFrontCam;
      _cameraReady = false;
    });
    await _openCamera();
  }

  Exercise _buildSelectedExercise() {
    final label = _exerciseOptions
        .firstWhere((e) => e.$1 == _selectedId, orElse: () => _exerciseOptions.first)
        .$2;
    return Exercise(
      id: _selectedId,
      name: label,
      muscle: 'Live AI',
      icon: Icons.auto_awesome,
      cue: 'Step into frame to begin.',
    );
  }

  Future<void> _startLive() async {
    if (_running) return;
    await shell.analyzer.load();
    await _sub?.cancel();
    _frameTimer?.cancel();

    setState(() {
      _running = true;
      _frame = const FrameAnalysis(
        reps: 0,
        formScore: 100,
        phase: 'Connecting',
        issues: [FormIssue('Connected! Step into frame to begin.', Severity.warn)],
      );
    });

    _sub = shell.analyzer.analyzeLive(_buildSelectedExercise()).listen((f) {
      if (mounted) setState(() => _frame = f);
    });

    if (shell.analyzer is BackendPoseAnalyzer) {
      final backend = shell.analyzer as BackendPoseAnalyzer;
      _frameTimer = Timer.periodic(const Duration(milliseconds: 240), (_) async {
        final c = _cam;
        if (!mounted || !_running || _sending || c == null || !c.value.isInitialized) {
          return;
        }
        _sending = true;
        try {
          final shot = await c.takePicture();
          final bytes = await shot.readAsBytes();
          backend.sendFrameBytes(bytes);
        } catch (_) {
        } finally {
          _sending = false;
        }
      });
    }
  }

  Future<void> _stopLive() async {
    _frameTimer?.cancel();
    _frameTimer = null;
    if (shell.analyzer is BackendPoseAnalyzer) {
      await (shell.analyzer as BackendPoseAnalyzer).finishLiveSet();
    }
    await _sub?.cancel();
    _sub = null;
    if (mounted) {
      setState(() => _running = false);
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(
            'Set finished! Reps: ${_frame.reps} • Form Score: ${_frame.formScore.round()}%',
          ),
        ),
      );
    }
  }

  @override
  void dispose() {
    _frameTimer?.cancel();
    _sub?.cancel();
    _cam?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final isBad = _frame.issues.any((i) => i.severity == Severity.bad);
    final topCue = _frame.issues.isNotEmpty
        ? _frame.issues.first.label
        : 'Step into frame facing the camera so Face ID locks onto you.';
    final detectedLbl = _exDisplayNames[_frame.detectedExercise ?? _selectedId] ??
        (_frame.detectedExercise ?? _selectedId);
    final angleTxt = _frame.primaryAngle != null
        ? '${_frame.primaryAngle!.round()}°'
        : '--°';

    return Scaffold(
      appBar: AppBar(
        title: const Text('Live AI Workout Detector'),
        actions: [
          IconButton(
            tooltip: 'Flip Camera',
            icon: const Icon(Icons.cameraswitch_outlined),
            onPressed: _cameras.length > 1 ? _flipCamera : null,
          ),
        ],
      ),
      body: ListView(
        padding: const EdgeInsets.fromLTRB(
            AppSpace.md, AppSpace.sm, AppSpace.md, AppSpace.xl),
        children: [
          // 1. Live Camera Stage + Skeleton + Bounding Box HUD
          ClipRRect(
            borderRadius: BorderRadius.circular(AppRadius.md),
            child: AspectRatio(
              aspectRatio: 4 / 3,
              child: Container(
                color: Colors.black,
                child: Stack(
                  fit: StackFit.expand,
                  children: [
                    if (_cameraReady && _cam != null && _cam!.value.isInitialized)
                      FittedBox(
                        fit: BoxFit.cover,
                        child: SizedBox(
                          width: _cam!.value.previewSize?.height ?? 4,
                          height: _cam!.value.previewSize?.width ?? 3,
                          child: CameraPreview(_cam!),
                        ),
                      )
                    else
                      Center(
                        child: Text(
                          _cameraError ?? 'Starting camera...',
                          style: const TextStyle(color: AppColors.textDim),
                        ),
                      ),
                    if (_running)
                      CustomPaint(
                        painter: _LiveHudPainter(
                          landmarks: _frame.landmarks,
                          personBox: _frame.personBox,
                          isBad: isBad,
                        ),
                      ),
                    if (_running)
                      Positioned(
                        top: 10,
                        left: 10,
                        child: Container(
                          padding: const EdgeInsets.symmetric(
                              horizontal: 10, vertical: 5),
                          decoration: BoxDecoration(
                            color: Colors.black.withValues(alpha: 0.72),
                            borderRadius: BorderRadius.circular(999),
                            border: Border.all(
                              color: isBad ? AppColors.bad : AppColors.ok,
                            ),
                          ),
                          child: Text(
                            '$detectedLbl • ${_frame.phase.toUpperCase()}',
                            style: TextStyle(
                              color: isBad ? AppColors.bad : AppColors.ok,
                              fontSize: 12,
                              fontWeight: FontWeight.w800,
                            ),
                          ),
                        ),
                      ),
                  ],
                ),
              ),
            ),
          ),
          const SizedBox(height: 12),

          // 2. Exercise Dropdown + Start / Stop Controls (just like localhost:8000!)
          Panel(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                DropdownButtonFormField<String>(
                  initialValue: _selectedId,
                  decoration: const InputDecoration(
                    labelText: 'Exercise Mode',
                    contentPadding:
                        EdgeInsets.symmetric(horizontal: 12, vertical: 10),
                  ),
                  items: [
                    for (final opt in _exerciseOptions)
                      DropdownMenuItem(value: opt.$1, child: Text(opt.$2)),
                  ],
                  onChanged: _running
                      ? null
                      : (v) {
                          if (v != null) setState(() => _selectedId = v);
                        },
                ),
                const SizedBox(height: 10),
                Row(
                  children: [
                    Expanded(
                      child: FilledButton.icon(
                        onPressed: _running ? null : _startLive,
                        icon: const Icon(Icons.play_arrow),
                        label: const Text('Start Live AI'),
                      ),
                    ),
                    const SizedBox(width: 8),
                    Expanded(
                      child: OutlinedButton.icon(
                        style: OutlinedButton.styleFrom(
                          foregroundColor: AppColors.bad,
                          side: const BorderSide(color: AppColors.bad),
                        ),
                        onPressed: _running ? _stopLive : null,
                        icon: const Icon(Icons.stop),
                        label: const Text('Stop & Save'),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 6),
                SwitchListTile.adaptive(
                  contentPadding: EdgeInsets.zero,
                  dense: true,
                  title: const Text('Voice Coaching Cues (TTS)',
                      style: TextStyle(fontSize: 13)),
                  value: _voiceOn,
                  activeThumbColor: AppColors.accent,
                  onChanged: (v) {
                    setState(() => _voiceOn = v);
                    BackendConfig.setVoiceEnabled(v);
                  },
                ),
              ],
            ),
          ),
          const SizedBox(height: 12),

          // 3. Live Stats Row (Reps · Form Score · Joint Angle)
          Row(
            children: [
              Expanded(
                child: StatTile(
                  value: '${_frame.reps}',
                  label: 'Reps',
                  icon: Icons.repeat,
                ),
              ),
              const SizedBox(width: 10),
              Expanded(
                child: StatTile(
                  value: '${_frame.formScore.round()}%',
                  label: 'Form Score',
                  icon: Icons.verified_outlined,
                ),
              ),
              const SizedBox(width: 10),
              Expanded(
                child: StatTile(
                  value: angleTxt,
                  label: 'Joint Angle',
                  icon: Icons.architecture,
                ),
              ),
            ],
          ),
          const SizedBox(height: 12),

          // 4. Live Coach Cue Box
          Container(
            padding: const EdgeInsets.all(14),
            decoration: BoxDecoration(
              color: AppColors.surface,
              borderRadius: BorderRadius.circular(AppRadius.md),
              border: Border(
                left: BorderSide(
                  color: isBad ? AppColors.bad : AppColors.ok,
                  width: 4,
                ),
              ),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  'Coach: $topCue',
                  style: TextStyle(
                    fontSize: 14,
                    fontWeight: FontWeight.w700,
                    color: isBad ? AppColors.bad : AppColors.text,
                  ),
                ),
                if (_frame.issues.length > 1) ...[
                  const SizedBox(height: 4),
                  for (final extra in _frame.issues.skip(1))
                    Text(
                      '• ${extra.label}',
                      style: const TextStyle(
                          fontSize: 12, color: AppColors.textDim),
                    ),
                ],
                const SizedBox(height: 6),
                Text(
                  'Exercise: $detectedLbl • Model: ${_frame.modelUsed ?? 'Random Forest'}',
                  style: const TextStyle(fontSize: 11, color: AppColors.textDim),
                ),
              ],
            ),
          ),
          const SizedBox(height: 10),

          // 5. Face ID Athlete HUD Card
          Panel(
            child: Row(
              children: [
                Icon(
                  _frame.athleteName != null
                      ? Icons.verified_user
                      : Icons.face_retouching_natural,
                  color: _frame.athleteName != null
                      ? AppColors.ok
                      : AppColors.textDim,
                ),
                const SizedBox(width: 10),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        _frame.athleteName ?? 'Face ID: Waiting for athlete...',
                        style: const TextStyle(
                            fontSize: 13, fontWeight: FontWeight.w700),
                      ),
                      Text(
                        _frame.athleteMeta ??
                            'Enroll 3-Angle Face ID in Profile to lock onto your name & level.',
                        style: const TextStyle(
                            fontSize: 11, color: AppColors.textDim),
                      ),
                    ],
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

class _LiveHudPainter extends CustomPainter {
  final List<Offset> landmarks;
  final List<double>? personBox;
  final bool isBad;

  const _LiveHudPainter({
    required this.landmarks,
    required this.personBox,
    required this.isBad,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final color = isBad ? AppColors.bad : AppColors.ok;

    if (personBox != null && personBox!.length >= 4) {
      final rect = Rect.fromLTRB(
        personBox![0] * size.width,
        personBox![1] * size.height,
        personBox![2] * size.width,
        personBox![3] * size.height,
      );
      canvas.drawRect(
        rect,
        Paint()
          ..color = color
          ..style = PaintingStyle.stroke
          ..strokeWidth = 2.2,
      );
    }

    if (landmarks.isEmpty) return;
    final bonePaint = Paint()
      ..color = color
      ..strokeWidth = 2.6
      ..strokeCap = StrokeCap.round;
    final jointPaint = Paint()..color = const Color(0xFF38BDF8);

    Offset toPx(Offset p) => Offset(p.dx * size.width, p.dy * size.height);

    for (final edge in skeletonEdges) {
      if (edge[0] >= landmarks.length || edge[1] >= landmarks.length) continue;
      final a = landmarks[edge[0]];
      final b = landmarks[edge[1]];
      if (a.dx < 0 || b.dx < 0) continue;
      canvas.drawLine(toPx(a), toPx(b), bonePaint);
    }
    for (final pt in landmarks) {
      if (pt.dx < 0) continue;
      canvas.drawCircle(toPx(pt), 4, jointPaint);
    }
  }

  @override
  bool shouldRepaint(covariant _LiveHudPainter old) =>
      old.landmarks != landmarks ||
      old.personBox != personBox ||
      old.isBad != isBad;
}
