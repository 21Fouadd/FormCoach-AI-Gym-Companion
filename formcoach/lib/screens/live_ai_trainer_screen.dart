import 'dart:async';
import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';

import '../models/models.dart';
import '../services/backend_config.dart';
import '../services/backend_pose_analyzer.dart';
import '../theme/app_theme.dart';
import 'shell.dart' as shell show analyzer;

/// Full-screen, zero-scroll Real-Time AI Workout Trainer (UI/UX Pro Max redesign).
/// - Uses `ResolutionPreset.low` (320x240) + response-driven frame pacing for
///   low-latency real-time tracking (~80-150 ms/frame).
/// - Uses `ValueNotifier` + `RepaintBoundary` so the camera preview never rebuilds
///   on incoming pose frames (60 FPS smooth UI).
class LiveAiTrainerScreen extends StatefulWidget {
  const LiveAiTrainerScreen({super.key});

  @override
  State<LiveAiTrainerScreen> createState() => _LiveAiTrainerScreenState();
}

class _LiveAiTrainerScreenState extends State<LiveAiTrainerScreen> {
  static const List<(String, String)> _exerciseOptions = [
    ('auto', 'Auto AI'),
    ('squat', 'Squat'),
    ('curl', 'Bicep Curl'),
    ('pushup', 'Push-Up'),
    ('ohp', 'Shoulder'),
    ('row', 'Row / DL'),
    ('lunge', 'Lunge'),
    ('arm_abduction', 'Lateral'),
  ];

  static const Map<String, String> _exDisplayNames = {
    'auto': 'Auto-Detecting',
    'squat': 'Squat',
    'push': 'Push-Up',
    'curl': 'Bicep Curl',
    'shoulder': 'Shoulder Press',
    'row': 'Row / Deadlift',
    'lunge': 'Lunge',
    'arm_abduction': 'Arm Abduction',
  };

  final ValueNotifier<FrameAnalysis> _frameNotifier =
      ValueNotifier<FrameAnalysis>(FrameAnalysis.empty);
  final ValueNotifier<int> _latencyMs = ValueNotifier<int>(0);

  String _selectedId = 'auto';
  bool _voiceOn = BackendConfig.voiceEnabled;
  bool _useFrontCam = true;
  bool _running = false;
  bool _cameraReady = false;
  bool _capturing = false;
  String? _cameraError;

  CameraController? _cam;
  List<CameraDescription> _cameras = const [];
  StreamSubscription<FrameAnalysis>? _sub;
  Timer? _watchdog;
  DateTime _lastSendAt = DateTime.now();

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
          setState(() => _cameraError = 'No camera available on this device.');
        }
        return;
      }
      await _openCamera();
    } catch (e) {
      if (mounted) setState(() => _cameraError = 'Camera unavailable: $e');
    }
  }

  Future<void> _openCamera() async {
    final old = _cam;
    _cam = null;
    await old?.dispose();

    final targetDir =
        _useFrontCam ? CameraLensDirection.front : CameraLensDirection.back;
    final chosen = _cameras.firstWhere(
      (c) => c.lensDirection == targetDir,
      orElse: () => _cameras.first,
    );
    // Low resolution (320x240) matches MediaPipe's internal input and streams 6x faster!
    final ctrl = CameraController(
      chosen,
      ResolutionPreset.low,
      enableAudio: false,
      imageFormatGroup: ImageFormatGroup.jpeg,
    );
    await ctrl.initialize();
    // Set minimum zoom level for widest possible field of view
    try {
      final minZoom = await ctrl.getMinZoomLevel();
      await ctrl.setZoomLevel(minZoom);
    } catch (_) {}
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
        .firstWhere((e) => e.$1 == _selectedId,
            orElse: () => _exerciseOptions.first)
        .$2;
    return Exercise(
      id: _selectedId,
      name: label,
      muscle: 'Live AI',
      icon: Icons.sensors,
      cue: 'Step into frame to begin.',
    );
  }

  Future<void> _captureAndSendOnce() async {
    final c = _cam;
    if (!mounted || !_running || _capturing || c == null || !c.value.isInitialized) {
      return;
    }
    if (shell.analyzer is! BackendPoseAnalyzer) return;
    final backend = shell.analyzer as BackendPoseAnalyzer;

    _capturing = true;
    try {
      final shot = await c.takePicture();
      final bytes = await shot.readAsBytes();
      // Clean up temp JPEG immediately so storage stays clean
      try {
        await File(shot.path).delete();
      } catch (_) {}
      if (!_running || !mounted) return;
      _lastSendAt = DateTime.now();
      backend.sendFrameBytes(bytes);
    } catch (_) {
    } finally {
      _capturing = false;
    }
  }

  Future<void> _startLive() async {
    if (_running) return;
    await shell.analyzer.load();
    await _sub?.cancel();
    _watchdog?.cancel();

    setState(() => _running = true);
    _frameNotifier.value = const FrameAnalysis(
      reps: 0,
      formScore: 100,
      phase: 'Ready',
      issues: [FormIssue('Connected! Step into frame to begin.', Severity.warn)],
    );

    _sub = shell.analyzer.analyzeLive(_buildSelectedExercise()).listen((f) {
      if (!mounted) return;
      final rtt = DateTime.now().difference(_lastSendAt).inMilliseconds;
      if (rtt > 0 && rtt < 5000) _latencyMs.value = rtt;
      _frameNotifier.value = f;
      // Response-driven loop: immediately queue next frame after a tiny 35ms yield
      if (_running) {
        Future.delayed(const Duration(milliseconds: 35), _captureAndSendOnce);
      }
    });

    // Kick off first frame + safety watchdog in case a packet is dropped
    Future.delayed(const Duration(milliseconds: 150), _captureAndSendOnce);
    _watchdog = Timer.periodic(const Duration(milliseconds: 1100), (_) {
      if (!_running) return;
      if (DateTime.now().difference(_lastSendAt).inMilliseconds > 1000) {
        _captureAndSendOnce();
      }
    });
  }

  Future<void> _stopLive({bool showToast = true}) async {
    _watchdog?.cancel();
    _watchdog = null;
    if (shell.analyzer is BackendPoseAnalyzer) {
      await (shell.analyzer as BackendPoseAnalyzer).finishLiveSet();
    }
    await _sub?.cancel();
    _sub = null;
    if (mounted) {
      setState(() => _running = false);
      if (showToast) {
        final f = _frameNotifier.value;
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            behavior: SnackBarBehavior.floating,
            content: Text(
              'Set saved! ${f.reps} reps • ${f.formScore.round()}% form score',
            ),
          ),
        );
      }
    }
  }

  Future<void> _selectExercise(String id) async {
    if (id == _selectedId) return;
    final wasRunning = _running;
    if (wasRunning) {
      await _stopLive(showToast: false);
    }
    setState(() => _selectedId = id);
    if (wasRunning) {
      await _startLive();
    }
  }

  @override
  void dispose() {
    _watchdog?.cancel();
    _sub?.cancel();
    _cam?.dispose();
    _frameNotifier.dispose();
    _latencyMs.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.black,
      body: Stack(
        fit: StackFit.expand,
        children: [
          // 1. Full wide-angle uncropped camera preview + aligned skeleton overlay
          // Using BoxFit.contain (instead of cover) preserves the full laptop-webcam FOV!
          if (_cameraReady && _cam != null && _cam!.value.isInitialized)
            Center(
              child: FittedBox(
                fit: BoxFit.contain,
                child: SizedBox(
                  width: _cam!.value.previewSize?.height ?? 3,
                  height: _cam!.value.previewSize?.width ?? 4,
                  child: Stack(
                    fit: StackFit.expand,
                    children: [
                      CameraPreview(_cam!),
                      if (_running)
                        RepaintBoundary(
                          child: ValueListenableBuilder<FrameAnalysis>(
                            valueListenable: _frameNotifier,
                            builder: (_, frame, __) => CustomPaint(
                              painter: _LiveHudPainter(
                                landmarks: frame.landmarks,
                                personBox: frame.personBox,
                                isBad: frame.issues
                                    .any((i) => i.severity == Severity.bad),
                              ),
                            ),
                          ),
                        ),
                    ],
                  ),
                ),
              ),
            )
          else
            Container(
              color: AppColors.bg,
              alignment: Alignment.center,
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Icon(
                    _cameraError != null
                        ? Icons.videocam_off_outlined
                        : Icons.videocam_outlined,
                    size: 52,
                    color: AppColors.textDim,
                  ),
                  const SizedBox(height: 12),
                  Text(
                    _cameraError ?? 'Starting high-speed camera...',
                    style: const TextStyle(color: AppColors.textDim),
                  ),
                ],
              ),
            ),

          // 3. Subtle top & bottom gradients for crisp 4.5:1+ HUD contrast
          const Positioned(
            top: 0,
            left: 0,
            right: 0,
            height: 140,
            child: IgnorePointer(
              child: DecoratedBox(
                decoration: BoxDecoration(
                  gradient: LinearGradient(
                    begin: Alignment.topCenter,
                    end: Alignment.bottomCenter,
                    colors: [Color(0xD90B0E14), Color(0x000B0E14)],
                  ),
                ),
              ),
            ),
          ),
          const Positioned(
            bottom: 0,
            left: 0,
            right: 0,
            height: 310,
            child: IgnorePointer(
              child: DecoratedBox(
                decoration: BoxDecoration(
                  gradient: LinearGradient(
                    begin: Alignment.bottomCenter,
                    end: Alignment.topCenter,
                    colors: [Color(0xF20B0E14), Color(0x990B0E14), Color(0x000B0E14)],
                  ),
                ),
              ),
            ),
          ),

          // 4. Floating HUD Controls (Zero Scroll, 1-Tap Everything!)
          SafeArea(
            child: Column(
              children: [
                // Top Action Bar
                Padding(
                  padding: const EdgeInsets.fromLTRB(12, 8, 12, 6),
                  child: Row(
                    children: [
                      _CircleHudBtn(
                        icon: Icons.arrow_back,
                        tooltip: 'Back',
                        onTap: () async {
                          if (_running) await _stopLive(showToast: false);
                          if (context.mounted) Navigator.pop(context);
                        },
                      ),
                      const SizedBox(width: 8),
                      // Live status + latency pill
                      Expanded(
                        child: ValueListenableBuilder<FrameAnalysis>(
                          valueListenable: _frameNotifier,
                          builder: (_, frame, __) {
                            final detected =
                                _exDisplayNames[frame.detectedExercise ?? _selectedId] ??
                                    (frame.detectedExercise ?? _selectedId);
                            return ValueListenableBuilder<int>(
                              valueListenable: _latencyMs,
                              builder: (_, ms, __) => Container(
                                padding: const EdgeInsets.symmetric(
                                    horizontal: 12, vertical: 8),
                                decoration: BoxDecoration(
                                  color: const Color(0xCC131720),
                                  borderRadius: BorderRadius.circular(999),
                                  border: Border.all(
                                    color: _running
                                        ? AppColors.accent.withValues(alpha: 0.7)
                                        : AppColors.line,
                                  ),
                                ),
                                child: Row(
                                  mainAxisSize: MainAxisSize.min,
                                  children: [
                                    Container(
                                      width: 8,
                                      height: 8,
                                      decoration: BoxDecoration(
                                        shape: BoxShape.circle,
                                        color: _running
                                            ? AppColors.ok
                                            : AppColors.textDim,
                                      ),
                                    ),
                                    const SizedBox(width: 8),
                                    Flexible(
                                      child: Text(
                                        _running
                                            ? '$detected${ms > 0 ? ' • ${ms}ms' : ''}'
                                            : 'Live AI Ready',
                                        overflow: TextOverflow.ellipsis,
                                        style: const TextStyle(
                                          fontSize: 13,
                                          fontWeight: FontWeight.w800,
                                          color: AppColors.text,
                                        ),
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                            );
                          },
                        ),
                      ),
                      const SizedBox(width: 8),
                      _CircleHudBtn(
                        icon: _voiceOn ? Icons.volume_up : Icons.volume_off,
                        tooltip: 'Voice Cues',
                        active: _voiceOn,
                        onTap: () {
                          setState(() => _voiceOn = !_voiceOn);
                          BackendConfig.setVoiceEnabled(_voiceOn);
                        },
                      ),
                      const SizedBox(width: 6),
                      _CircleHudBtn(
                        icon: Icons.cameraswitch_outlined,
                        tooltip: 'Flip Camera',
                        onTap: _cameras.length > 1 ? _flipCamera : null,
                      ),
                    ],
                  ),
                ),

                // Floating Face ID Athlete Badge (appears automatically when recognized)
                ValueListenableBuilder<FrameAnalysis>(
                  valueListenable: _frameNotifier,
                  builder: (_, frame, __) {
                    if (frame.athleteName == null) {
                      return const SizedBox.shrink();
                    }
                    return Padding(
                      padding: const EdgeInsets.symmetric(horizontal: 14),
                      child: Align(
                        alignment: Alignment.centerLeft,
                        child: Container(
                          padding: const EdgeInsets.symmetric(
                              horizontal: 10, vertical: 6),
                          decoration: BoxDecoration(
                            color: const Color(0xCC131720),
                            borderRadius: BorderRadius.circular(12),
                            border: Border.all(color: AppColors.ok),
                          ),
                          child: Row(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              const Icon(Icons.verified_user,
                                  size: 16, color: AppColors.ok),
                              const SizedBox(width: 6),
                              Text(
                                '${frame.athleteName}${frame.athleteMeta != null ? ' · ${frame.athleteMeta}' : ''}',
                                style: const TextStyle(
                                  fontSize: 11.5,
                                  fontWeight: FontWeight.w700,
                                  color: AppColors.text,
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                    );
                  },
                ),

                const Spacer(),

                // Bottom Coaching Dock (Isolated ValueListenableBuilder for 60 FPS)
                Padding(
                  padding: const EdgeInsets.fromLTRB(12, 0, 12, 12),
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      // Live Telemetry + Coach Cue
                      ValueListenableBuilder<FrameAnalysis>(
                        valueListenable: _frameNotifier,
                        builder: (_, frame, __) {
                          final isBad = frame.issues
                              .any((i) => i.severity == Severity.bad);
                          final topCue = frame.issues.isNotEmpty
                              ? frame.issues.first.label
                              : 'Tap Start Live to track reps & form in real time';
                          final angleTxt = frame.primaryAngle != null
                              ? '${frame.primaryAngle!.round()}°'
                              : '--°';
                          return Column(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              // Compact High-Contrast Metrics Row
                              Row(
                                children: [
                                  _MetricPill(
                                    label: 'REPS',
                                    value: '${frame.reps}',
                                    accent: AppColors.accent,
                                  ),
                                  const SizedBox(width: 8),
                                  _MetricPill(
                                    label: 'FORM',
                                    value: '${frame.formScore.round()}%',
                                    accent: isBad ? AppColors.bad : AppColors.ok,
                                  ),
                                  const SizedBox(width: 8),
                                  _MetricPill(
                                    label: 'ANGLE',
                                    value: angleTxt,
                                    accent: const Color(0xFF38BDF8),
                                  ),
                                ],
                              ),
                              const SizedBox(height: 8),
                              // Live Coach Cue Banner
                              AnimatedContainer(
                                duration: const Duration(milliseconds: 200),
                                width: double.infinity,
                                padding: const EdgeInsets.symmetric(
                                    horizontal: 14, vertical: 10),
                                decoration: BoxDecoration(
                                  color: const Color(0xE0131720),
                                  borderRadius: BorderRadius.circular(14),
                                  border: Border.all(
                                    color: isBad
                                        ? AppColors.bad
                                        : (_running
                                            ? AppColors.ok.withValues(alpha: 0.7)
                                            : AppColors.line),
                                    width: 1.5,
                                  ),
                                ),
                                child: Row(
                                  children: [
                                    Icon(
                                      isBad
                                          ? Icons.warning_amber_rounded
                                          : Icons.check_circle_outline,
                                      color: isBad ? AppColors.bad : AppColors.ok,
                                      size: 20,
                                    ),
                                    const SizedBox(width: 10),
                                    Expanded(
                                      child: Column(
                                        crossAxisAlignment:
                                            CrossAxisAlignment.start,
                                        children: [
                                          Text(
                                            topCue,
                                            maxLines: 2,
                                            overflow: TextOverflow.ellipsis,
                                            style: TextStyle(
                                              fontSize: 13.5,
                                              fontWeight: FontWeight.w700,
                                              color: isBad
                                                  ? const Color(0xFFFECACA)
                                                  : AppColors.text,
                                            ),
                                          ),
                                          Text(
                                            'Model: ${frame.modelUsed ?? 'Random Forest'} · Phase: ${frame.phase}',
                                            style: const TextStyle(
                                              fontSize: 11,
                                              color: AppColors.textDim,
                                            ),
                                          ),
                                        ],
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                            ],
                          );
                        },
                      ),
                      const SizedBox(height: 10),

                      // 1-Tap Horizontal Exercise Selector Chips
                      SizedBox(
                        height: 38,
                        child: ListView.separated(
                          scrollDirection: Axis.horizontal,
                          itemCount: _exerciseOptions.length,
                          separatorBuilder: (_, __) => const SizedBox(width: 6),
                          itemBuilder: (_, i) {
                            final opt = _exerciseOptions[i];
                            final selected = opt.$1 == _selectedId;
                            return ChoiceChip(
                              label: Text(opt.$2),
                              selected: selected,
                              onSelected: (_) => _selectExercise(opt.$1),
                              selectedColor: AppColors.accent,
                              backgroundColor: const Color(0xCC131720),
                              labelStyle: TextStyle(
                                fontSize: 12.5,
                                fontWeight: FontWeight.w700,
                                color: selected
                                    ? AppColors.onAccent
                                    : AppColors.text,
                              ),
                              side: BorderSide(
                                color: selected
                                    ? AppColors.accent
                                    : AppColors.line,
                              ),
                              showCheckmark: false,
                              visualDensity: VisualDensity.compact,
                            );
                          },
                        ),
                      ),
                      const SizedBox(height: 10),

                      // Primary 54px Start / Stop CTA
                      SizedBox(
                        width: double.infinity,
                        height: 54,
                        child: FilledButton.icon(
                          style: FilledButton.styleFrom(
                            backgroundColor:
                                _running ? AppColors.bad : AppColors.accent,
                            foregroundColor: _running
                                ? Colors.white
                                : AppColors.onAccent,
                          ),
                          onPressed: _running ? () => _stopLive() : _startLive,
                          icon: Icon(
                            _running ? Icons.stop_rounded : Icons.play_arrow_rounded,
                            size: 26,
                          ),
                          label: Text(
                            _running ? 'Stop & Save Set' : 'Start Live Tracking',
                            style: const TextStyle(
                              fontSize: 16,
                              fontWeight: FontWeight.w800,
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
        ],
      ),
    );
  }
}

class _CircleHudBtn extends StatelessWidget {
  final IconData icon;
  final String tooltip;
  final VoidCallback? onTap;
  final bool active;

  const _CircleHudBtn({
    required this.icon,
    required this.tooltip,
    this.onTap,
    this.active = false,
  });

  @override
  Widget build(BuildContext context) {
    return Tooltip(
      message: tooltip,
      child: Material(
        color: active ? AppColors.accent : const Color(0xCC131720),
        shape: const CircleBorder(),
        child: InkWell(
          customBorder: const CircleBorder(),
          onTap: onTap,
          child: SizedBox(
            width: 44,
            height: 44,
            child: Icon(
              icon,
              size: 22,
              color: active ? AppColors.onAccent : AppColors.text,
            ),
          ),
        ),
      ),
    );
  }
}

class _MetricPill extends StatelessWidget {
  final String label;
  final String value;
  final Color accent;

  const _MetricPill({
    required this.label,
    required this.value,
    required this.accent,
  });

  @override
  Widget build(BuildContext context) {
    return Expanded(
      child: Container(
        padding: const EdgeInsets.symmetric(vertical: 8, horizontal: 10),
        decoration: BoxDecoration(
          color: const Color(0xD9131720),
          borderRadius: BorderRadius.circular(14),
          border: Border.all(color: AppColors.line),
        ),
        child: Column(
          children: [
            Text(
              value,
              style: TextStyle(
                fontSize: 22,
                fontWeight: FontWeight.w900,
                color: accent,
                height: 1.1,
              ),
            ),
            const SizedBox(height: 2),
            Text(
              label,
              style: const TextStyle(
                fontSize: 10,
                fontWeight: FontWeight.w700,
                letterSpacing: 0.8,
                color: AppColors.textDim,
              ),
            ),
          ],
        ),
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
      final r = Rect.fromLTRB(
        personBox![0] * size.width,
        personBox![1] * size.height,
        personBox![2] * size.width,
        personBox![3] * size.height,
      );
      canvas.drawRRect(
        RRect.fromRectAndRadius(r, const Radius.circular(10)),
        Paint()
          ..color = color.withValues(alpha: 0.85)
          ..style = PaintingStyle.stroke
          ..strokeWidth = 2.2,
      );
    }

    if (landmarks.isEmpty) return;
    final bonePaint = Paint()
      ..color = color
      ..strokeWidth = 3.0
      ..strokeCap = StrokeCap.round;
    final jointFill = Paint()..color = const Color(0xFF38BDF8);
    final jointRing = Paint()
      ..color = Colors.white
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.4;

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
      final c = toPx(pt);
      canvas.drawCircle(c, 4.5, jointFill);
      canvas.drawCircle(c, 4.5, jointRing);
    }
  }

  @override
  bool shouldRepaint(covariant _LiveHudPainter old) =>
      old.landmarks != landmarks ||
      old.personBox != personBox ||
      old.isBad != isBad;
}
