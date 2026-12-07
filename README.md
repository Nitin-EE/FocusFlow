# FocusFlow — Multimodal Edge-Vision Study & Ergonomics Telemetry Engine

FocusFlow is a real-time, local computer-vision productivity and fatigue monitor built with Python, OpenCV, and MediaPipe. It fuses a 478-point 3D facial landmark mesh with an EfficientDet-Lite0 object detector to distinguish between legitimate offline note-taking and smartphone distractions or micro-sleep, logging structured session telemetry and generating post-session visual analytics.

## Key Features
- **Context-Aware Gaze vs. Phone Detection:** Distinguishes looking down at a notebook/textbook (`WRITING_NOTES`) from picking up a smartphone (`PHONE_DISTRACTION`).
- **Neural Drowsiness Detection:** Uses MediaPipe eye-blink blendshapes (`eyeBlinkLeft` / `eyeBlinkRight`) with a configurable 5-second threshold to catch fatigue and trigger an acoustic alarm.
- **Temporal State Smoothing:** Debounces frame-level noise via rolling state buffers and configurable hold timers.
- **Automated Session Analytics:** Exports timestamped state transitions to CSV (`pandas`) and generates a summary breakdown chart (`matplotlib`) on exit.

## Quickstart
1. Clone the repository and install dependencies:
   ```bash
   pip install -r requirements.txt


![Sample Report](assets/sample_report.png)
