"""
main.py
-------
Entry point for the PPE AI Detection Platform.

Usage examples
--------------
  # Webcam (default camera index 0)
  python main.py

  # Specific webcam index
  python main.py --source 1

  # IP camera / RTSP stream
  python main.py --source "rtsp://user:pass@192.168.1.100:554/stream1"

  # Lower confidence threshold
  python main.py --conf 0.35

  # Use GPU (CUDA)
  python main.py --device cuda

  # Skip every other frame (faster on slow machines)
  python main.py --skip 2

  # Run headless (no display window, logging only)
  python main.py --no-window
"""

from __future__ import annotations

import argparse
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PPE AI Detection Platform — YOLOv8 + OpenCV",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--source", default=None,
        help=(
            "Video source. Integer for webcam index (default 0), "
            "or a URL/path for IP camera / video file."
        ),
    )
    parser.add_argument(
        "--model", default=None,
        help="Override model path / hub name.",
    )
    parser.add_argument(
        "--conf", type=float, default=None,
        help="Detection confidence threshold (0–1, default 0.45).",
    )
    parser.add_argument(
        "--device", default=None,
        help="Inference device: cpu | cuda | mps",
    )
    parser.add_argument(
        "--skip", type=int, default=None,
        help="Process every N-th frame (default 1 = every frame).",
    )
    parser.add_argument(
        "--no-window", action="store_true",
        help="Run headless — no display window (logging only).",
    )
    parser.add_argument(
        "--log-dir", default=None,
        help="Directory for CSV violation logs (default: logs/).",
    )
    parser.add_argument(
        "--beep", action="store_true",
        help="Emit a beep on PPE violations.",
    )
    parser.add_argument(
        "--no-voice", action="store_true",
        help="Disable voice callout announcements (klaxon only).",
    )
    parser.add_argument(
        "--camera-name", default="Camera",
        help="Human-readable zone/camera label used in voice callout (e.g. 'Zone A').",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # --- Build config (import after arg parse so errors surface cleanly) ---
    try:
        from config import DetectionConfig
        from alert_manager import AlertManager
        from camera_stream import CameraStream
        from logger import ComplianceLogger
        from ppe_detector import PPEDetector
    except ImportError as exc:
        print(f"[ERROR] Missing dependency: {exc}")
        print("Run:  pip install -r requirements.txt")
        sys.exit(1)

    cfg = DetectionConfig()

    # Apply CLI overrides
    if args.model:
        cfg.model_path = args.model
    if args.conf is not None:
        cfg.confidence_threshold = args.conf
    if args.device:
        cfg.device = args.device
    if args.skip is not None:
        cfg.frame_skip = args.skip
    if args.no_window:
        cfg.show_window = False
    if args.log_dir:
        cfg.log_dir = args.log_dir
    if args.beep:
        cfg.beep_on_violation = True

    # Resolve source
    if args.source is None:
        source = cfg.camera_index
    else:
        # Try to cast to int (webcam index), fall back to string (URL/path)
        try:
            source = int(args.source)
        except ValueError:
            source = args.source

    print("=" * 55)
    print("  PPE AI DETECTION PLATFORM  —  RSGx Safety Monitor")
    print("=" * 55)
    print(f"  Model  : {cfg.model_path}")
    print(f"  Source : {source}")
    print(f"  Device : {cfg.device}")
    print(f"  Conf   : {cfg.confidence_threshold}")
    print("=" * 55 + "\n")

    # --- Initialise components ---
    detector = PPEDetector(config=cfg)
    logger = ComplianceLogger(
        log_dir=cfg.log_dir,
        alert_cooldown=cfg.alert_cooldown,
        beep_on_violation=cfg.beep_on_violation,
    )
    voice_enabled = not args.no_voice
    camera_name = args.camera_name

    alert_manager = AlertManager(
        screenshot_dir=cfg.screenshot_dir,
        audio_enabled=cfg.audio_alert_enabled,
        voice_enabled=voice_enabled,
        screenshot_enabled=cfg.screenshot_alert_enabled,
        cooldown=cfg.alert_cooldown_seconds,
    )
    stream = CameraStream(
        detector=detector,
        logger=logger,
        config=cfg,
        source=source,
        alert_manager=alert_manager,
        camera_name=camera_name,
    )

    # --- Run ---
    stream.run()


if __name__ == "__main__":
    main()
