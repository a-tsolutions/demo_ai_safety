"""
multi_camera.py
---------------
Multi-camera manager for the PPE AI Detection Platform.

Runs up to 4 concurrent camera streams, each on its own daemon thread.
Supports:
  - USB webcam (integer index)
  - RTSP stream (e.g. rtsp://user:pass@host/stream1)
  - MJPEG HTTP stream (e.g. http://10.5.5.9:8080/video.mjpeg)
  - Bluetooth-paired action cam (treated as a standard video device after pairing)

Usage
-----
  python multi_camera.py

  # Or import and call programmatically:
  from multi_camera import MultiCameraManager
  from config import DetectionConfig

  mgr = MultiCameraManager()
  mgr.add_camera(id='zone-a', source=0,       name='Zone Alpha')
  mgr.add_camera(id='zone-b', source=1,       name='Zone Bravo')
  mgr.add_camera(id='zone-c', source='rtsp://...', name='Zone Charlie')
  mgr.add_camera(id='zone-d', source='http://10.5.5.9:8080/video.mjpeg', name='Zone Delta')
  mgr.start_all()

  try:
      mgr.wait()          # blocks until all streams finish or Ctrl-C
  except KeyboardInterrupt:
      mgr.stop_all()
"""

from __future__ import annotations

import argparse
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union

import cv2

# ── Local imports (loaded lazily so CLI can show help without full stack) ──────
#   PPEDetector, ComplianceLogger, AlertManager, DetectionConfig imported in main()


# ═══════════════════════════════════════════════════════════════════════════════
# Data classes
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class CameraConfig:
    """Configuration for a single camera slot."""
    id: str                          # Logical ID, e.g. 'zone-a'
    source: Union[int, str]          # Webcam index, RTSP URL, or MJPEG URL
    name: str = "Camera"             # Human-readable zone label for voice callout
    conf: Optional[float] = None     # Override confidence threshold (None = use global)
    show_window: bool = True         # Show individual OpenCV window for this camera
    enabled: bool = True


@dataclass
class CameraStatus:
    """Runtime status for a single camera slot."""
    id: str
    name: str
    running: bool = False
    frame_count: int = 0
    violation_count: int = 0
    last_error: Optional[str] = None
    fps: float = 0.0
    _fps_t0: float = field(default_factory=time.time, repr=False)
    _fps_frames: int = field(default=0, repr=False)

    def tick(self) -> None:
        """Update FPS counter."""
        self._fps_frames += 1
        elapsed = time.time() - self._fps_t0
        if elapsed >= 2.0:
            self.fps = self._fps_frames / elapsed
            self._fps_frames = 0
            self._fps_t0 = time.time()


# ═══════════════════════════════════════════════════════════════════════════════
# Single-camera worker thread
# ═══════════════════════════════════════════════════════════════════════════════

class _CameraWorker:
    """
    Manages one camera stream on a background daemon thread.

    Parameters
    ----------
    cam_cfg : CameraConfig
        Camera-level config (source, name, etc.).
    global_cfg : DetectionConfig
        Platform-level config (model, thresholds, directories, etc.).
    alert_manager : AlertManager
        Shared alert manager instance (thread-safe trigger() calls).
    log_dir : str
        Base directory for per-camera CSV logs.
    """

    def __init__(
        self,
        cam_cfg: CameraConfig,
        global_cfg,               # DetectionConfig — imported at runtime
        alert_manager,            # AlertManager
        log_dir: str = "logs",
    ) -> None:
        self.cam_cfg = cam_cfg
        self.global_cfg = global_cfg
        self.alert_manager = alert_manager
        self.log_dir = log_dir

        self.status = CameraStatus(id=cam_cfg.id, name=cam_cfg.name)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ── Public API ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Spawn the worker thread."""
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name=f"cam-{self.cam_cfg.id}",
            daemon=True,
        )
        self._thread.start()
        self.status.running = True

    def stop(self) -> None:
        """Signal the worker to stop and wait for it."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
        self.status.running = False

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ── Internal ───────────────────────────────────────────────────────────────

    def _run(self) -> None:
        """Main loop — runs inside the daemon thread."""
        from ppe_detector import PPEDetector
        from logger import ComplianceLogger

        cfg = self.global_cfg
        cam = self.cam_cfg

        # Per-camera logger writes to  logs/<camera-id>.csv
        import os
        cam_log_dir = os.path.join(self.log_dir, cam.id)
        logger = ComplianceLogger(
            log_dir=cam_log_dir,
            alert_cooldown=cfg.alert_cooldown,
            beep_on_violation=cfg.beep_on_violation,
        )

        # Override confidence if specified per-camera
        if cam.conf is not None:
            cfg_override = _shallow_copy_config(cfg)
            cfg_override.confidence_threshold = cam.conf
        else:
            cfg_override = cfg

        detector = PPEDetector(config=cfg_override)

        cap = self._open_source()
        if cap is None:
            self.status.last_error = f"Could not open source: {cam.source}"
            self.status.running = False
            logger.close()
            return

        self._apply_camera_settings(cap)

        skip = max(1, cfg.frame_skip)
        local_frame_count = 0
        window_title = f"PPE | {cam.name}"

        print(f"[{cam.id}] Stream open — {cam.name}  ({cam.source})")

        try:
            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    print(f"[{cam.id}] Stream ended or read failed.")
                    break

                local_frame_count += 1
                self.status.frame_count += 1

                if local_frame_count % skip != 0:
                    # Show raw frame to keep window responsive even on skipped frames
                    if cam.show_window and cfg.show_window:
                        cv2.imshow(window_title, frame)
                        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                            break
                    continue

                # ── Inference ──────────────────────────────────────────────
                annotated, result = detector.process_frame(frame)

                # ── Log ────────────────────────────────────────────────────
                logger.log(result)

                # ── Alert (shared manager — trigger is thread-safe) ────────
                if self.alert_manager:
                    fired = self.alert_manager.trigger(
                        annotated, result, cam.name
                    )
                    if fired:
                        self.status.violation_count += 1

                # ── Display ────────────────────────────────────────────────
                if cam.show_window and cfg.show_window:
                    cv2.imshow(window_title, annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):
                        print(f"[{cam.id}] Quit key pressed.")
                        break
                    if key in (ord("s"), ord("S")):
                        self._save_screenshot(annotated)

                self.status.tick()

        finally:
            cap.release()
            cv2.destroyWindow(window_title)
            logger.close()
            self.status.running = False
            print(f"[{cam.id}] Worker stopped.")

    def _open_source(self) -> Optional[cv2.VideoCapture]:
        source = self.cam_cfg.source
        for attempt in range(1, 4):
            cap = cv2.VideoCapture(source)
            if cap.isOpened():
                return cap
            print(
                f"[{self.cam_cfg.id}] Could not open '{source}' "
                f"(attempt {attempt}/3). Retrying in 2 s…"
            )
            time.sleep(2)
        return None

    def _apply_camera_settings(self, cap: cv2.VideoCapture) -> None:
        cfg = self.global_cfg
        if cfg.camera_width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.camera_width)
        if cfg.camera_height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.camera_height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[{self.cam_cfg.id}] Resolution: {w}×{h}")

    def _save_screenshot(self, frame) -> None:
        import os
        dest = os.path.join(self.global_cfg.screenshot_dir, self.cam_cfg.id)
        os.makedirs(dest, exist_ok=True)
        filename = os.path.join(dest, f"ppe_{int(time.time())}.png")
        cv2.imwrite(filename, frame)
        print(f"[{self.cam_cfg.id}] Screenshot: {filename}")


# ═══════════════════════════════════════════════════════════════════════════════
# Multi-camera manager
# ═══════════════════════════════════════════════════════════════════════════════

class MultiCameraManager:
    """
    Manages up to 4 concurrent PPE camera streams.

    Each camera runs on its own daemon thread with a per-camera
    ComplianceLogger and a shared AlertManager (handles audio/voice callouts).

    Typical usage
    -------------
    mgr = MultiCameraManager()
    mgr.add_camera('zone-a', source=0,    name='Zone Alpha')
    mgr.add_camera('zone-b', source=1,    name='Zone Bravo')
    mgr.add_camera('zone-c', source='rtsp://...', name='Zone Charlie')
    mgr.start_all()
    mgr.wait()   # blocks; press Ctrl-C to stop
    """

    MAX_CAMERAS = 4

    def __init__(self, config=None) -> None:
        """
        Parameters
        ----------
        config : DetectionConfig, optional
            Shared platform config.  If None, a default is created.
        """
        if config is None:
            from config import DetectionConfig
            config = DetectionConfig()
        self.cfg = config

        self._workers: Dict[str, _CameraWorker] = {}
        self._alert_manager = None
        self._initialised = False

        # Graceful Ctrl-C
        signal.signal(signal.SIGINT, self._handle_interrupt)

    # ── Configuration API ──────────────────────────────────────────────────────

    def add_camera(
        self,
        id: str,
        source: Union[int, str],
        name: str = "Camera",
        conf: Optional[float] = None,
        show_window: bool = True,
    ) -> "MultiCameraManager":
        """
        Register a camera slot.  Call before start_all().

        Parameters
        ----------
        id : str
            Unique logical ID, e.g. 'zone-a'.
        source : int or str
            Webcam index, RTSP URL, or MJPEG HTTP URL.
        name : str
            Human-readable label used in voice callouts.
        conf : float, optional
            Per-camera confidence threshold override (0–1).
        show_window : bool
            Whether to open an OpenCV display window for this camera.
        """
        if len(self._workers) >= self.MAX_CAMERAS:
            raise ValueError(
                f"Maximum {self.MAX_CAMERAS} cameras supported. "
                f"Cannot add '{id}'."
            )
        if id in self._workers:
            raise ValueError(f"Camera id '{id}' already registered.")

        cam_cfg = CameraConfig(
            id=id,
            source=source,
            name=name,
            conf=conf,
            show_window=show_window,
        )
        self._workers[id] = _CameraWorker(
            cam_cfg=cam_cfg,
            global_cfg=self.cfg,
            alert_manager=None,   # injected in start_all()
            log_dir=self.cfg.log_dir,
        )
        return self   # fluent API

    def remove_camera(self, id: str) -> None:
        """Stop and deregister a camera slot (can be called while running)."""
        if id in self._workers:
            self._workers[id].stop()
            del self._workers[id]

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def start_all(self) -> None:
        """Initialise shared components and start all registered camera threads."""
        if not self._workers:
            print("[MultiCamera] No cameras registered. Nothing to start.")
            return

        self._ensure_alert_manager()

        # Inject shared alert manager into each worker
        for worker in self._workers.values():
            worker.alert_manager = self._alert_manager

        print(f"[MultiCamera] Starting {len(self._workers)} camera(s)…")
        for worker in self._workers.values():
            if worker.cam_cfg.enabled:
                worker.start()

    def stop_all(self) -> None:
        """Signal all workers to stop and wait for clean shutdown."""
        print("\n[MultiCamera] Stopping all cameras…")
        for worker in self._workers.values():
            worker.stop()
        if self._alert_manager:
            self._alert_manager.close()
        cv2.destroyAllWindows()
        print("[MultiCamera] All cameras stopped.")

    def wait(self) -> None:
        """
        Block the calling thread until all workers have finished
        (e.g. streams ended) or until stop_all() is called.
        """
        try:
            while any(w.is_alive() for w in self._workers.values()):
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop_all()

    # ── Status ─────────────────────────────────────────────────────────────────

    def status_report(self) -> List[CameraStatus]:
        """Return a snapshot of all camera statuses."""
        return [w.status for w in self._workers.values()]

    def print_status(self) -> None:
        """Print a human-readable status table to stdout."""
        print("\n" + "─" * 60)
        print(f"  {'ID':<10} {'Name':<18} {'Running':<9} {'Frames':<10} {'FPS':<7} {'Violations'}")
        print("─" * 60)
        for s in self.status_report():
            running = "✓" if s.running else "✗"
            print(
                f"  {s.id:<10} {s.name:<18} {running:<9} "
                f"{s.frame_count:<10} {s.fps:<7.1f} {s.violation_count}"
            )
        print("─" * 60 + "\n")

    # ── Internal ───────────────────────────────────────────────────────────────

    def _ensure_alert_manager(self) -> None:
        if self._alert_manager is not None:
            return
        from alert_manager import AlertManager
        self._alert_manager = AlertManager(
            screenshot_dir=self.cfg.screenshot_dir,
            audio_enabled=self.cfg.audio_alert_enabled,
            voice_enabled=True,
            screenshot_enabled=self.cfg.screenshot_alert_enabled,
            cooldown=self.cfg.alert_cooldown_seconds,
        )

    def _handle_interrupt(self, *_) -> None:
        print("\n[MultiCamera] Interrupt received — shutting down…")
        self.stop_all()
        sys.exit(0)


# ═══════════════════════════════════════════════════════════════════════════════
# Utility
# ═══════════════════════════════════════════════════════════════════════════════

def _shallow_copy_config(cfg):
    """Return a shallow copy of a DetectionConfig for per-camera overrides."""
    import copy
    return copy.copy(cfg)


# ═══════════════════════════════════════════════════════════════════════════════
# CLI entry point
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PPE AI — Multi-Camera Manager (up to 4 streams)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
  # 2 USB webcams
  python multi_camera.py --cameras "0,Zone Alpha" "1,Zone Bravo"

  # Mix: USB + RTSP + MJPEG
  python multi_camera.py \\
      --cameras \\
        "0,Zone Alpha" \\
        "rtsp://admin:pass@192.168.1.100:554/stream1,Zone Bravo" \\
        "http://10.5.5.9:8080/video.mjpeg,Zone Charlie"

  # GoPro (Bluetooth-paired, Wi-Fi stream):
  python multi_camera.py --cameras "http://10.5.5.9:8080/video.mjpeg,GoPro Zone D"

  # Discover Bluetooth cameras first:
  python bluetooth_scanner.py
""",
    )
    parser.add_argument(
        "--cameras",
        nargs="+",
        metavar="SOURCE,NAME",
        default=[],
        help=(
            "Camera definitions as 'source,name' pairs. "
            "Source can be webcam index (0,1,…), RTSP URL, or MJPEG URL. "
            "Up to 4 cameras. Example: \"0,Zone Alpha\" \"rtsp://…,Zone Bravo\""
        ),
    )
    parser.add_argument(
        "--conf", type=float, default=None,
        help="Global confidence threshold (0–1, default 0.45).",
    )
    parser.add_argument(
        "--device", default=None,
        help="Inference device: cpu | cuda | mps",
    )
    parser.add_argument(
        "--no-window", action="store_true",
        help="Run headless — no OpenCV display windows.",
    )
    parser.add_argument(
        "--no-voice", action="store_true",
        help="Disable TTS voice callouts.",
    )
    parser.add_argument(
        "--scan-bt", action="store_true",
        help="Run bluetooth_scanner.py and display discovered cameras before starting.",
    )
    parser.add_argument(
        "--status-interval", type=float, default=30.0,
        help="Print status table every N seconds (0 = disabled, default 30).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Import after arg parse so errors surface cleanly
    try:
        from config import DetectionConfig
    except ImportError as exc:
        print(f"[ERROR] Missing dependency: {exc}")
        print("Run:  pip install -r requirements.txt")
        sys.exit(1)

    cfg = DetectionConfig()
    if args.conf is not None:
        cfg.confidence_threshold = args.conf
    if args.device:
        cfg.device = args.device
    if args.no_window:
        cfg.show_window = False

    # ── Optional BT scan ──────────────────────────────────────────────────────
    if args.scan_bt:
        try:
            from bluetooth_scanner import scan_cameras, print_scan_results
            print("[MultiCamera] Scanning for Bluetooth cameras…")
            results = scan_cameras()
            print_scan_results(results)
            print()
        except ImportError:
            print("[MultiCamera] bluetooth_scanner.py not found — skipping BT scan.")

    # ── Parse camera definitions ───────────────────────────────────────────────
    print("=" * 60)
    print("  PPE AI DETECTION PLATFORM  —  Multi-Camera Mode")
    print("=" * 60)

    mgr = MultiCameraManager(config=cfg)

    zone_labels = ["Zone Alpha", "Zone Bravo", "Zone Charlie", "Zone Delta"]

    if not args.cameras:
        # Default: single webcam index 0
        print("[MultiCamera] No cameras specified — defaulting to webcam index 0.")
        mgr.add_camera("zone-a", source=0, name="Zone Alpha",
                       show_window=cfg.show_window)
    else:
        for idx, cam_str in enumerate(args.cameras[:MultiCameraManager.MAX_CAMERAS]):
            parts = cam_str.split(",", 1)
            raw_source = parts[0].strip()
            name = parts[1].strip() if len(parts) > 1 else zone_labels[idx]

            # Cast to int for webcam indices
            try:
                source: Union[int, str] = int(raw_source)
            except ValueError:
                source = raw_source

            slot_id = f"zone-{chr(ord('a') + idx)}"
            mgr.add_camera(slot_id, source=source, name=name,
                           show_window=cfg.show_window)
            print(f"  [{slot_id}] {name}  —  {source}")

    print("=" * 60 + "\n")

    # ── Override voice on shared alert manager ─────────────────────────────────
    if args.no_voice:
        # Monkey-patch before start_all() initialises the manager
        from alert_manager import AlertManager as _AM
        _orig_init = _AM.__init__
        def _no_voice_init(self_inner, **kw):
            kw["voice_enabled"] = False
            _orig_init(self_inner, **kw)
        _AM.__init__ = _no_voice_init

    # ── Start ─────────────────────────────────────────────────────────────────
    mgr.start_all()

    # ── Status printer ────────────────────────────────────────────────────────
    if args.status_interval > 0:
        def _status_loop():
            while any(w.is_alive() for w in mgr._workers.values()):
                time.sleep(args.status_interval)
                mgr.print_status()
        t = threading.Thread(target=_status_loop, name="status-printer", daemon=True)
        t.start()

    # ── Block until all streams finish ────────────────────────────────────────
    mgr.wait()


if __name__ == "__main__":
    main()
