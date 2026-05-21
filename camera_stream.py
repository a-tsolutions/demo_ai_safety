"""
camera_stream.py
----------------
Handles live webcam / CCTV stream capture and the main processing loop.

Supports:
  - USB webcam (index 0, 1, ...)
  - IP camera / RTSP stream (URL string)
  - Single-frame screenshot mode (for testing)
"""

from __future__ import annotations

import signal
import sys
import time
from typing import Optional, Union

import cv2

from alert_manager import AlertManager
from config import DetectionConfig
from logger import ComplianceLogger
from ppe_detector import FrameResult, PPEDetector


class CameraStream:
    """
    Opens a video source and runs the PPE detection loop.

    Parameters
    ----------
    detector : PPEDetector
        Initialised detection engine.
    logger : ComplianceLogger
        Compliance event logger.
    config : DetectionConfig
        Runtime config.
    source : Union[int, str]
        Camera index (int) or RTSP/HTTP URL (str).
    """

    def __init__(
        self,
        detector: PPEDetector,
        logger: ComplianceLogger,
        config: DetectionConfig,
        source: Union[int, str] = 0,
        alert_manager: Optional[AlertManager] = None,
        camera_name: str = "Camera",
    ) -> None:
        self.detector = detector
        self.logger = logger
        self.cfg = config
        self.source = source
        self.alert_manager = alert_manager
        self.camera_name = camera_name   # passed to voice callout
        self.cap: Optional[cv2.VideoCapture] = None
        self._running = False

        # Register Ctrl-C handler for graceful shutdown
        signal.signal(signal.SIGINT, self._handle_interrupt)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Open the stream and start the detection loop (blocking)."""
        self.cap = self._open_source()
        self._apply_camera_settings()
        print(f"[CameraStream] Stream opened: {self.source}")
        print("[CameraStream] Press  Q  to quit.")

        self._running = True
        frame_count = 0
        skip = max(1, self.cfg.frame_skip)   # process every N frames

        while self._running:
            ret, frame = self.cap.read()
            if not ret:
                print("[CameraStream] Stream ended or frame read failed.")
                break

            frame_count += 1
            if frame_count % skip != 0:
                # Still display the raw frame to keep the window responsive
                if self.cfg.show_window:
                    cv2.imshow(self.cfg.window_title, frame)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                        break
                continue

            # --- Run inference ---
            annotated, result = self.detector.process_frame(frame)

            # --- Log violations ---
            self.logger.log(result)

            # --- Alerts (klaxon + voice callout + screenshot) ---
            if self.alert_manager:
                self.alert_manager.trigger(annotated, result, self.camera_name)

            # --- Display ---
            if self.cfg.show_window:
                cv2.imshow(self.cfg.window_title, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    print("[CameraStream] Quit key pressed.")
                    break

                # Screenshot on  S
                if key in (ord("s"), ord("S")):
                    self._save_screenshot(annotated)

        self.release()

    def release(self) -> None:
        """Release resources."""
        self._running = False
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        self.logger.close()
        if self.alert_manager:
            self.alert_manager.close()
        print("[CameraStream] Resources released.")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _open_source(self) -> cv2.VideoCapture:
        """Open the video capture source with retry logic."""
        for attempt in range(1, 4):
            cap = cv2.VideoCapture(self.source)
            if cap.isOpened():
                return cap
            print(f"[CameraStream] Could not open source '{self.source}' "
                  f"(attempt {attempt}/3). Retrying in 2 s…")
            time.sleep(2)

        print(f"[CameraStream] ERROR: Unable to open source '{self.source}'.")
        print("  • For a webcam make sure the index is correct (try 0, 1, 2).")
        print("  • For an IP camera check the RTSP URL and network access.")
        sys.exit(1)

    def _apply_camera_settings(self) -> None:
        """Apply resolution and buffer size settings."""
        if self.cfg.camera_width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.camera_width)
        if self.cfg.camera_height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.camera_height)
        # Reduce internal buffer to minimise latency on live feeds
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[CameraStream] Resolution: {actual_w}×{actual_h}")

    def _save_screenshot(self, frame) -> None:
        """Save current annotated frame as a PNG."""
        import os
        os.makedirs("screenshots", exist_ok=True)
        filename = f"screenshots/ppe_{int(time.time())}.png"
        cv2.imwrite(filename, frame)
        print(f"[CameraStream] Screenshot saved: {filename}")

    def _handle_interrupt(self, *_) -> None:
        """Graceful shutdown on Ctrl-C."""
        print("\n[CameraStream] Interrupt received — shutting down…")
        self._running = False
