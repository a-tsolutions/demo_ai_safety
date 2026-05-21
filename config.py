"""
config.py
---------
Central configuration for the PPE AI detection platform.

Edit this file to tune model, camera, display and alert settings
without touching the rest of the codebase.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DetectionConfig:
    # ------------------------------------------------------------------
    # Model settings
    # ------------------------------------------------------------------

    # Path to the YOLOv8 weights file.
    #
    # Option A — PPE model with boots + pants support (recommended).
    # Detects: helmet, vest, gloves, mask, safety boots, long pants.
    # First run auto-downloads ~6 MB:
    #   model_path = "keremberke/yolov8m-ppe-detection"   (via hub)
    #
    # Option B — Point to a local .pt file you've trained or downloaded
    # (use this for custom boot/pants classes or site-specific data):
    #   model_path = "models/ppe_yolov8m.pt"
    #
    # Option C — General YOLOv8 model (detects "person" only,
    # no PPE class breakdown):
    #   model_path = "yolov8n.pt"
    #
    # NOTE — Safety boots & taped work pants:
    #   The default hub model supports boots/safety_shoes natively.
    #
    #   Target garment for pants: Bisley-style taped cargo trousers —
    #   navy/khaki work pants with twin reflective tape strips on the lower
    #   legs (AS/NZS 4602.1 compliant). These are standard PPE on Australian
    #   construction and civil sites.
    #
    #   Taped/reflective pants detection requires a fine-tuned model.
    #   Class names the system recognises automatically:
    #     Best practice (teal box):
    #       taped_pants, taped_trousers, reflective_pants, hi_vis_pants
    #     Compliant (green box):
    #       pants, long_pants, trousers, work_pants, cargo_pants
    #     Warning (orange box):
    #       plain_pants  (pants visible but no reflective tape detected)
    #     Violation (red box):
    #       no_pants, no_long_pants, no_taped_pants, shorts
    #     Footwear compliant (green):
    #       boots, safety_boots, safety_shoes
    #     Footwear violation (red):
    #       no_boots, no_safety_boots, no_safety_shoes
    #
    model_path: str = "keremberke/yolov8m-ppe-detection"

    # Confidence threshold (0–1). Detections below this are discarded.
    confidence_threshold: float = 0.45

    # Intersection-over-union threshold for non-maximum suppression.
    iou_threshold: float = 0.45

    # Inference device: "cpu", "cuda", "mps" (Apple Silicon)
    device: str = "cpu"

    # ------------------------------------------------------------------
    # Camera / stream settings
    # ------------------------------------------------------------------

    # Camera index for a USB webcam (0 = default).
    # Can be overridden from the CLI with --source.
    camera_index: int = 0

    # Target resolution (set to None to use camera default).
    camera_width:  Optional[int] = 1280
    camera_height: Optional[int] = 720

    # Process every N-th frame (1 = every frame, 2 = every other, etc.)
    # Increase to reduce CPU/GPU load on slower machines.
    frame_skip: int = 1

    # ------------------------------------------------------------------
    # Display settings
    # ------------------------------------------------------------------

    show_window: bool = True
    window_title: str = "PPE Detection — RSGx Safety Monitor"

    # ------------------------------------------------------------------
    # Logging & alert settings
    # ------------------------------------------------------------------

    log_dir: str = "logs"

    # Minimum seconds between repeat console alerts for the same violation.
    alert_cooldown: float = 5.0

    # Emit a terminal beep (ASCII BEL) on violations (legacy fallback).
    beep_on_violation: bool = False

    # ------------------------------------------------------------------
    # Alert manager settings
    # ------------------------------------------------------------------

    # Play an audio alarm when a PPE violation is detected.
    audio_alert_enabled: bool = True

    # Auto-save an annotated screenshot on each violation.
    screenshot_alert_enabled: bool = True

    # Folder where violation screenshots are saved.
    # Files are named:  violation_YYYYMMDD_HHMMSS_<MissingPPE>.jpg
    screenshot_dir: str = "violations"

    # Minimum seconds between successive alert triggers (audio + screenshot).
    # Prevents alarm fatigue on continuous violations.
    alert_cooldown_seconds: float = 5.0
