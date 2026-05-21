"""
ppe_detector.py
---------------
Core YOLOv8-based PPE detection engine.

Handles:
  - Model loading (auto-downloads first run)
  - Per-frame inference
  - PPE class mapping and compliance checks
  - Bounding box / label overlay rendering
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "ultralytics is not installed. Run:  pip install ultralytics"
    ) from exc

from config import DetectionConfig


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Detection:
    """Single object detection result."""
    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]   # x1, y1, x2, y2
    is_ppe: bool = False
    is_violation: bool = False         # True when "NO_<PPE>" class detected


@dataclass
class FrameResult:
    """Aggregated results for one video frame."""
    detections: List[Detection] = field(default_factory=list)
    compliance_status: str = "COMPLIANT"   # COMPLIANT | WARNING | VIOLATION
    missing_ppe: List[str] = field(default_factory=list)
    fps: float = 0.0
    timestamp: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------

COLOURS: Dict[str, Tuple[int, int, int]] = {
    "COMPLIANT":  (0, 200, 80),     # green
    "WARNING":    (0, 165, 255),    # orange
    "VIOLATION":  (0, 0, 220),      # red
    "DEFAULT":    (200, 200, 200),  # grey for non-PPE objects
}

# Per-class colours for bounding boxes (BGR)
CLASS_COLOURS: Dict[str, Tuple[int, int, int]] = {
    "hardhat":       (0, 200, 80),
    "helmet":        (0, 200, 80),
    "no_hardhat":    (0, 0, 220),
    "no_helmet":     (0, 0, 220),
    "vest":          (0, 200, 80),
    "safety_vest":   (0, 200, 80),
    "no_vest":       (0, 0, 220),
    "no_safety_vest":(0, 0, 220),
    "glasses":       (0, 200, 80),
    "safety_glasses":(0, 200, 80),
    "goggles":       (0, 200, 80),
    "no_glasses":    (0, 0, 220),
    "no_goggles":    (0, 0, 220),
    "gloves":           (0, 200, 80),
    "no_gloves":        (0, 0, 220),
    "mask":             (0, 200, 80),
    "no_mask":          (0, 0, 220),
    # Safety boots / shoes
    "boots":            (0, 200, 80),
    "safety_boots":     (0, 200, 80),
    "safety_shoes":     (0, 200, 80),
    "no_boots":         (0, 0, 220),
    "no_safety_boots":  (0, 0, 220),
    "no_safety_shoes":  (0, 0, 220),
    # Long pants / safety trousers (generic)
    "pants":                (0, 200, 80),
    "long_pants":           (0, 200, 80),
    "trousers":             (0, 200, 80),
    "safety_pants":         (0, 200, 80),
    # Taped / reflective hi-vis work pants (e.g. Bisley taped cargo)
    # These are the preferred compliant standard on Australian sites
    "taped_pants":          (0, 220, 180),   # teal — taped pants = best practice
    "taped_trousers":       (0, 220, 180),
    "reflective_pants":     (0, 220, 180),
    "hi_vis_pants":         (0, 220, 180),
    "work_pants":           (0, 200, 80),
    "cargo_pants":          (0, 200, 80),
    # Violations
    "no_pants":             (0, 0, 220),
    "no_long_pants":        (0, 0, 220),
    "no_trousers":          (0, 0, 220),
    "no_safety_pants":      (0, 0, 220),
    "no_taped_pants":       (0, 0, 220),
    "no_hi_vis_pants":      (0, 0, 220),
    "plain_pants":          (0, 100, 220),   # orange-red — pants present but no tape
    "shorts":               (0, 0, 220),     # shorts = pants violation
    "person":           (200, 180, 0),
}


# ---------------------------------------------------------------------------
# PPE Detector
# ---------------------------------------------------------------------------

class PPEDetector:
    """
    Wraps a YOLOv8 model and provides per-frame PPE compliance analysis.

    Parameters
    ----------
    config : DetectionConfig
        Runtime configuration (model path, confidence threshold, etc.)
    """

    def __init__(self, config: DetectionConfig) -> None:
        self.cfg = config
        print(f"[PPEDetector] Loading model: {config.model_path}")
        self.model = YOLO(config.model_path)
        self.model.to(config.device)

        # Resolve class names from the loaded model
        self.class_names: Dict[int, str] = self.model.names  # {0: 'hardhat', ...}
        print(f"[PPEDetector] Model classes: {list(self.class_names.values())}")

        # Cache which class IDs are "violation" classes (no_*)
        self._violation_ids = {
            idx for idx, name in self.class_names.items()
            if name.lower().startswith("no_") or name.lower().startswith("without_")
        }

        # Cache which class IDs are positive PPE classes
        self._ppe_ids = {
            idx for idx, name in self.class_names.items()
            if any(kw in name.lower() for kw in
                   ["hardhat", "helmet", "vest", "glasses", "goggles",
                    "gloves", "mask",
                    "boots", "shoes",                    # safety footwear
                    "pants", "trousers",                 # long pants (any)
                    "taped", "reflective", "hi_vis",     # taped/hi-vis pants
                    "work_pant", "cargo_pant",           # work trousers
                    "ppe"])
            and idx not in self._violation_ids
        }

        # Violation additions: shorts, plain_pants (no reflective tape)
        self._violation_ids |= {
            idx for idx, name in self.class_names.items()
            if any(kw in name.lower() for kw in ["shorts", "plain_pant"])
        }

        # Track taped-pants IDs separately for upgrade-level compliance hints
        self._taped_pants_ids = {
            idx for idx, name in self.class_names.items()
            if any(kw in name.lower() for kw in
                   ["taped", "reflective", "hi_vis_pant"])
            and idx not in self._violation_ids
        }

        self._fps_times: List[float] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, FrameResult]:
        """
        Run inference on a single BGR frame.

        Returns
        -------
        annotated_frame : np.ndarray
            Frame with bounding boxes, labels, and status overlay drawn.
        result : FrameResult
            Structured detection result.
        """
        t0 = time.perf_counter()

        results = self.model.predict(
            source=frame,
            conf=self.cfg.confidence_threshold,
            iou=self.cfg.iou_threshold,
            device=self.cfg.device,
            verbose=False,
        )

        frame_result = self._parse_results(results, frame.shape)
        frame_result.fps = self._compute_fps(t0)

        annotated = self._draw_overlays(frame.copy(), frame_result)
        return annotated, frame_result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _parse_results(self, results, frame_shape) -> FrameResult:
        """Convert raw YOLO results into a FrameResult."""
        detections: List[Detection] = []
        missing_ppe: List[str] = []

        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                cls_id = int(box.cls[0])
                label_raw = self.class_names.get(cls_id, str(cls_id))
                label = label_raw.replace("_", " ").title()
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                is_violation = cls_id in self._violation_ids
                is_ppe = cls_id in self._ppe_ids

                det = Detection(
                    label=label,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    is_ppe=is_ppe,
                    is_violation=is_violation,
                )
                detections.append(det)

                if is_violation:
                    # Convert "No Hardhat" → "Hardhat"
                    item = label.replace("No ", "").strip()
                    if item not in missing_ppe:
                        missing_ppe.append(item)

        # Determine overall compliance status
        if missing_ppe:
            status = "VIOLATION"
        elif any(d.is_ppe for d in detections):
            # Downgrade to WARNING if pants detected but NOT taped/reflective
            # (plain_pants label from a fine-tuned model)
            plain_pant_detected = any(
                "plain" in d.label.lower() for d in detections
            )
            status = "WARNING" if plain_pant_detected else "COMPLIANT"
            if plain_pant_detected and "Taped Pants" not in missing_ppe:
                missing_ppe.append("Taped Hi-Vis Pants")
        else:
            status = "WARNING"   # People detected but no PPE class seen at all

        return FrameResult(
            detections=detections,
            compliance_status=status,
            missing_ppe=missing_ppe,
        )

    def _draw_overlays(self, frame: np.ndarray, result: FrameResult) -> np.ndarray:
        """Draw bounding boxes, labels, FPS, and status banner."""
        h, w = frame.shape[:2]

        # --- Bounding boxes & labels ---
        for det in result.detections:
            x1, y1, x2, y2 = det.bbox
            colour = CLASS_COLOURS.get(
                det.label.lower().replace(" ", "_"),
                COLOURS["VIOLATION"] if det.is_violation else COLOURS["DEFAULT"]
            )
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)

            tag = f"{det.label} {det.confidence:.0%}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            # Label background
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), colour, -1)
            cv2.putText(
                frame, tag,
                (x1 + 3, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA,
            )

        # --- Status banner (top strip) ---
        status_colour = COLOURS[result.compliance_status]
        cv2.rectangle(frame, (0, 0), (w, 44), status_colour, -1)
        cv2.putText(
            frame,
            f"  {result.compliance_status}",
            (6, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.85,
            (255, 255, 255), 2, cv2.LINE_AA,
        )

        # --- Missing PPE list ---
        if result.missing_ppe:
            missing_str = "Missing: " + ", ".join(result.missing_ppe)
            cv2.putText(
                frame, missing_str,
                (6, 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 0, 220), 2, cv2.LINE_AA,
            )

        # --- FPS counter (bottom-right) ---
        fps_str = f"FPS: {result.fps:.1f}"
        (fw, fh), _ = cv2.getTextSize(fps_str, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.putText(
            frame, fps_str,
            (w - fw - 10, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
            (200, 200, 200), 1, cv2.LINE_AA,
        )

        return frame

    def _compute_fps(self, t0: float) -> float:
        """Rolling average FPS over the last 30 frames."""
        self._fps_times.append(time.perf_counter() - t0)
        if len(self._fps_times) > 30:
            self._fps_times.pop(0)
        avg = sum(self._fps_times) / len(self._fps_times)
        return 1.0 / avg if avg > 0 else 0.0
