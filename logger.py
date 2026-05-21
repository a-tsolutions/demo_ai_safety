"""
logger.py
---------
Compliance event logger and alert system.

Responsibilities:
  - Writes violation events to a timestamped CSV log file
  - Debounces repeat alerts (configurable cooldown)
  - Prints colour-coded console alerts
  - Optional: plays a system beep on violation
"""

from __future__ import annotations

import csv
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from ppe_detector import FrameResult


# ANSI colours for terminal output
_RED    = "\033[91m"
_YELLOW = "\033[93m"
_GREEN  = "\033[92m"
_RESET  = "\033[0m"


class ComplianceLogger:
    """
    Logs PPE compliance events and raises alerts.

    Parameters
    ----------
    log_dir : str
        Directory where CSV logs are written.
    alert_cooldown : float
        Minimum seconds between console/beep alerts for the same violation.
    beep_on_violation : bool
        Whether to emit an ASCII beep on a violation event.
    """

    def __init__(
        self,
        log_dir: str = "logs",
        alert_cooldown: float = 5.0,
        beep_on_violation: bool = False,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.alert_cooldown = alert_cooldown
        self.beep_on_violation = beep_on_violation

        self._last_alert_time: float = 0.0
        self._last_status: Optional[str] = None
        self._csv_file = None
        self._csv_writer = None
        self._total_frames = 0
        self._violation_frames = 0

        self._open_log_file()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def log(self, result: FrameResult) -> None:
        """Process a FrameResult — log and alert if needed."""
        self._total_frames += 1
        now = time.time()

        if result.compliance_status == "VIOLATION":
            self._violation_frames += 1
            self._write_csv(result)
            self._maybe_alert(result, now)

        elif result.compliance_status == "WARNING":
            # Warning = person visible but no PPE class detected at all
            self._write_csv(result)

        self._last_status = result.compliance_status

    def summary(self) -> None:
        """Print a session summary to the console."""
        if self._total_frames == 0:
            return
        pct = 100 * self._violation_frames / self._total_frames
        print("\n" + "=" * 50)
        print("PPE COMPLIANCE SESSION SUMMARY")
        print("=" * 50)
        print(f"  Total frames analysed : {self._total_frames:,}")
        print(f"  Violation frames      : {self._violation_frames:,}")
        print(f"  Violation rate        : {pct:.1f}%")
        if self._csv_path:
            print(f"  Log file              : {self._csv_path}")
        print("=" * 50 + "\n")

    def close(self) -> None:
        """Flush and close the log file, then print session summary."""
        self.summary()
        if self._csv_file:
            self._csv_file.close()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _open_log_file(self) -> None:
        """Create the log directory and open a new CSV file for this session."""
        self.log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._csv_path = self.log_dir / f"ppe_log_{timestamp}.csv"

        self._csv_file = open(self._csv_path, "w", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow([
            "timestamp", "status", "missing_ppe",
            "detections", "fps",
        ])
        print(f"[Logger] Logging to: {self._csv_path}")

    def _write_csv(self, result: FrameResult) -> None:
        """Append one row to the CSV log."""
        if not self._csv_writer:
            return
        self._csv_writer.writerow([
            datetime.fromtimestamp(result.timestamp).isoformat(timespec="seconds"),
            result.compliance_status,
            "; ".join(result.missing_ppe) if result.missing_ppe else "",
            len(result.detections),
            f"{result.fps:.1f}",
        ])
        self._csv_file.flush()

    def _maybe_alert(self, result: FrameResult, now: float) -> None:
        """Emit a console / beep alert, respecting the cooldown period."""
        if now - self._last_alert_time < self.alert_cooldown:
            return
        self._last_alert_time = now

        missing = ", ".join(result.missing_ppe) if result.missing_ppe else "Unknown"
        ts = datetime.fromtimestamp(now).strftime("%H:%M:%S")
        print(
            f"{_RED}[{ts}] ⚠  PPE VIOLATION — Missing: {missing}{_RESET}"
        )

        if self.beep_on_violation:
            sys.stdout.write("\a")
            sys.stdout.flush()
