"""
alert_manager.py
----------------
Handles output alerts when PPE violations are detected.

Capabilities:
  - Audio alarm    : generates a multi-tone klaxon and plays it in a background
                     thread so the video loop is never blocked.
  - Voice callout  : text-to-speech announcement of zone and missing PPE items,
                     e.g. "PPE violation. Zone A. No Hard Hat, No Hi-Vis Vest."
  - Auto-screenshot: saves an annotated violation frame to disk with a
                     timestamp and missing-PPE tag in the filename.

Cross-platform audio strategy (tries in order):
  1. pygame.mixer   — best quality, works on Windows / macOS / Linux
  2. winsound       — Windows built-in (no extra deps)
  3. afplay / aplay — macOS / Linux system commands (fallback)
  4. ASCII BEL      — last resort; always available

Cross-platform TTS strategy (tries in order):
  1. pyttsx3        — cross-platform, no subprocess, preferred
  2. say            — macOS built-in
  3. PowerShell SAPI— Windows built-in (no extra deps)
  4. espeak         — Linux / fallback

Usage
-----
    am = AlertManager(config)
    am.trigger(frame, result, camera_name="Zone A")   # call on VIOLATION frames
    am.close()                                         # call on shutdown
"""

from __future__ import annotations

import io
import os
import platform
import struct
import subprocess
import sys
import tempfile
import threading
import time
import wave
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np

from ppe_detector import FrameResult


# ---------------------------------------------------------------------------
# Tone generation
# ---------------------------------------------------------------------------

def _generate_alarm_wav(
    frequencies: List[int] = (880, 660, 880, 660),
    duration_each: float = 0.18,
    pause: float = 0.06,
    sample_rate: int = 44100,
    amplitude: float = 0.6,
) -> bytes:
    """
    Generate a WAV file (bytes) containing a repeating alarm tone.

    Each frequency is played for `duration_each` seconds with a short
    silence between tones.
    """
    frames: List[np.ndarray] = []
    silence = np.zeros(int(sample_rate * pause), dtype=np.float32)

    for freq in frequencies:
        t = np.linspace(
            0, duration_each,
            int(sample_rate * duration_each), endpoint=False, dtype=np.float32
        )
        tone = amplitude * np.sin(2 * np.pi * freq * t).astype(np.float32)
        # Soft fade-in / fade-out to avoid clicks
        fade = int(sample_rate * 0.01)
        if len(tone) > 2 * fade:
            tone[:fade] *= np.linspace(0, 1, fade)
            tone[-fade:] *= np.linspace(1, 0, fade)
        frames.append(tone)
        frames.append(silence)

    audio = np.concatenate(frames)
    pcm = (audio * 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Audio backend
# ---------------------------------------------------------------------------

class _AudioBackend:
    """Selects and caches the best available audio playback method."""

    def __init__(self) -> None:
        self._backend: Optional[str] = None
        self._pygame_init = False
        self._tmp_wav: Optional[str] = None
        self._wav_bytes: bytes = _generate_alarm_wav()
        self._detect()

    def _detect(self) -> None:
        # 1 — pygame
        try:
            import pygame  # noqa: F401
            self._backend = "pygame"
            return
        except ImportError:
            pass
        # 2 — winsound (Windows)
        if platform.system() == "Windows":
            try:
                import winsound  # noqa: F401
                self._backend = "winsound"
                return
            except ImportError:
                pass
        # 3 — afplay (macOS) / aplay (Linux)
        if platform.system() == "Darwin":
            self._backend = "afplay"
        elif platform.system() == "Linux":
            self._backend = "aplay"
        else:
            self._backend = "bel"

    def play(self) -> None:
        """Play the alarm (non-blocking — fires in a daemon thread)."""
        t = threading.Thread(target=self._play_sync, daemon=True)
        t.start()

    def _play_sync(self) -> None:
        try:
            if self._backend == "pygame":
                self._play_pygame()
            elif self._backend == "winsound":
                self._play_winsound()
            elif self._backend in ("afplay", "aplay"):
                self._play_cmd()
            else:
                sys.stdout.write("\a\a")
                sys.stdout.flush()
        except Exception as exc:
            # Never crash the main thread over an audio issue
            print(f"[AlertManager] Audio error ({self._backend}): {exc}")

    def _play_pygame(self) -> None:
        import pygame

        if not self._pygame_init:
            pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
            self._pygame_init = True

        sound = pygame.mixer.Sound(buffer=self._wav_bytes)
        sound.play()
        # Wait for it to finish so the thread exits cleanly
        while pygame.mixer.get_busy():
            time.sleep(0.01)

    def _play_winsound(self) -> None:
        import winsound

        tmp = self._get_tmp_wav()
        winsound.PlaySound(tmp, winsound.SND_FILENAME | winsound.SND_ASYNC)

    def _play_cmd(self) -> None:
        tmp = self._get_tmp_wav()
        cmd = ["afplay", tmp] if self._backend == "afplay" else ["aplay", "-q", tmp]
        subprocess.run(cmd, check=False, timeout=5,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _get_tmp_wav(self) -> str:
        """Write WAV bytes to a temp file once and reuse."""
        if self._tmp_wav and os.path.exists(self._tmp_wav):
            return self._tmp_wav
        fd, path = tempfile.mkstemp(suffix=".wav")
        with os.fdopen(fd, "wb") as f:
            f.write(self._wav_bytes)
        self._tmp_wav = path
        return path

    def close(self) -> None:
        if self._pygame_init:
            try:
                import pygame
                pygame.mixer.quit()
            except Exception:
                pass
        if self._tmp_wav and os.path.exists(self._tmp_wav):
            try:
                os.unlink(self._tmp_wav)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# TTS backend
# ---------------------------------------------------------------------------

class _TTSBackend:
    """
    Cross-platform text-to-speech for field voice announcements.

    Detection order:
        1. pyttsx3         — pure Python, cross-platform, no subprocess
        2. say             — macOS built-in
        3. PowerShell SAPI — Windows built-in
        4. espeak          — Linux / fallback
        5. (silent)        — if nothing available, announcement is skipped
    """

    def __init__(self) -> None:
        self._engine: Optional[str] = None
        self._pyttsx3_engine = None
        self._lock = threading.Lock()
        self._detect()

    def _detect(self) -> None:
        # 1 — pyttsx3
        try:
            import pyttsx3  # noqa: F401
            self._engine = "pyttsx3"
            return
        except ImportError:
            pass
        # 2 — macOS say
        if platform.system() == "Darwin":
            if subprocess.run(["which", "say"], capture_output=True).returncode == 0:
                self._engine = "say"
                return
        # 3 — Windows SAPI via PowerShell
        if platform.system() == "Windows":
            self._engine = "sapi"
            return
        # 4 — espeak (Linux / fallback)
        if subprocess.run(
            ["which", "espeak"], capture_output=True
        ).returncode == 0:
            self._engine = "espeak"
            return
        # 5 — silent
        self._engine = None

    def announce(self, text: str) -> None:
        """Speak `text` in a daemon thread (non-blocking)."""
        if not self._engine:
            return
        t = threading.Thread(target=self._speak_sync, args=(text,), daemon=True)
        t.start()

    def _speak_sync(self, text: str) -> None:
        try:
            with self._lock:   # serialise speech so messages don't overlap
                if self._engine == "pyttsx3":
                    self._speak_pyttsx3(text)
                elif self._engine == "say":
                    subprocess.run(["say", "-r", "175", text],
                                   check=False, timeout=10,
                                   stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL)
                elif self._engine == "sapi":
                    self._speak_sapi(text)
                elif self._engine == "espeak":
                    subprocess.run(["espeak", "-s", "160", "-v", "en", text],
                                   check=False, timeout=10,
                                   stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL)
        except Exception as exc:
            print(f"[AlertManager] TTS error ({self._engine}): {exc}")

    def _speak_pyttsx3(self, text: str) -> None:
        import pyttsx3

        # Re-use the engine (init is expensive) but serialise via the lock
        if self._pyttsx3_engine is None:
            self._pyttsx3_engine = pyttsx3.init()
            self._pyttsx3_engine.setProperty("rate", 175)
            self._pyttsx3_engine.setProperty("volume", 1.0)
        eng = self._pyttsx3_engine
        eng.say(text)
        eng.runAndWait()

    @staticmethod
    def _speak_sapi(text: str) -> None:
        # Escape single quotes for PowerShell string
        safe = text.replace("'", " ")
        script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.Rate = 2; "
            f"$s.Speak('{safe}');"
        )
        subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            check=False, timeout=15,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )


# ---------------------------------------------------------------------------
# AlertManager
# ---------------------------------------------------------------------------

class AlertManager:
    """
    Unified PPE violation alert manager.

    Parameters
    ----------
    screenshot_dir : str
        Folder where violation screenshots are saved.
    audio_enabled : bool
        Play klaxon alarm on violation.
    voice_enabled : bool
        Announce zone and missing PPE via text-to-speech.
    screenshot_enabled : bool
        Auto-save annotated frame on violation.
    cooldown : float
        Minimum seconds between alerts for the same stream.
    """

    def __init__(
        self,
        screenshot_dir: str = "violations",
        audio_enabled: bool = True,
        voice_enabled: bool = True,
        screenshot_enabled: bool = True,
        cooldown: float = 5.0,
    ) -> None:
        self.screenshot_dir = Path(screenshot_dir)
        self.audio_enabled = audio_enabled
        self.voice_enabled = voice_enabled
        self.screenshot_enabled = screenshot_enabled
        self.cooldown = cooldown

        self._last_alert: float = 0.0
        self._total_alerts: int = 0
        self._audio = _AudioBackend() if audio_enabled else None
        self._tts = _TTSBackend() if voice_enabled else None

        if screenshot_enabled:
            self.screenshot_dir.mkdir(parents=True, exist_ok=True)

        if audio_enabled:
            print(f"[AlertManager] Audio backend : {self._audio._backend}")
        if voice_enabled:
            engine = self._tts._engine if self._tts else "none"
            print(f"[AlertManager] TTS backend   : {engine}")
        if screenshot_enabled:
            print(f"[AlertManager] Screenshots  → {self.screenshot_dir.resolve()}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def trigger(
        self,
        frame,
        result: FrameResult,
        camera_name: str = "Unknown Zone",
    ) -> bool:
        """
        Evaluate a FrameResult and fire alerts if it is a VIOLATION.

        Parameters
        ----------
        frame : np.ndarray
            Annotated BGR frame (will be saved as screenshot if enabled).
        result : FrameResult
            Detection result for this frame.
        camera_name : str
            Human-readable camera / zone label used in voice callout.

        Returns
        -------
        bool
            True if an alert was fired, False if suppressed by cooldown.
        """
        if result.compliance_status != "VIOLATION":
            return False

        now = time.time()
        if now - self._last_alert < self.cooldown:
            return False

        self._last_alert = now
        self._total_alerts += 1

        # 1. Klaxon beep (immediate)
        if self.audio_enabled and self._audio:
            self._audio.play()

        # 2. Voice callout (fires ~1 s after beep so they don't overlap)
        if self.voice_enabled and self._tts:
            missing = result.missing_ppe or []
            self._announce_violation(camera_name, missing)

        # 3. Screenshot
        if self.screenshot_enabled:
            self._save_screenshot(frame, result)

        return True

    def close(self) -> None:
        """Release audio resources and print alert summary."""
        print(f"[AlertManager] Session alerts fired: {self._total_alerts}")
        if self._audio:
            self._audio.close()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _announce_violation(self, camera_name: str, missing: List[str]) -> None:
        """
        Build and dispatch the TTS voice callout.

        Fires in a background thread after a short delay so it plays after
        the klaxon beep rather than simultaneously.

        Example output:
            "PPE violation. Zone A. No Hard Hat, No Hi-Vis Vest."
        """
        if not self._tts:
            return

        if missing:
            items_str = ", ".join(f"No {item}" for item in missing)
        else:
            items_str = "PPE item missing"

        text = f"PPE violation. {camera_name}. {items_str}."

        def _delayed_speak() -> None:
            time.sleep(1.0)   # let the klaxon finish first
            self._tts.announce(text)  # type: ignore[union-attr]

        threading.Thread(target=_delayed_speak, daemon=True).start()

    def _save_screenshot(self, frame, result: FrameResult) -> None:
        """Save annotated violation frame to disk."""
        import cv2

        ts = datetime.fromtimestamp(result.timestamp).strftime("%Y%m%d_%H%M%S")
        # Build a safe filename tag from missing PPE list
        missing_tag = "_".join(
            item.replace(" ", "").replace("/", "-")
            for item in result.missing_ppe
        ) if result.missing_ppe else "UNKNOWN"

        filename = self.screenshot_dir / f"violation_{ts}_{missing_tag}.jpg"
        ok = cv2.imwrite(str(filename), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if ok:
            print(f"[AlertManager] 📸  Saved: {filename.name}")
        else:
            print(f"[AlertManager] WARNING: Could not save screenshot to {filename}")
