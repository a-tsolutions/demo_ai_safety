"""
bluetooth_scanner.py
--------------------
Cross-platform Bluetooth camera discovery for the PPE AI Detection Platform.

Detects nearby Bluetooth cameras (GoPro, Insta360, DJI, Reolink, and generic
action cam patterns) and returns stream URL guesses for direct use in
multi_camera.py.

Backend detection order:
  1. PyBluez  (pip install PyBluez)  — most complete, works on all platforms
  2. bluetoothctl                    — Linux system command
  3. system_profiler                 — macOS system command
  4. PowerShell Get-PnpDevice        — Windows fallback
  5. Silent / not available          — returns empty results with a warning

Usage
-----
  python bluetooth_scanner.py

  # Or import:
  from bluetooth_scanner import scan_cameras, print_scan_results

  cameras = scan_cameras(timeout=8)
  for cam in cameras:
      print(cam.name, cam.address, cam.stream_url)
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import List, Optional


# ═══════════════════════════════════════════════════════════════════════════════
# Known camera patterns
# ═══════════════════════════════════════════════════════════════════════════════

# Maps device-name prefix/pattern → (stream_url_template, notes)
# {addr} is replaced with the IP if guessable, otherwise left blank.
_KNOWN_CAMERAS: List[tuple] = [
    # (regex_pattern, stream_url, brand_name, notes)
    (r"(?i)gopro",       "http://10.5.5.9:8080/video.mjpeg",      "GoPro",
     "Connect GoPro Wi-Fi first, then use this MJPEG stream URL."),
    (r"(?i)insta\s?360", "http://192.168.42.1:80/video.mjpeg",    "Insta360",
     "Enable Wi-Fi on Insta360, connect to its hotspot, then stream."),
    (r"(?i)dji",         "http://192.168.2.1/mjpeg",              "DJI",
     "Enable DJI Wi-Fi, connect to its AP, then use this URL."),
    (r"(?i)reolink",     "rtsp://admin:@192.168.1.100:554/h264Preview_01_main",
     "Reolink", "Check Reolink app for actual IP and credentials."),
    (r"(?i)axis",        "rtsp://root:pass@<IP>/axis-media/media.amp",
     "Axis",    "Replace <IP> with actual camera IP."),
    (r"(?i)hikvision|(?i)hikam",
     "rtsp://admin:12345@<IP>:554/Streaming/Channels/101",
     "Hikvision", "Replace <IP> and credentials."),
    (r"(?i)dahua",       "rtsp://admin:admin@<IP>:554/cam/realmonitor?channel=1&subtype=0",
     "Dahua",   "Replace <IP> and credentials."),
    (r"(?i)arlo",        "",
     "Arlo",    "Arlo uses cloud streaming — use the Arlo API instead of RTSP."),
    (r"(?i)blink",       "",
     "Blink",   "Blink uses cloud streaming — direct RTSP is not available."),
    # Generic action cam patterns
    (r"(?i)(action\s?cam|sport\s?cam|dashcam|ip\s?cam|wifi\s?cam)",
     "http://<IP>:8080/video.mjpeg",
     "Generic", "Check camera app or manual for Wi-Fi IP and stream URL."),
]


# ═══════════════════════════════════════════════════════════════════════════════
# Result dataclass
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class BluetoothCamera:
    """A discovered Bluetooth camera device."""
    name: str
    address: str                          # MAC address string
    brand: str = "Unknown"
    stream_url: str = ""                  # Best-guess MJPEG/RTSP stream URL
    notes: str = ""
    rssi: Optional[int] = None            # Signal strength (dBm), if available
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def short_addr(self) -> str:
        return self.address[-8:] if self.address else "unknown"


# ═══════════════════════════════════════════════════════════════════════════════
# Pattern matching helper
# ═══════════════════════════════════════════════════════════════════════════════

def _classify_device(name: str, address: str) -> tuple[str, str, str]:
    """
    Classify a device by name, returning (brand, stream_url, notes).
    Returns ('', '', '') if no camera pattern matches.
    """
    for pattern, url, brand, notes in _KNOWN_CAMERAS:
        if re.search(pattern, name):
            return brand, url, notes
    return "", "", ""


def _is_camera_device(name: str) -> bool:
    """Quick check: does this device name match any known camera pattern?"""
    brand, _, _ = _classify_device(name, "")
    return bool(brand)


# ═══════════════════════════════════════════════════════════════════════════════
# Backend: PyBluez
# ═══════════════════════════════════════════════════════════════════════════════

def _scan_pybluez(timeout: int = 8) -> List[BluetoothCamera]:
    """Use PyBluez for device discovery (most reliable cross-platform backend)."""
    try:
        import bluetooth  # type: ignore
    except ImportError:
        return []

    print("[BT Scanner] Using PyBluez backend…")
    results: List[BluetoothCamera] = []

    try:
        devices = bluetooth.discover_devices(
            duration=timeout,
            lookup_names=True,
            lookup_class=False,
            flush_cache=True,
        )
        for addr, name in devices:
            brand, url, notes = _classify_device(name or "", addr)
            if brand:
                results.append(BluetoothCamera(
                    name=name or f"BT Device {addr[-8:]}",
                    address=addr,
                    brand=brand,
                    stream_url=url,
                    notes=notes,
                ))
    except Exception as exc:
        print(f"[BT Scanner] PyBluez error: {exc}")

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Backend: bluetoothctl (Linux)
# ═══════════════════════════════════════════════════════════════════════════════

def _scan_bluetoothctl(timeout: int = 8) -> List[BluetoothCamera]:
    """Use bluetoothctl (Linux) for device discovery."""
    if sys.platform != "linux":
        return []

    try:
        subprocess.run(["which", "bluetoothctl"], check=True,
                       capture_output=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []

    print("[BT Scanner] Using bluetoothctl backend (Linux)…")
    results: List[BluetoothCamera] = []

    try:
        # Start a scan in the background
        proc = subprocess.Popen(
            ["bluetoothctl", "scan", "on"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        time.sleep(timeout)
        proc.terminate()

        # Collect devices
        out = subprocess.check_output(
            ["bluetoothctl", "devices"],
            timeout=5, text=True,
        )
        # Format:  Device AA:BB:CC:DD:EE:FF Device Name
        for line in out.splitlines():
            m = re.match(r"Device\s+([0-9A-Fa-f:]{17})\s+(.+)", line.strip())
            if m:
                addr, name = m.group(1), m.group(2).strip()
                brand, url, notes = _classify_device(name, addr)
                if brand:
                    results.append(BluetoothCamera(
                        name=name, address=addr,
                        brand=brand, stream_url=url, notes=notes,
                    ))
    except Exception as exc:
        print(f"[BT Scanner] bluetoothctl error: {exc}")

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Backend: system_profiler (macOS)
# ═══════════════════════════════════════════════════════════════════════════════

def _scan_system_profiler(timeout: int = 8) -> List[BluetoothCamera]:
    """Use system_profiler on macOS to list previously-paired BT devices."""
    if sys.platform != "darwin":
        return []

    print("[BT Scanner] Using system_profiler backend (macOS)…")
    results: List[BluetoothCamera] = []

    try:
        out = subprocess.check_output(
            ["system_profiler", "SPBluetoothDataType"],
            timeout=timeout + 2, text=True,
        )

        # Parse blocks:
        #   DeviceName:
        #     Address: AA-BB-CC-DD-EE-FF
        #     ...
        current_name: Optional[str] = None
        for line in out.splitlines():
            line = line.strip()
            # Detect a device name header (2-space indent + colon)
            if re.match(r"^[A-Za-z0-9].*:$", line) and not line.startswith(" "):
                current_name = line.rstrip(":").strip()
            elif current_name and line.startswith("Address:"):
                addr = line.split(":", 1)[1].strip().replace("-", ":")
                brand, url, notes = _classify_device(current_name, addr)
                if brand:
                    results.append(BluetoothCamera(
                        name=current_name, address=addr,
                        brand=brand, stream_url=url, notes=notes,
                    ))
                current_name = None

    except Exception as exc:
        print(f"[BT Scanner] system_profiler error: {exc}")

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Backend: PowerShell (Windows)
# ═══════════════════════════════════════════════════════════════════════════════

def _scan_powershell(timeout: int = 8) -> List[BluetoothCamera]:
    """Use PowerShell Get-PnpDevice on Windows to list Bluetooth devices."""
    if sys.platform != "win32":
        return []

    print("[BT Scanner] Using PowerShell backend (Windows)…")
    results: List[BluetoothCamera] = []

    ps_cmd = (
        "Get-PnpDevice -Class Bluetooth | "
        "Where-Object { $_.Status -eq 'OK' } | "
        "Select-Object FriendlyName, InstanceId | "
        "Format-List"
    )
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            timeout=timeout + 5, text=True, errors="replace",
        )

        name: Optional[str] = None
        addr: Optional[str] = None
        for line in out.splitlines():
            line = line.strip()
            if line.startswith("FriendlyName"):
                name = line.split(":", 1)[1].strip()
            elif line.startswith("InstanceId"):
                raw_id = line.split(":", 1)[1].strip()
                # InstanceId contains the MAC: BTHENUM\Dev_AABBCCDDEEFF
                m = re.search(r"Dev_([0-9A-Fa-f]{12})", raw_id)
                if m:
                    hex_mac = m.group(1)
                    addr = ":".join(hex_mac[i:i+2] for i in range(0, 12, 2))

                if name and addr:
                    brand, url, notes = _classify_device(name, addr)
                    if brand:
                        results.append(BluetoothCamera(
                            name=name, address=addr,
                            brand=brand, stream_url=url, notes=notes,
                        ))
                name = addr = None

    except Exception as exc:
        print(f"[BT Scanner] PowerShell error: {exc}")

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Public API
# ═══════════════════════════════════════════════════════════════════════════════

def scan_cameras(timeout: int = 8, all_devices: bool = False) -> List[BluetoothCamera]:
    """
    Discover Bluetooth cameras using the best available backend.

    Parameters
    ----------
    timeout : int
        Scan duration in seconds (default 8).
    all_devices : bool
        If True, return ALL Bluetooth devices, not just recognised cameras.
        Useful for debugging / finding unlisted models.

    Returns
    -------
    list[BluetoothCamera]
        Discovered camera devices with guessed stream URLs.
        Empty list if no cameras found or Bluetooth not available.
    """
    backends = [
        _scan_pybluez,
        _scan_bluetoothctl,
        _scan_system_profiler,
        _scan_powershell,
    ]

    for backend in backends:
        results = backend(timeout=timeout)
        if results is not None and len(results) >= 0:
            # First backend that didn't raise an exception wins
            # (even empty results are valid — no devices nearby)
            if results or _backend_available(backend):
                return results

    print(
        "[BT Scanner] ⚠️  No Bluetooth backend available.\n"
        "  Install PyBluez:  pip install PyBluez\n"
        "  Or pair the camera via OS settings first, then re-run."
    )
    return []


def _backend_available(backend_fn) -> bool:
    """Check if a given backend is actually available on this platform."""
    name = backend_fn.__name__
    if name == "_scan_pybluez":
        try:
            import bluetooth  # noqa: F401
            return True
        except ImportError:
            return False
    elif name == "_scan_bluetoothctl":
        try:
            subprocess.run(["which", "bluetoothctl"], check=True, capture_output=True)
            return True
        except Exception:
            return False
    elif name == "_scan_system_profiler":
        return sys.platform == "darwin"
    elif name == "_scan_powershell":
        return sys.platform == "win32"
    return False


def print_scan_results(cameras: List[BluetoothCamera]) -> None:
    """Pretty-print scan results to stdout."""
    if not cameras:
        print("[BT Scanner] No Bluetooth cameras found nearby.")
        print("  Tips:")
        print("  • Make sure the camera is in pairing / advertising mode.")
        print("  • Ensure Bluetooth is enabled on this computer.")
        print("  • Move the camera within 5 m of this machine.")
        return

    print(f"\n[BT Scanner] Found {len(cameras)} camera(s):\n")
    print(f"  {'#':<4} {'Brand':<12} {'Name':<22} {'Address':<19} {'Stream URL'}")
    print("  " + "─" * 90)
    for i, cam in enumerate(cameras, 1):
        url = cam.stream_url or "(see notes)"
        print(f"  {i:<4} {cam.brand:<12} {cam.name:<22} {cam.address:<19} {url}")
        if cam.notes:
            print(f"       ↳ {cam.notes}")
    print()

    print("  To use in multi_camera.py:")
    for i, cam in enumerate(cameras, 1):
        if cam.stream_url:
            zone = chr(ord('a') + (i - 1))
            print(f'    --cameras "{cam.stream_url},Zone {cam.brand} {i}"')
    print()


def get_stream_url_for_device(name: str, address: str = "") -> Optional[str]:
    """
    Return a guessed MJPEG/RTSP stream URL for a device name.

    Parameters
    ----------
    name : str
        Bluetooth device name.
    address : str, optional
        MAC address (unused in URL guess but kept for future use).

    Returns
    -------
    str or None
        Best-guess stream URL, or None if device is not a known camera.
    """
    brand, url, _ = _classify_device(name, address)
    return url if brand else None


# ═══════════════════════════════════════════════════════════════════════════════
# CLI entry point
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="PPE AI — Bluetooth Camera Scanner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
  python bluetooth_scanner.py
  python bluetooth_scanner.py --timeout 12
  python bluetooth_scanner.py --all          # list all BT devices, not just cameras
""",
    )
    parser.add_argument(
        "--timeout", type=int, default=8,
        help="Scan duration in seconds (default 8).",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="List ALL nearby Bluetooth devices, not just recognised cameras.",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  PPE AI  —  Bluetooth Camera Scanner")
    print("=" * 60)
    print(f"  Scanning for {args.timeout} s…  (keep camera in pairing mode)\n")

    cameras = scan_cameras(timeout=args.timeout, all_devices=args.all)
    print_scan_results(cameras)

    if cameras:
        print("  Next step: connect the camera to this computer's Wi-Fi")
        print("  hotspot (or the camera's own AP), then run:")
        print()
        print("    python multi_camera.py \\")
        for i, cam in enumerate(cameras):
            if cam.stream_url:
                comma = " \\" if i < len(cameras) - 1 else ""
                print(f'      --cameras "{cam.stream_url},{cam.brand} Zone"{comma}')
        print()


if __name__ == "__main__":
    main()
