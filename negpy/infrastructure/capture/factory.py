"""Pick the attached light-source driver.

Port is optional: an empty value auto-discovers. CP210x serial ports are Lento
Dock transports; the Pico CDC port is a Scanlight. Nothing else is supported.
"""

from __future__ import annotations

import os
from typing import Optional

from negpy.infrastructure import simulated
from negpy.infrastructure.capture.lento_transport import VID, PID, LentoDock, discover_port as discover_dock
from negpy.infrastructure.capture.scanlight import Scanlight, discover_port as discover_scanlight


def _looks_like_dock(port: str) -> bool:
    try:
        from serial.tools import list_ports
    except Exception:
        return False
    for info in list_ports.comports():
        if info.device != port:
            continue
        if info.vid == VID and info.pid == PID:
            return True
        return "usbserial" in port.lower()
    return "usbserial" in port.lower()


def discover_light() -> str:
    return discover_dock() or discover_scanlight()


def open_light(port: Optional[str] = None):
    """Open the attached light source: upstream `lights.open_light` by default, or the legacy
    `lento_transport` driver only when explicitly requested via `NEGPY_DOCK_DRIVER=legacy`."""
    driver = os.environ.get("NEGPY_DOCK_DRIVER", "").lower()
    if driver not in ("legacy", "transport"):
        from negpy.infrastructure.capture import lights

        return lights.open_light(port or simulated.dock_port() or None)
    forced = simulated.dock_port() or port
    if simulated.enabled() and not forced:
        return Scanlight(None)
    port = forced or discover_light()
    if not port:
        raise RuntimeError("No serial ports: attach a Scanlight or Lento Dock")
    if _looks_like_dock(port):
        return LentoDock(port)
    return Scanlight(port)
