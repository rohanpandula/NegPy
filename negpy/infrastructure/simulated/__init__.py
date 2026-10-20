"""Stand-ins for the camera, the Scanlight and film scanners; `make run-sim` sets the flag.

Each replaces only the lowest layer, so the real drivers, workers and panels run on top of it.
"""

import os


def enabled() -> bool:
    return os.environ.get("NEGPY_SIMULATE_HARDWARE") == "1"


def dock_port() -> str:
    """`NEGPY_DOCK_PORT` forces a real Dock even with the simulated camera."""
    return os.environ.get("NEGPY_DOCK_PORT", "")
