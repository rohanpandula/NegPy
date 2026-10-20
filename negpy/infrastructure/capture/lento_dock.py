"""Lento Dock light + film-transport driver (CP210x, 115200 8N1, CRLF).

The Dock is an RGB enlarger panel with a motorised transport. Light is a
continuous `CONT` exposure: after `CONTDELAY` the panel stays lit (and
`CONTHOLD` stops the firmware timing it out) until `CONT 0`. Colour changes
while lit only need `CONTRGB`, so sliders stay responsive.

Protocol source: Inversa `crates/inversa-app/src/dock.rs` (same author).
"""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Optional

import serial

logger = logging.getLogger(__name__)

VID = 0x10C4
PID = 0xEA60
BAUD = 115200
MIN_TELEMETRY_FW = (1, 0, 171)
# Firmware waits this long after `CONT` before the LED actually lights.
# Kept low because NegPy applies its own settling delay on top.
LIGHT_DELAY_MS = 150
# CONTHOLD has to be refreshed or the firmware drops the panel after ~60 s.
HOLD_REFRESH_S = 45.0


def discover_port() -> str:
    """Best-effort CP210x Dock discovery on macOS."""
    try:
        from serial.tools import list_ports
    except Exception:  # pragma: no cover - pyserial always ships the module
        return ""
    for info in list_ports.comports():
        if info.vid == VID and info.pid == PID:
            return info.device
    # Some adapters expose no USB metadata; fall back to the macOS name.
    for info in list_ports.comports():
        if "usbserial" in info.device.lower():
            return info.device
    return ""


def _version_tuple(raw: str) -> tuple[int, int, int]:
    parts = re.split(r"[.\-+]", raw.strip().lstrip("vV"))
    out = []
    for part in parts[:3]:
        digits = re.match(r"\d+", part)
        out.append(int(digits.group()) if digits else 0)
    return tuple((out + [0, 0, 0])[:3])  # type: ignore[return-value]


class LentoDock:
    """`LightSource`-compatible Dock driver with transport helpers."""

    def __init__(self, port: Optional[str] = None, serial_obj=None, level: int = 100):
        if serial_obj is None:
            port = port or discover_port()
            if not port:
                raise RuntimeError("Lento Dock: auto-discover found no CP210x port")
            serial_obj = serial.Serial(
                port,
                BAUD,
                timeout=0.1,
                write_timeout=3,
                exclusive=True,
            )
        self._serial = serial_obj
        self._port = getattr(serial_obj, "port", port or "")
        self._lock = threading.RLock()
        self._on = False
        self._closed = False
        self._level = max(1, min(100, level))
        self.fw = ""
        self.model = ""
        self._format = "FULL"
        self._pitch = 38.0
        self._frame_index = 0
        self._lit = False
        self._dark = True
        self._readline(3.0)  # boot banner
        try:
            self._serial.reset_input_buffer()
        except Exception:
            pass
        self._serial.write(b"VER\r\n")
        version = self._wait_for(("VER ", "VERSION"), 3.0)
        if not version.startswith(("VER ", "VERSION")):
            raise RuntimeError(f"Lento Dock: unexpected VER reply {version!r}")
        for field in version.split()[1:]:
            key, _, value = field.partition("=")
            if key == "fw":
                self.fw = value
            elif key == "model":
                self.model = value
        # Auto-align and auto-calibration move the carriage mid-exposure; fixed
        # pitch plus the fine nudge buttons keeps a triplet on one frame.
        for setting in ("autoalign 0", "startcal 0"):
            self._serial.write(f"FILMCFG {setting}\r\n".encode())
            self._wait_for(("FILMCFG ",), 1.5)
        self._serial.write(b"CONTHOLD 1\r\n")
        self._wait_for(("OK", "ERR"), 1.0)
        self._serial.write(b"EXPMODE CONT\r\n")
        self._wait_for(("OK", "ERR", "EXPMODE="), 1.5)
        self._serial.write(b"CONT 1 100\r\n")
        self._wait_for(("OK", "ERR"), 1.0)
        self._on = True
        self._lit = True
        self._dark = False
        # CONT 1 makes the Dock nudge the carriage once; let it land before the
        # first channel so frame 1 is not smeared.
        time.sleep(2.5)
        self._wait_ready()
        self._hold_thread = threading.Thread(target=self._hold_loop, name="dock-hold", daemon=True)
        self._hold_thread.start()

    # ----- serial helpers -----

    def _readline(self, timeout: float) -> str:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            raw = self._serial.readline()
            if raw:
                return raw.decode("ascii", "replace").strip()
        return ""

    def _wait_for(self, prefixes: tuple[str, ...], timeout: float) -> str:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            line = self._readline(max(0.01, deadline - time.monotonic()))
            if line.startswith(prefixes):
                return line
            # STATE/SEQSHOT telemetry is asynchronous; ignore it here.
        return ""

    def _request(self, command: str, timeout: float = 3.0) -> str:
        with self._lock:
            if self._closed:
                raise RuntimeError("Lento Dock disconnected")
            try:
                self._serial.reset_input_buffer()
            except Exception:
                pass
            self._serial.write((command + "\r\n").encode("ascii"))
            token = command.split()[0]
            reply = self._wait_for(("OK", "ERR", "BUSY", command, token + "="), timeout)
        if not reply:
            raise RuntimeError(f"Lento Dock timeout: {command}")
        if reply == "ERR" or reply.startswith("ERR "):
            raise RuntimeError(f"Lento Dock rejected {command}")
        return reply

    def _hold_loop(self) -> None:
        while not self._closed:
            time.sleep(HOLD_REFRESH_S)
            if self._closed or not self._on:
                continue
            try:
                self._request("CONTHOLD 1", 1.0)
            except Exception:
                return

    # ----- LightSource -----

    @property
    def port(self) -> str:
        return self._port

    def is_connected(self) -> bool:
        return not self._closed and bool(getattr(self._serial, "is_open", True))

    def set_color(self, r: int = 0, g: int = 0, b: int = 0, w: int = 0) -> None:
        # White wins when the caller supplies it.
        if w:
            r = g = b = w
        duty = [max(0, min(255, int(v))) * 1000 // 255 for v in (r, g, b)]
        with self._lock:
            if not self._on:
                self._request("EXPMODE CONT")
                self._request(f"CONTDELAY {LIGHT_DELAY_MS}")
                self._request("CONTHOLD 1")
                self._on = True
            self._request(f"CONTRGB {duty[0]} {duty[1]} {duty[2]}")
            if not self._lit:
                self._request(f"CONT 1 {self._level}")
                self._lit = True
            self._dark = False

    def off(self) -> None:
        # Keep the CONT program armed: re-sending EXPMODE on every channel makes
        # the Dock shift the carriage ~2.9 mm and blurs a triplet.
        with self._lock:
            if not self._on or self._dark:
                return
            self._dark = True
        try:
            self._request("CONTRGB 0 0 0")
        except Exception:
            logger.debug("Dock off failed", exc_info=True)

    # ----- transport -----

    def _wait_ready(self, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                try:
                    self._serial.reset_input_buffer()
                except Exception:
                    pass
                self._serial.write(b"PING\r\n")
                state = self._wait_for(("STATE",), 1.5)
            if state and (" busy=0" in state or " busy=false" in state):
                return
            time.sleep(0.1)
        raise RuntimeError("Lento Dock transport did not settle")

    def _motion(self, command: str) -> None:
        self.off()
        with self._lock:
            if self._closed:
                raise RuntimeError("Lento Dock disconnected")
            try:
                self._serial.reset_input_buffer()
            except Exception:
                pass
            self._serial.write((command + "\r\n").encode("ascii"))
            reply = self._wait_for(("OK", "ERR", "BUSY", command), 30.0)
        if reply not in ("OK", command):
            raise RuntimeError(f"Lento Dock rejected {command}")
        # The ack precedes the motor start; give the Dock time to raise busy before polling.
        time.sleep(0.2)
        self._wait_ready()

    def insert(self) -> None:
        self._motion("INSERT")
        self._frame_index = 1
        self._pitch = 45.5 if self.model == "120" else 38.0

    def eject(self) -> None:
        self._motion("EJECT")
        self._frame_index = 0

    def stop(self) -> None:
        self._motion("STOP")

    PITCH_MM = {"FULL": 38.0, "HALF": 19.0, "645": 45.5, "6X6": 60.0, "6X7": 70.0, "6X9": 84.0}

    def format(self, value: str) -> None:
        self._request(f"FORMAT {value}")
        if value in self.PITCH_MM:
            self._format = value
            self._pitch = self.PITCH_MM[value]

    def _move_frames(self, frames: int) -> None:
        if not frames:
            return
        self.move_mm(frames * self._pitch)
        self._frame_index = max(0, self._frame_index + frames)

    def advance(self) -> None:
        self._move_frames(1)

    def prev(self) -> None:
        self._move_frames(-1)

    def goto_frame(self, index: int) -> None:
        self._move_frames(int(index) - self._frame_index)

    def position_mm(self) -> float:
        """Carriage offset from the current frame baseline, in millimetres."""
        with self._lock:
            if self._closed:
                return 0.0
            try:
                self._serial.reset_input_buffer()
            except Exception:
                pass
            self._serial.write(b"POS?\r\n")
            line = self._wait_for(("POS ",), 2.0)
        match = re.search(r"mm=(-?[\d.]+)", line)
        return float(match.group(1)) if match else 0.0

    def move_mm(self, delta: float) -> None:
        """Relative carriage move. ``MOVEBL`` takes a distance, not a position."""
        self.off()
        with self._lock:
            if self._closed:
                raise RuntimeError("Lento Dock disconnected")
            try:
                self._serial.reset_input_buffer()
            except Exception:
                pass
            self._serial.write(f"MOVEBL {delta:.2f} 2000\r\n".encode())
            reply = self._wait_for(("OK", "ERR"), 90.0)
        if reply != "OK":
            raise RuntimeError(f"Lento Dock rejected a {delta:.2f} mm move")
        time.sleep(0.2)
        self._wait_ready()

    def nudge_mm(self, delta: float) -> None:
        self.move_mm(delta)

    def frame_position(self) -> tuple[int, int]:
        """Our frame index / total. The Dock resets its counter on every stop."""
        with self._lock:
            if self._closed:
                return -1, 0
            if not self._frame_index:
                try:
                    self._serial.reset_input_buffer()
                    self._serial.write(b"FILMIN\r\n")
                    if "film=YES" in self._wait_for(("FILMIN ",), 1.5):
                        self._frame_index = 1
                except Exception:
                    pass
            if not self._frame_index:
                return -1, 0
        return self._frame_index - 1, self._frame_index

    def get_fw_version(self, timeout: float = 2.0) -> tuple[int, int]:
        """NegPy expects (firmware, hardware). Dock models are millimetres."""
        numeric = "".join(ch if ch.isdigit() or ch == "." else " " for ch in self.fw).split()
        major = int(numeric[0].split(".")[0]) if numeric else 0
        model = int(re.sub(r"\D", "", self.model) or 0)
        return major, model

    def temperature_c(self) -> Optional[float]:
        return None

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.off()
            try:
                self._request("CONT 0", 1.0)
            except Exception:
                pass
            try:
                self._wait_ready(3.0)
            except Exception:
                pass
            self._request("CONTHOLD 0", 1.0)
            self._request("IDLE", 2.0)
        except Exception:
            pass
        self._closed = True
        try:
            self._serial.close()
        except Exception:
            logger.debug("Dock close failed", exc_info=True)
