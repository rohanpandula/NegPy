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
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional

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
EVENT_POLL_S = 0.4


@dataclass(frozen=True)
class DockEvent:
    """One unsolicited Dock line, already classified.

    The serial reader owns sequencing; consumers only see named kinds so a new
    firmware line cannot break the transport parser.
    """

    kind: str
    raw: str
    fields: dict[str, str] = field(default_factory=dict)


def parse_event(line: str) -> Optional[DockEvent]:
    """Classify an asynchronous Dock line, or return None for a command reply."""
    if not line:
        return None
    head, _, tail = line.partition(" ")
    if "=" in head:
        head, _, inline = head.partition("=")
        tail = f"{inline} {tail}".strip()
    head = head.upper()
    fields = {}
    for item in tail.split():
        key, sep, value = item.partition("=")
        if sep:
            fields[key.lower()] = value
    if head == "PAUSE":
        value = fields.get("value") or (tail.split() or [""])[0].removeprefix("value=")
        return DockEvent("pause", line, {"value": value})
    if head in ("BORDER", "FILMBORDER"):
        return DockEvent("border", line, fields)
    if head == "ROLLEND" or head in ("END", "ROLL_END_FLAG"):
        return DockEvent("roll_end", line, fields)
    if head in ("SCANACK", "SCAN_ACK"):
        return DockEvent("scan", line, fields)
    if head in ("SCANSTOP", "SCAN_STOP"):
        return DockEvent("scan_stop", line, fields)
    if head == "SEQSHOT":
        channel = (fields.get("channel") or (tail.split() or [""])[0]).upper()
        return DockEvent("seq_shot", line, {"channel": channel})
    if head in ("WINCLEAR", "WINDONE"):
        return DockEvent("window_cleared", line, fields)
    return None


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
        self.state: dict[str, str] = {}
        self._event_cb: Optional[Callable[[DockEvent], None]] = None
        self._events: deque[DockEvent] = deque(maxlen=64)
        self._events_lock = threading.Lock()
        self._replies: list[str] = []
        self._replies_lock = threading.Lock()
        self._event_thread: Optional[threading.Thread] = None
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
        for item in version.split()[1:]:
            key, _, value = item.partition("=")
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
        self._event_thread = threading.Thread(target=self._event_loop, name="dock-events", daemon=True)
        self._event_thread.start()

    # ----- serial helpers -----

    def _drain_input(self) -> None:
        """Dispatch anything already buffered before resetting, so events survive commands."""
        try:
            while getattr(self._serial, "in_waiting", 0):
                if not self._readline(0.02):
                    break
        except Exception:
            pass
        try:
            self._serial.reset_input_buffer()
        except Exception:
            pass
        with self._replies_lock:
            self._replies.clear()

    def _readline(self, timeout: float) -> str:
        deadline = time.monotonic() + timeout
        # A stale busy=0 from the previous move makes this return before the new move
        # even starts, so a SCAN issued afterwards is swallowed. Require seeing busy.
        started = time.monotonic()
        saw_busy = False
        while time.monotonic() < deadline:
            # pyserial's readline() blocks forever when the port timeout is None; the
            # deadline above then never runs, and the event poller holds _lock until
            # the next unsolicited line — starving every command.
            self._serial.timeout = max(0.02, deadline - time.monotonic())
            raw = self._serial.readline()
            if raw:
                line = raw.decode("ascii", "replace").strip()
                self._dispatch(line)
                return line
        return ""

    def set_event_callback(self, callback: Optional[Callable[[DockEvent], None]]) -> None:
        """Receive unsolicited events (borders, buttons, roll end, SEQ shots)."""
        self._event_cb = callback

    def _dispatch(self, line: str) -> None:
        if line.startswith("STATE"):
            self.state = {}
            for item in line.split()[1:]:
                key, sep, value = item.partition("=")
                if sep:
                    self.state[key.lower()] = value
            with self._replies_lock:
                self._replies.append(line)
            return
        event = parse_event(line)
        if event is None:
            with self._replies_lock:
                self._replies.append(line)
            return
        with self._events_lock:
            self._events.append(event)
        callback = self._event_cb
        if callback is None:
            return
        try:
            callback(event)
        except Exception:
            logger.debug("Dock event callback failed", exc_info=True)

    def _event_loop(self) -> None:
        """Poll `PING` so firmware events reach the host even between commands."""
        misses = 0
        warned = False
        while not self._closed:
            time.sleep(EVENT_POLL_S)
            if self._closed:
                return
            with self._lock:
                if self._closed:
                    return
                try:
                    self._serial.write(b"PING\r\n")
                    deadline = time.monotonic() + 1.0
                    while time.monotonic() < deadline:
                        if not self._readline(max(0.01, deadline - time.monotonic())):
                            break
                except Exception:
                    misses += 1
                    logger.debug("Dock event poll failed", exc_info=True)
                    if misses >= 5 and not warned and self._event_cb is not None:
                        warned = True
                        try:
                            self._event_cb(DockEvent("reader_stalled", "dock event reader stalled"))
                        except Exception:
                            pass
                    time.sleep(1.0)
                else:
                    misses = 0

    def _take_reply(self, prefixes: tuple[str, ...]) -> str:
        with self._replies_lock:
            for index, line in enumerate(self._replies):
                if line.startswith(prefixes):
                    return self._replies.pop(index)
        return ""

    def _wait_for(self, prefixes: tuple[str, ...], timeout: float) -> str:
        deadline = time.monotonic() + timeout
        # A stale busy=0 from the previous move makes this return before the new move
        # even starts, so a SCAN issued afterwards is swallowed. Require seeing busy.
        started = time.monotonic()
        saw_busy = False
        while time.monotonic() < deadline:
            line = self._take_reply(prefixes)
            if line:
                return line
            # The event thread may read the reply before us and queue it above.
            self._readline(max(0.01, deadline - time.monotonic()))
        return self._take_reply(prefixes)

    def _request(self, command: str, timeout: float = 3.0, retries: int = 0) -> str:
        for attempt in range(retries + 1):
            with self._lock:
                if self._closed:
                    raise RuntimeError("Lento Dock disconnected")
                self._drain_input()
                self._serial.write((command + "\r\n").encode("ascii"))
                token = command.split()[0].rstrip("?")
                reply = self._wait_for(("OK", "ERR", "BUSY", command, token + "=", token + " ", token), timeout)
            if reply.startswith("BUSY") and attempt < retries:
                time.sleep(2.0)
                continue
            break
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

    def _wait_ready(self, timeout: float = 60.0) -> None:
        # A full insert or eject traverses the whole carriage, which easily exceeds ten
        # seconds at the positional speeds. Polling well past that avoids reporting a
        # perfectly good load as failed.
        deadline = time.monotonic() + timeout
        # A stale busy=0 from the previous move makes this return before the new move
        # even starts, so a SCAN issued afterwards is swallowed. Require seeing busy.
        started = time.monotonic()
        saw_busy = False
        while time.monotonic() < deadline:
            # The reader thread files STATE into ``self.state``. Reading the queue here
            # raced it and often never saw the reply, so a completed move blocked for
            # the whole timeout.
            with self._lock:
                self._serial.write(b"PING\r\n")
            time.sleep(0.15)
            if self.state.get("busy") in ("1", "true"):
                saw_busy = True
            elif self.state.get("busy") in ("0", "false"):
                if saw_busy or time.monotonic() - started > 0.6:
                    return
            # Test doubles and fully synchronous transports deliver the reply on the
            # event queue rather than through the reader's state cache.
            with self._lock:
                reply = self._wait_for(("STATE",), 0.25)
            if reply and (" busy=0" in reply or " busy=false" in reply):
                return
        with self._lock:
            self._drain_input()
            self._serial.write(b"MOTORSTOP\r\n")
            self._wait_for(("OK", "STATE"), 1.5)
        raise RuntimeError("Lento Dock transport did not settle")

    def _motion(self, command: str, timeout: float = 10.0) -> None:
        self.off()
        with self._lock:
            if self._closed:
                raise RuntimeError("Lento Dock disconnected")
            self._drain_input()
            self._serial.write((command + "\r\n").encode("ascii"))
            reply = self._wait_for(("OK", "ERR", "BUSY", command), 30.0)
        if reply not in ("OK", command):
            raise RuntimeError(f"Lento Dock rejected {command}")
        # The ack precedes the motor start; give the Dock time to raise busy before polling.
        time.sleep(0.2)
        self._wait_ready(timeout)

    def insert(self) -> None:
        self._motion("INSERT", 45.0)
        self._frame_index = 1
        self._pitch = 45.5 if self.model == "120" else 38.0

    def eject(self) -> None:
        self._motion("EJECT", 45.0)
        self._frame_index = 0

    def stop(self) -> None:
        self._motion("STOP", 5.0)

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

    @property
    def pitch_mm(self) -> float:
        return self._pitch

    def position_mm(self) -> float:
        """Carriage offset from the current frame baseline, in millimetres."""
        with self._lock:
            if self._closed:
                return 0.0
            self._drain_input()
            self._serial.write(b"POS?\r\n")
            line = self._wait_for(("POS ",), 2.0)
        match = re.search(r"mm=(-?[\d.]+)", line)
        return float(match.group(1)) if match else 0.0

    def move_mm(self, delta: float) -> None:
        """Relative carriage move. ``MOVEBL`` takes a distance, not a position."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Lento Dock disconnected")
            self._drain_input()
            self._serial.write(f"MOVEBL {delta:.2f} 2000\r\n".encode())
            reply = self._wait_for(("OK", "ERR"), 90.0)
        if reply != "OK":
            raise RuntimeError(f"Lento Dock rejected a {delta:.2f} mm move")
        time.sleep(0.2)
        self._wait_ready()

    def nudge_mm(self, delta: float) -> None:
        self.move_mm(delta)

    def update_filmcfg(self, **changes: int) -> None:
        """Patch FILMCFG one field at a time; the firmware applies one pair per line."""
        with self._lock:
            for key, value in changes.items():
                self._serial.write(f"FILMCFG {key} {int(value)}\r\n".encode("ascii"))
                time.sleep(0.35)
            # FILMCFG echoes after the write; drain it best-effort.
            self._wait_for(("FILMCFG",), 1.0)

    def find_next_border(self) -> None:
        """Search to the next frame border; firmware emits BORDER when found."""
        # The firmware only reports BORDER while border following is armed; an earlier
        # rollarm can be lost across reconnects. BUSY is the normal reply because the
        # search is already running, so do not retry SCAN.
        self.update_filmcfg(followborders=1)
        self._request("SCAN", 3.0)

    def window_fill_reply(self) -> str:
        return self._request("WINFILL", 2.0)

    def window_fill_mm(self) -> Optional[int]:
        """Film length the firmware says is still needed to fill the window."""
        from negpy.services.capture.dock_admin import parse_winfill

        return parse_winfill(self.window_fill_reply())

    def film_present(self) -> bool:
        reply = self._request("FILMIN", 1.5)
        return "film=YES" in reply

    def stats(self) -> dict[str, str | int | float]:
        from negpy.services.capture.dock_admin import parse_stats

        return parse_stats(self._request("STATS", 2.0))

    def stop_motion(self) -> None:
        """Write-only emergency stop; no reply is guaranteed."""
        with self._lock:
            self._serial.write(b"MOTORSTOP\r\n")

    def set_speeds(self, jog: int, move: int, eject: Optional[int] = None) -> None:
        if not 60 <= jog <= 250 or not 300 <= move <= 2000:
            raise ValueError("Dock jog speed is 60-250, move speed 300-2000")
        if eject is not None and not 300 <= eject <= 2000:
            raise ValueError("Dock eject speed is 300-2000")
        self._request(f"JOGSPD {jog}", 2.0)
        command = f"MOVESPD {move}" + (f" {eject}" if eject is not None else "")
        self._request(command, 2.0)

    def set_sleep(self, seconds: int) -> None:
        self._request(f"SLEEP {max(0, min(3600, int(seconds)))}", 2.0)

    def set_idle_light(self, rgb: Optional[tuple[int, int, int]]) -> None:
        if rgb is None:
            self._request("IDLE OFF", 2.0)
            return
        r, g, b = (max(0, min(100, int(v))) for v in rgb)
        self._request(f"IDLERGB {r} {g} {b}", 2.0)

    def set_fixed_feed(self, on: bool, pitch_mm: Optional[float] = None) -> None:
        if pitch_mm is not None and not 4 <= pitch_mm <= 120:
            raise ValueError("Fixed pitch is 4-120 mm")
        self._request(f"FIXFEED {'ON' if on else 'OFF'}", 2.0)
        if on and pitch_mm is not None:
            self._request(f"FIXFEED PITCH {pitch_mm:g}", 2.0)

    def clear_window(self) -> None:
        """Run the film tail out of the gate; leaves the roll on the Dock."""
        self._request("WINCLEAR", 120.0)
        time.sleep(0.3)

    def restore_window(self) -> None:
        self._request("WINRESTORE", 120.0)
        time.sleep(0.3)

    supports_sequence = True

    def next_dock_event(self, kind: str, timeout: float) -> Optional[DockEvent]:
        """Pop the next event of `kind`, leaving other queued events in order."""
        deadline = time.monotonic() + timeout
        # A stale busy=0 from the previous move makes this return before the new move
        # even starts, so a SCAN issued afterwards is swallowed. Require seeing busy.
        started = time.monotonic()
        saw_busy = False
        while time.monotonic() < deadline:
            with self._events_lock:
                for event in self._events:
                    if event.kind == kind:
                        self._events.remove(event)
                        return event
            time.sleep(0.01)
        return None

    def drain_events(self, kind: str) -> None:
        """Forget queued events of one kind (e.g. stale SEQSHOTs)."""
        with self._events_lock:
            self._events = deque((event for event in self._events if event.kind != kind), maxlen=64)

    def prepare_sequence(self, levels: tuple[int, int, int], hold_s: float = 5.0) -> None:
        """Let the Dock clock the RGB sequence; the host triggers on each SEQSHOT."""
        self.drain_events("seq_shot")
        tr = max(1, int(hold_s * 1_000_000))
        duty = [max(0, min(255, int(v))) * 1000 // 255 for v in levels]
        self._request(f"CONTRGB {duty[0]} {duty[1]} {duty[2]}", 2.0)
        self._request("CONT 1 2000", 2.0)
        self._request("SHUTTER TETHER", 1.5)
        self._request(f"TR {tr} {tr} {tr}", 2.0)
        self._request("EXPMODE SEQ", 2.0)

    def fire_sequence(self) -> None:
        self._request("SHOT", 3.0, retries=2)

    def next_shot(self, timeout: float = 8.0) -> str:
        event = self.next_dock_event("seq_shot", timeout)
        if event is None:
            raise TimeoutError("Dock did not start the next sequenced exposure")
        return event.fields.get("channel", "")

    def end_sequence(self) -> None:
        """Restore continuous mode and a known dark panel; next set_color re-arms it."""
        for command in ("EXPMODE CONT", "SHUTTER JACK"):
            try:
                self._request(command, 1.5)
            except Exception:
                logger.debug("could not restore %s", command, exc_info=True)
        try:
            self._request("CONTRGB 0 0 0")
            self._request("CONT 0")
        except Exception:
            logger.debug("could not darken the panel", exc_info=True)
        self._on = False
        self._lit = False
        self._dark = False

    def reference_light(self) -> Optional[tuple[int, int, int]]:
        """Levels stored on the Dock, or None when it has none."""
        with self._lock:
            reply = self._request("REFLIGHT", 2.0)
        fields: dict[str, str] = {}
        for item in reply.split()[1:]:
            key, sep, value = item.partition("=")
            if sep:
                fields[key] = value
        if fields.get("valid") not in ("1", "true"):
            return None
        try:
            cont = [int(v) for v in fields.get("cont", "").split(",")]
        except ValueError:
            return None
        if len(cont) != 3:
            return None
        return tuple(max(0, min(255, round(int(v) * 255 / 1000))) for v in cont)  # type: ignore[return-value]  # type: ignore[return-value]

    def store_reference_light(self, r: int, g: int, b: int) -> None:
        """Persist a reference exposure in Dock flash so it travels with the Dock."""
        cont = [max(0, min(1000, int(v) * 1000 // 255)) for v in (r, g, b)]
        command = f"REFLIGHT SET 0 0 0 0 0 {cont[0]} {cont[1]} {cont[2]}"
        with self._lock:
            self._serial.write((command + "\r\n").encode("ascii"))
            # Flash commit can take several seconds; the echo is best-effort.
            reply = self._wait_for(("OK", "ERR", "REFLIGHT"), 6.0)
        if reply.startswith("ERR"):
            raise RuntimeError("Dock rejected the reference light")
        time.sleep(0.3)

    def frame_position(self) -> tuple[int, int]:
        """Our frame index / total. The Dock resets its counter on every stop."""
        with self._lock:
            if self._closed:
                return -1, 0
            if not self._frame_index:
                try:
                    self._drain_input()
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
        for thread in (self._event_thread, self._hold_thread):
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=2.0)
        try:
            self._serial.close()
        except Exception:
            logger.debug("Dock close failed", exc_info=True)
