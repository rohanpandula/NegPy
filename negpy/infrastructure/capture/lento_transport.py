"""Lento Dock light + film-transport driver (CP210x, 115200 8N1, CRLF).

The Dock is an RGB enlarger panel with a motorised transport. Light is a
continuous `CONT` exposure: after `CONTDELAY` the panel stays lit (and
`CONTHOLD` stops the firmware timing it out) until `CONT 0`. Colour changes
while lit only need `CONTRGB`, so sliders stay responsive.

Protocol source: Inversa `crates/inversa-app/src/dock.rs` (same author).
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from contextlib import contextmanager
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional

import serial

logger = logging.getLogger(__name__)

VID = 0x10C4
PID = 0xEA60
BAUD = 115200
MAX_MOVE_SPEED = 2700
MIN_TELEMETRY_FW = (1, 0, 171)
# Firmware waits this long after `CONT` before the LED actually lights.
# Kept low because NegPy applies its own settling delay on top.
LIGHT_DELAY_MS = 150
# CONTHOLD has to be refreshed or the firmware drops the panel after ~60 s.
HOLD_REFRESH_S = 45.0
EVENT_POLL_S = 0.4
BUTTON_POLL_S = 0.1  # a tap of S lasts longer than this
SCAN_BUTTON_HOLD_S = 1.0  # S held this long is the Dock's own action, not Scan
# The Dock acknowledges a move before its motor starts. A move waits this long for STATE to report busy.
MOVE_START_WAIT_S = 0.2
# Pause between STATE polls while a move runs, and between polls for it to start.
READY_POLL_S = 0.1
MOVE_START_POLL_S = 0.02


def film_waiting_at_entrance(state: dict) -> bool:
    """Film rests on the entrance sensor but the Dock has not taken it in. STATE then reads the Dock
    seeking with no frame, as it did for a strip pushed into the slot before Insert was pressed."""
    return (
        str(state.get("film", "")).lower() in ("1", "yes", "true")
        and str(state.get("st", "")).upper() == "SEEK"
        and str(state.get("frame", "")).startswith("-1")
    )


# The STATE `st` of a Dock that is drawing a strip in starts with one of these.
INSERT_STATES = ("INS",)


def insert_pressed(previous: dict, state: dict) -> bool:
    """The Dock's own Insert button was pressed: STATE has just moved into an insert state from another one."""

    def inserting(fields: dict) -> bool:
        return str(fields.get("st") or fields.get("state") or "").upper().startswith(INSERT_STATES)

    return inserting(state) and not inserting(previous)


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
    if head in ("SCANACK", "SCAN_ACK", "SCANREQ"):
        return DockEvent("scan", line, fields)
    if head in ("SCANSTOP", "SCAN_STOP"):
        return DockEvent("scan_stop", line, fields)
    if head == "SEQSHOT":
        channel = (fields.get("channel") or (tail.split() or [""])[0]).upper()
        return DockEvent("seq_shot", line, {"channel": channel})
    if head in ("WINCLEAR", "WINDONE"):
        if tail:
            fields["result"] = tail.split()[0].upper()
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
        self._write_lock = threading.RLock()
        self._stop_epoch = 0
        self.cancel_event = None
        self._operation = threading.local()
        self._last_rx = time.monotonic()
        self._initialized = False
        self.needs_sync = False
        self.settings: dict = {}
        self.refused_settings: list[str] = []
        self._move_speed = None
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
        self._frame_index = 0
        self._scan_sent = False  # this driver is sending SCAN, so a SCANREQ that follows is its reply
        self._btn_seen = False  # the Dock answers BTN?, so the S button is read directly
        self._shutter_down_at: Optional[float] = None
        self._inserting = False  # this driver is sending INSERT, so the insert state that follows is not a button press
        self._lit = False
        self._dark = True
        self._readline(3.0)  # boot banner
        try:
            self._serial.reset_input_buffer()
        except Exception:
            pass
        self._write(b"VER\r\n")
        version = self._wait_for(("VER ", "VERSION"), 3.0)
        if not version.startswith(("VER ", "VERSION")):
            raise RuntimeError(f"Lento Dock: unexpected VER reply {version!r}")
        for item in version.split()[1:]:
            key, _, value = item.partition("=")
            if key == "fw":
                self.fw = value
            elif key == "model":
                self.model = value
        self._format = "645" if self.model == "120" else "FULL"
        self._pitch = self.PITCH_MM[self._format]
        # Auto-align and auto-calibration move the carriage mid-exposure; fixed
        # pitch plus the fine nudge buttons keeps a triplet on one frame.
        for setting in ("autoalign 0", "startcal 0"):
            self._write(f"FILMCFG {setting}\r\n".encode())
            if self._wait_for(("FILMCFG ", "ERR"), 1.5).startswith("ERR"):
                # Firmware with the host API refuses FILMCFG from an outside host: its own alignment stays on.
                logger.warning("Lento Dock fw %s refused FILMCFG %s", self.fw, setting)
                self.refused_settings.append(setting)
        self._write(b"CONTHOLD 1\r\n")
        self._wait_for(("OK", "ERR"), 1.0)
        self._write(b"EXPMODE CONT\r\n")
        self._wait_for(("OK", "ERR", "EXPMODE="), 1.5)
        self._write(b"CONT 1 100\r\n")
        self._wait_for(("OK", "ERR"), 1.0)
        self._on = True
        self._lit = True
        self._dark = False
        # CONT 1 makes the Dock nudge the carriage once; let it land before the
        # first channel so frame 1 is not smeared.
        time.sleep(2.5)
        self._wait_ready()
        self.read_settings()
        self._initialized = True
        self._hold_thread = threading.Thread(target=self._hold_loop, name="dock-hold", daemon=True)
        self._hold_thread.start()
        self._event_thread = threading.Thread(target=self._event_loop, name="dock-events", daemon=True)
        self._event_thread.start()

    # ----- serial helpers -----

    def _check_operation(self) -> None:
        epoch = getattr(self._operation, "epoch", self._stop_epoch)
        cancel = getattr(self._operation, "cancel", None)
        if epoch != self._stop_epoch or (cancel is not None and cancel.is_set()):
            raise RuntimeError("Dock movement stopped")

    def _write(self, data: bytes) -> None:
        # A stop must never wait behind a request's serial read.
        with self._write_lock:
            self._check_operation()
            logger.debug("Dock TX %s", data.decode("ascii", "replace").strip())
            self._serial.write(data)

    @contextmanager
    def _moving(self, cancel=None):
        with self._lock:
            if self.needs_sync:
                raise RuntimeError("Dock state changed. Check the film and reconnect the Dock.")
            self._operation.epoch = self._stop_epoch
            self._operation.cancel = cancel if cancel is not None else self.cancel_event
            try:
                self._check_operation()
                yield
                self._check_operation()
            finally:
                del self._operation.epoch
                del self._operation.cancel

    def _invalidate(self, reason: str) -> None:
        self._on = self._lit = False
        self._dark = True
        self._frame_index = 0
        self.settings.clear()
        self._move_speed = None
        if self.needs_sync:
            return
        self.needs_sync = True
        self.stop_motion()
        self._emit_event(DockEvent("state_lost", reason, {"reason": reason}))

    def resync(self) -> None:
        """Explicit recovery reads state and disarms automation; it never resumes a roll."""
        with self._lock:
            self.dump()
            self.update_filmcfg(autoalign=0, startcal=0, endroll=0, followborders=0)
            self._wait_ready(5.0)
            self.read_settings()
            if "format" not in self.settings or self._move_speed is None:
                raise RuntimeError("Dock settings unavailable. Check USB and try reconnecting again.")
            self.needs_sync = False
            self._emit_event(DockEvent("state_ready", "Dock reconnected", dict(self.state)))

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
        while time.monotonic() < deadline:
            # pyserial's readline() blocks forever when the port timeout is None; the
            # deadline above then never runs, and the event poller holds _lock until
            # the next unsolicited line — starving every command.
            self._check_operation()
            self._serial.timeout = min(0.1, max(0.02, deadline - time.monotonic()))
            raw = self._serial.readline()
            if raw:
                line = raw.decode("ascii", "replace").strip()
                self._last_rx = time.monotonic()
                logger.debug("Dock RX %s", line)
                self._dispatch(line)
                return line
        return ""

    def set_event_callback(self, callback: Optional[Callable[[DockEvent], None]]) -> None:
        """Receive unsolicited events (borders, buttons, roll end, SEQ shots)."""
        self._event_cb = callback

    def _dispatch(self, line: str) -> None:
        if self._initialized and (("fw=" in line and "reason=" in line) or line == "UART1 OK"):
            self.state.clear()
            self._invalidate("Dock restarted")
        if line.startswith("STATE"):
            previous = self.state
            self.state = {}
            for item in line.split()[1:]:
                key, sep, value = item.partition("=")
                if sep:
                    self.state[key.lower()] = value
            try:
                seq, old = int(self.state.get("seq", "0")), int(previous.get("seq", "0"))
                if previous and (
                    ("seq" in previous and seq != old and seq != old + 1)
                    or int(self.state.get("drops", "0")) > int(previous.get("drops", "0"))
                ):
                    self._invalidate("Dock telemetry was interrupted")
            except ValueError:
                self._invalidate("Dock telemetry is invalid")
            with self._replies_lock:
                self._replies.append(line)
                del self._replies[:-64]
            if self._initialized and not self._inserting and insert_pressed(previous, self.state):
                self._frame_index = 0  # the strip goes in from its start: the count begins again at the next frame_position()
                self._emit_event(DockEvent("insert", line, dict(self.state)))
            return
        if line.startswith("BTN "):
            self._on_buttons(line)
            return
        event = parse_event(line)
        if event is not None and line.upper().startswith("SCANREQ") and (self._scan_sent or self._btn_seen):
            event = None
        if event is None:
            with self._replies_lock:
                self._replies.append(line)
                del self._replies[:-64]
            return
        self._emit_event(event)

    def _emit_event(self, event: DockEvent) -> None:
        with self._events_lock:
            self._events.append(event)
        callback = self._event_cb
        if callback is None:
            return
        try:
            callback(event)
        except Exception:
            logger.debug("Dock event callback failed", exc_info=True)

    def _on_buttons(self, line: str) -> None:
        """A tap of S works as Scan, on release. A hold is the Dock's own action."""
        self._btn_seen = True
        down = "shutter=1" in line.split()
        now = time.monotonic()
        if down and self._shutter_down_at is None:
            self._shutter_down_at = now
        elif not down and self._shutter_down_at is not None:
            held = now - self._shutter_down_at
            self._shutter_down_at = None
            if held < SCAN_BUTTON_HOLD_S:
                self._emit_event(DockEvent("scan", line))

    def _event_loop(self) -> None:
        """Poll `BTN?` for the S button, and `PING` so firmware events reach the host between commands."""
        ping_every = round(EVENT_POLL_S / BUTTON_POLL_S)
        tick = 0
        while not self._closed:
            time.sleep(BUTTON_POLL_S)
            if self._closed:
                return
            tick += 1
            with self._lock:
                if self._closed:
                    return
                try:
                    self._write(b"BTN?\r\n")
                    self._readline(0.2)
                    if tick % ping_every:
                        continue
                    self._write(b"PING\r\n")
                    self._readline(1.0)
                except Exception:
                    logger.debug("Dock event poll failed", exc_info=True)
                if time.monotonic() - self._last_rx > 15.0:
                    self._invalidate("Dock stopped responding. Check the USB connection.")

    def _take_reply(self, prefixes: tuple[str, ...]) -> str:
        with self._replies_lock:
            for index, line in enumerate(self._replies):
                if line.startswith(prefixes):
                    return self._replies.pop(index)
        return ""

    def _wait_for(self, prefixes: tuple[str, ...], timeout: float) -> str:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._check_operation()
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
                self._write((command + "\r\n").encode("ascii"))
                token = command.split()[0].rstrip("?")
                reply = self._wait_for(("OK", "ERR", "BUSY", command, token + "=", token + " ", token), timeout)
            if reply.startswith("BUSY") and attempt < retries:
                time.sleep(2.0)
                continue
            break
        if not reply:
            raise RuntimeError(f"Lento Dock timeout: {command}")
        if reply.startswith("BUSY") and command != "SCAN":
            raise RuntimeError(f"Lento Dock busy: {command}")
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

    def ready_for_capture(self) -> None:
        if self.needs_sync:
            raise RuntimeError("Dock state unknown. Check the film and reconnect before scanning.")
        self._wait_ready(5.0)
        if self.needs_sync:
            raise RuntimeError("Dock state changed while preparing the capture")

    def set_color(self, r: int = 0, g: int = 0, b: int = 0, w: int = 0) -> None:
        if self.needs_sync:
            raise RuntimeError("Dock state unknown. Check film and reconnect before lighting or scanning.")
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
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                self._check_operation()
                self._drain_input()
                self._write(b"PING\r\n")
                reply = self._wait_for(("STATE",), min(1.0, max(0.01, deadline - time.monotonic())))
                if reply and self.state.get("busy") in ("0", "false"):
                    return
            time.sleep(READY_POLL_S)
        self.stop_motion()
        raise RuntimeError("Lento Dock transport did not settle")

    def _wait_motor_start(self) -> None:
        """Return once STATE reports busy, or after `MOVE_START_WAIT_S` for a move too short to be seen.

        Waiting for the motor to start keeps the first poll of `_wait_ready` from reading the idle
        state that precedes it.
        """
        deadline = time.monotonic() + MOVE_START_WAIT_S
        while True:
            with self._lock:
                self._check_operation()
                self._drain_input()
                self._write(b"PING\r\n")
                reply = self._wait_for(("STATE",), min(1.0, max(0.01, deadline - time.monotonic())))
                if reply and self.state.get("busy") in ("1", "true"):
                    return
            left = deadline - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(MOVE_START_POLL_S, left))

    def _motion(self, command: str, timeout: float = 10.0) -> None:
        with self._moving():
            self.off()
            with self._lock:
                if self._closed:
                    raise RuntimeError("Lento Dock disconnected")
                self._drain_input()
                self._write((command + "\r\n").encode("ascii"))
                reply = self._wait_for(("OK", "ERR", "BUSY", command), 30.0)
            if reply not in ("OK", command):
                raise RuntimeError(f"Lento Dock rejected {command}")
            # The ack precedes the motor start; give the Dock time to raise busy before polling.
            time.sleep(MOVE_START_WAIT_S)
            self._wait_ready(timeout)

    def insert(self) -> None:
        self._inserting = True
        try:
            self._motion("INSERT", 45.0)
        finally:
            self._inserting = False
        self._frame_index = 1

    def eject(self) -> None:
        self._motion("EJECT", 45.0)
        self._frame_index = 0

    def stop(self) -> None:
        self.stop_motion()

    PITCH_MM = {"FULL": 38.0, "HALF": 19.0, "645": 45.5, "6X6": 60.0, "6X7": 70.0, "6X9": 84.0}

    def format(self, value: str) -> None:
        if value not in self.supported_formats:
            raise ValueError(f"Format {value} is not supported by this Dock")
        self._request(f"FORMAT {value}")
        if value in self.PITCH_MM:
            self._format = value
            self._pitch = self.PITCH_MM[value]

    def _move_frames(self, frames: int, distance_mm: Optional[float] = None) -> None:
        if not frames:
            return
        self.move_mm(frames * self._pitch if distance_mm is None else distance_mm)
        self._frame_index = max(0, self._frame_index + frames)

    def advance(self, distance_mm: Optional[float] = None) -> None:
        """One frame on. `distance_mm` replaces the format's pitch for this move."""
        if distance_mm is not None and not 4 <= distance_mm <= 120:
            raise ValueError("Advance distance is 4-120 mm")
        self._move_frames(1, distance_mm)

    def prev(self) -> None:
        self._move_frames(-1)

    def goto_frame(self, index: int, frame_mm: Optional[float] = None) -> None:
        """Move to frame *index* of the strip. `frame_mm` replaces the format's pitch as the distance of one frame."""
        if frame_mm is not None and not 4 <= frame_mm <= 120:
            raise ValueError("Frame distance is 4-120 mm")
        frames = int(index) - self._frame_index
        self._move_frames(frames, None if frame_mm is None else frames * frame_mm)

    @property
    def pitch_mm(self) -> float:
        return self._pitch

    def position_mm(self) -> float:
        """Carriage offset from the current frame baseline, in millimetres.

        The baseline moves with a new strip, so compare readings within one strip only.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("Lento Dock disconnected")
            self._drain_input()
            self._write(b"POS?\r\n")
            line = self._wait_for(("POS ",), 2.0)
        match = re.search(r"mm=(-?[\d.]+)", line)
        if match is None:
            raise RuntimeError("Dock position unavailable")
        return float(match.group(1))

    def move_mm(self, delta: float) -> None:
        """Relative carriage move. ``MOVEBL`` takes a distance, not a position."""
        with self._moving():
            with self._lock:
                if self._closed:
                    raise RuntimeError("Lento Dock disconnected")
                self._drain_input()
                if not math.isfinite(delta):
                    raise ValueError("Move distance must be finite")
                if self._move_speed is None:
                    self.read_settings()
                if self._move_speed is None:
                    raise RuntimeError("Dock move speed unavailable. Reconnect before moving film.")
                self._write(f"MOVEBL {delta:.2f} {self._move_speed}\r\n".encode())
                reply = self._wait_for(("OK", "ERR"), 90.0)
            if reply != "OK":
                raise RuntimeError(f"Lento Dock rejected a {delta:.2f} mm move")
            self._wait_motor_start()
            self._wait_ready()

    def nudge_mm(self, delta: float) -> None:
        self.move_mm(delta)

    def update_filmcfg(self, **changes: int) -> None:
        """Patch FILMCFG one field at a time; the firmware applies one pair per line."""
        with self._lock:
            for key, value in changes.items():
                self._write(f"FILMCFG {key} {int(value)}\r\n".encode("ascii"))
                time.sleep(0.35)
            # FILMCFG echoes after the write; drain it best-effort.
            self._wait_for(("FILMCFG",), 1.0)

    def find_next_border(self) -> None:
        """Search to the next frame border; firmware emits BORDER when found."""
        with self._moving():
            self.update_filmcfg(followborders=1)
            self.drain_events("border")
            self.drain_events("roll_end")
            self._scan_sent = True
            try:
                self._request("SCAN", 3.0)
            finally:
                self._scan_sent = False
            self._wait_event(("border", "roll_end"), 90.0)
            self._wait_ready()

    def _wait_event(self, kinds: tuple[str, ...], timeout: float) -> DockEvent:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._check_operation()
            with self._events_lock:
                for event in self._events:
                    if event.kind in kinds:
                        self._events.remove(event)
                        return event
            self._readline(min(0.1, max(0.01, deadline - time.monotonic())))
        self.stop_motion()
        raise RuntimeError(f"Dock did not confirm {kinds[0]}")

    def window_fill_reply(self) -> str:
        return self._request("WINFILL", 2.0)

    def window_fill_mm(self) -> Optional[int]:
        """Film length the firmware says is still needed to fill the window."""
        from negpy.services.capture.dock_admin import parse_winfill

        return parse_winfill(self.window_fill_reply())

    def film_present(self) -> bool:
        self._wait_ready(timeout=2.0)
        film = str(self.state.get("film", "")).upper()
        if film in ("0", "NO", "FALSE"):
            return False
        if film in ("1", "YES", "TRUE"):
            return True
        # Older consoles lack STATE.film; modern telemetry supersedes their raw threshold.
        reply = self._request("FILMIN", 1.5)
        match = re.search(r"\bfilm=(YES|NO)\b", reply, re.IGNORECASE)
        if match is None:
            raise RuntimeError("Dock film presence is unavailable")
        return match.group(1).upper() == "YES"

    def stats(self) -> dict[str, str | int | float]:
        from negpy.services.capture.dock_admin import parse_stats

        return parse_stats(self._request("STATS", 2.0))

    def stop_motion(self) -> None:
        """Write-only emergency stop; no reply is guaranteed."""
        with self._write_lock:
            self._stop_epoch += 1
            self._serial.write(b"MOTORSTOP\r\n")

    @property
    def supported_formats(self) -> tuple[str, ...]:
        return ("645", "6X6", "6X7", "6X9", "CUSTOM") if self.model == "120" else ("FULL", "HALF", "CUSTOM")

    def dump(self) -> str:
        """DUMP has no terminal OK; collect its lines until the console falls quiet."""
        with self._lock:
            self._drain_input()
            self._write(b"DUMP\r\n")
            lines = []
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                line = self._readline(0.2)
                if not line:
                    break
                lines.append(line)
            return "\n".join(lines)

    def read_settings(self) -> dict:
        values = {}
        dump = self.dump()
        patterns = {
            "FORMAT": (("format", r"FORMAT[= ]+(\w+)", str),),
            "JOGSPD": (("jog", r"JOGSPD[= ]+(\d+)", int),),
            "MOVESPD": (("move", r"MOVESPD[= ]+(\d+)", int), ("eject", r"eject=(\d+)", int)),
            "SLEEP": (("seconds", r"(?:sec=|SLEEP=)(\d+)", int),),
            "FIXFEED": (("on", r"FIXFEED[= ]+([01])", lambda v: v == "1"), ("pitch_mm", r"pitch=([\d.]+)", float)),
            "IDLE": (("off", r"IDLE[= ]+(OFF|AUTO|[\d.]+)", lambda v: v == "OFF" or v == "0"),),
            "IDLERGB": (("rgb", r"IDLERGB[= ]+([\d., ]+)", lambda v: tuple(float(n) for n in re.split(r"[, ]+", v.strip()))),),
        }
        for command, fields in patterns.items():
            try:
                reply = self._request(command, 0.6)
            except RuntimeError:
                continue
            for key, pattern, convert in fields:
                match = re.search(pattern, reply, re.IGNORECASE)
                if match:
                    try:
                        values[key] = convert(match.group(1))
                    except ValueError:
                        pass
        dump_format = re.search(r"(?:^|\s)format=(\w+)", dump, re.IGNORECASE)
        formats = (values.get("format", ""), self.state.get("fmt", ""), dump_format.group(1) if dump_format else "")
        fmt = next((str(value).upper() for value in formats if str(value).upper() in self.supported_formats), "")
        if "on" not in values and self.state.get("fixfeed") in ("0", "1"):
            values["on"] = self.state["fixfeed"] == "1"
        if fmt in self.supported_formats:
            self._format = fmt
            values["format"] = fmt
        else:
            values.pop("format", None)
        move = values.get("move")
        self._move_speed = move if isinstance(move, int) and 300 <= move <= MAX_MOVE_SPEED else None
        # Current firmware reports FIXFEED pitch in hundredths of a millimetre.
        if values.get("pitch_mm", 0) > 120:
            values["pitch_mm"] /= 100
        if "pitch_mm" in values and not 4 <= values["pitch_mm"] <= 120:
            values.pop("pitch_mm")
        if values.get("on") and 4 <= values.get("pitch_mm", 0) <= 120:
            self._pitch = values["pitch_mm"]
        elif values.get("on") is False and self._format in self.PITCH_MM:
            self._pitch = self.PITCH_MM[self._format]
        self.settings = values
        return dict(values)

    def set_speeds(self, jog: int, move: int, eject: Optional[int] = None) -> None:
        if not 60 <= jog <= 250 or not 300 <= move <= MAX_MOVE_SPEED:
            raise ValueError(f"Dock jog speed is 60-250, move speed 300-{MAX_MOVE_SPEED}")
        if eject is not None and not 300 <= eject <= MAX_MOVE_SPEED:
            raise ValueError(f"Dock eject speed is 300-{MAX_MOVE_SPEED}")
        self._request(f"JOGSPD {jog}", 2.0)
        command = f"MOVESPD {move}" + (f" {eject}" if eject is not None else "")
        self._request(command, 2.0)
        self._move_speed = move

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
            self._pitch = pitch_mm
        elif not on:
            self._pitch = self.PITCH_MM.get(self._format, self._pitch)

    def clear_window(self, cancel=None) -> None:
        """Clear the window, using eject for an empty gate without a home reference."""
        with self._moving(cancel):
            self._wait_ready()
            if self.state.get("home") != "0" or self.film_present():
                self.drain_events("window_cleared")
                self._request("WINCLEAR", 3.0)
                event = self._wait_event(("window_cleared",), 120.0)
                self._wait_ready()
                if event.fields.get("result") == "OK":
                    return
                if "(no home)" not in event.raw or self.film_present():
                    raise RuntimeError("Dock reached its travel limit before clearing the window")
            # An unhomed Dock cannot use WINCLEAR's window coordinates. Once
            # the image gate is empty, its normal eject can release the tail.
            self._request("EJECT", 3.0)
            time.sleep(MOVE_START_WAIT_S)
            self._wait_ready(45.0)
            if self.film_present():
                raise RuntimeError("Dock still reports film after ejecting the tail")

    def restore_window(self) -> None:
        with self._moving():
            self._request("WINRESTORE", 120.0)
            self._wait_ready()

    supports_sequence = True

    def next_dock_event(self, kind: str, timeout: float) -> Optional[DockEvent]:
        """Pop the next event of `kind`, leaving other queued events in order."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.cancel_event is not None and self.cancel_event.is_set():
                raise RuntimeError("Dock capture stopped")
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
        self._request(f"TRT {tr} {tr} {tr}", 2.0)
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
        return tuple(max(0, min(255, round(int(v) * 255 / 1000))) for v in cont)  # type: ignore

    def store_reference_light(self, r: int, g: int, b: int) -> None:
        """Persist a reference exposure in Dock flash so it travels with the Dock."""
        cont = [max(0, min(1000, int(v) * 1000 // 255)) for v in (r, g, b)]
        command = f"REFLIGHT SET 0 0 0 0 0 {cont[0]} {cont[1]} {cont[2]}"
        with self._lock:
            self._write((command + "\r\n").encode("ascii"))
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
                    self._write(b"FILMIN\r\n")
                    if "film=YES" in self._wait_for(("FILMIN ",), 1.5):
                        self._frame_index = 1
                except Exception:
                    pass
            if not self._frame_index:
                return -1, 0
        return self._frame_index - 1, self._frame_index

    def describe(self) -> tuple[str, bool, bool]:
        """(status text, has a white channel, has an infrared channel), as the other lights report it."""
        self.get_fw_version()
        return f"Lento Dock {self.model}mm (fw {self.fw})", True, False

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
