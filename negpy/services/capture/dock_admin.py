"""Small, testable helpers for the Lento Dock admin panel.

The helpers only rely on a *light-like* object: something that accepts protocol
lines through ``send``/``command``/``write`` and, for queries, ``query`` or
``command``.  Keeping the command building and reply parsing here lets the UI
use a fake transport without a serial port (and without a ``LentoDock``).
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping

MIN_PITCH_MM = 4.0
MAX_PITCH_MM = 120.0
MAX_FRAMES = 99
JOG_MIN_SPEED = 60
JOG_MAX_SPEED = 250
MOVE_MIN_SPEED = 300
MOVE_MAX_SPEED = 2000
MAX_SLEEP_S = 3600
MAX_IDLE_LEVEL = 100.0

_WINFILL_NEED_RE = re.compile(r"(?:^|\s)NEED=(\?|\d+(?:\.\d+)?)(?=\s|$)", re.IGNORECASE)
_STATS_TOKEN_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_]*)=(\S*)$")
_INT_STATS_KEYS = frozenset({"drops", "seq", "errors"})
_FLOAT_STATS_KEYS = frozenset({"uptime", "temp"})
_STATS_ALIASES = {
    "uptime_s": "uptime",
    "frames": "seq",
    "temp_c": "temp",
    "temperature_c": "temp",
    "cal": "calibration",
}
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


@dataclass(frozen=True)
class FramePlan:
    """How many requested frames fit in the remaining window travel."""

    requested: int
    capacity: int
    will_scan: int
    short_by: int

    @property
    def warning(self) -> str:
        """Human-readable shortfall, empty when the whole request fits."""
        if self.short_by <= 0:
            return ""
        return f"Only {self.will_scan} of {self.requested} frames fit; {self.short_by} short."

    @property
    def is_short(self) -> bool:
        return self.short_by > 0


def _number(value: Any) -> float | None:
    """Return a finite float for a non-bool number-like value, else ``None``."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _format_number(value: float) -> str:
    """Protocol numbers are compact: ``100`` rather than ``100.0``."""
    number = float(value)
    return str(int(number)) if number.is_integer() else f"{number:g}"


def parse_winfill(reply: Any) -> int | None:
    """Parse ``WINFILL need=<mm>``; ``need=?``, garbage, and errors return ``None``."""
    if not isinstance(reply, str):
        return None
    match = _WINFILL_NEED_RE.search(reply.strip())
    if match is None or match.group(1) == "?":
        return None
    try:
        millimetres = float(match.group(1))
    except (TypeError, ValueError, OverflowError):
        return None
    return int(millimetres) if math.isfinite(millimetres) else None


def _parse_stats_value(key: str, value: str) -> str | int | float:
    if key in _INT_STATS_KEYS:
        try:
            return int(value, 10)
        except (TypeError, ValueError, OverflowError):
            return value
    if key in _FLOAT_STATS_KEYS:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return value
        return number if math.isfinite(number) else value
    return value


def parse_stats(reply: Any) -> dict[str, str | int | float]:
    """Loosely parse a ``STATS key=value ...`` reply without raising.

    Unknown keys stay strings.  The known numeric counters/timers
    (``drops``, ``seq``, ``uptime``, ``temp``, ``errors``) become numbers when
    their value parses, and stay strings when it does not.
    """
    if not isinstance(reply, str):
        return {}
    stats: dict[str, str | int | float] = {}
    for token in reply.split():
        match = _STATS_TOKEN_RE.match(token)
        if match is None:
            continue
        key = match.group(1).lower()
        if key == "stats":
            continue
        key = _STATS_ALIASES.get(key, key)
        value = match.group(2).strip("\"'")
        stats[key] = _parse_stats_value(key, value)
    return stats


def frames_available(need_mm: Any, pitch_mm: Any) -> int:
    """Whole frames fitting in ``need_mm`` at ``pitch_mm``, capped at 99.

    Unknown, non-positive, or non-finite inputs yield zero instead of raising.
    """
    need = _number(need_mm)
    pitch = _number(pitch_mm)
    if need is None or pitch is None or need <= 0 or pitch <= 0:
        return 0
    frames = math.floor(need / pitch)
    return max(0, min(MAX_FRAMES, frames))


def planned_frames(pitch_mm: Any, count: Any, need_mm: Any) -> FramePlan:
    """Split a requested frame count into what can scan and what falls short."""
    requested = 0
    if count is not None and not isinstance(count, bool):
        try:
            requested = max(0, int(count))
        except (TypeError, ValueError, OverflowError):
            requested = 0
    capacity = frames_available(need_mm, pitch_mm)
    will_scan = min(requested, capacity)
    return FramePlan(
        requested=requested,
        capacity=capacity,
        will_scan=will_scan,
        short_by=max(0, requested - capacity),
    )


def _query(light: Any, command: str) -> str:
    """Ask a query-capable light, tolerating the driver's private request hook."""
    for name in ("query", "command"):
        method = getattr(light, name, None)
        if callable(method):
            reply = method(command)
            return reply if isinstance(reply, str) else ""
    wait_for = getattr(light, "_wait_for", None)
    if command == "PING" and callable(wait_for) and hasattr(light, "_lock") and hasattr(light, "_serial"):
        # ``_request('PING')`` cannot see the asynchronous STATE reply; do the
        # write/read pair directly under the driver's lock instead.
        with light._lock:
            light._drain_input()
            light._serial.write(b"PING\r\n")
            return wait_for(("STATE",), 1.0) or ""
    request = getattr(light, "_request", None)
    if callable(request):
        reply = request(command)
        return reply if isinstance(reply, str) else ""
    raise AttributeError("light has no query/command/_request method")


def _write(light: Any, command: str) -> None:
    """Send one write-only protocol line."""
    for name in ("send", "command", "write", "_request"):
        method = getattr(light, name, None)
        if callable(method):
            method(command)
            return
    raise AttributeError("light has no send/command/write/_request method")


def _state_from_reply(reply: Any) -> dict[str, str]:
    if isinstance(reply, Mapping):
        return {str(key).lower(): str(value).strip().lower() for key, value in reply.items()}
    if not isinstance(reply, str):
        return {}
    state: dict[str, str] = {}
    for token in reply.split():
        key, sep, value = token.partition("=")
        if sep and key:
            state[key.lower()] = value.strip().lower()
    return state


def _is_idle(state: Mapping[str, str]) -> bool:
    busy = state.get("busy", "")
    stopped = state.get("stopped", "")
    return busy in _FALSE_VALUES or stopped in _TRUE_VALUES


def wait_idle(
    light: Any,
    timeout_s: float = 10.0,
    poll_s: float = 0.1,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Poll ``PING`` until the Dock reports idle, or return ``False`` on timeout.

    ``clock`` and ``sleep`` are injectable.  Transport and clock errors are
    swallowed so the caller can always fall back to its own timeout path.
    """
    try:
        timeout = max(0.0, float(timeout_s))
        interval = max(0.0, float(poll_s))
        deadline = clock() + timeout
        while True:
            state: Mapping[str, str] = {}
            try:
                state = _state_from_reply(_query(light, "PING"))
            except Exception:
                pass
            if not state:
                try:
                    live = getattr(light, "state", None)
                    if isinstance(live, Mapping):
                        state = _state_from_reply(live)
                except Exception:
                    pass
            if _is_idle(state):
                return True
            now = clock()
            if now >= deadline:
                return False
            try:
                sleep(min(interval, max(0.0, deadline - now)))
            except Exception:
                pass
    except Exception:
        return False


def stop_motion(light: Any) -> bool:
    """Best-effort emergency ``MOTORSTOP``; never raises."""
    try:
        _write(light, "MOTORSTOP")
        return True
    except Exception:
        return False


def safe_eject(light: Any, wait: Callable[..., bool] = wait_idle) -> bool:
    """Wait for idle, then ``EJECT``.  Returns whether the eject was sent."""
    try:
        try:
            ready = wait(light)
        except TypeError:
            ready = wait()
        if not ready:
            return False
    except Exception:
        return False
    try:
        _write(light, "EJECT")
        return True
    except Exception:
        return False


def _pitch(value: Any) -> float:
    pitch = _number(value)
    if pitch is None or not MIN_PITCH_MM <= pitch <= MAX_PITCH_MM:
        raise ValueError(f"pitch must be {MIN_PITCH_MM:g}-{MAX_PITCH_MM:g} mm")
    return pitch


def fixed_feed(light: Any, on: bool, pitch_mm: Any = None) -> tuple[str, ...]:
    """Turn fixed feed on/off, optionally setting the pitch (validated 4-120 mm)."""
    commands = [f"FIXFEED {'ON' if on else 'OFF'}"]
    if pitch_mm is not None:
        commands.append(f"FIXFEED PITCH {_format_number(_pitch(pitch_mm))}")
    for command in commands:
        _write(light, command)
    return tuple(commands)


def _speed(value: Any, label: str, low: int, high: int) -> int:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{label} speed must be {low}-{high}")
    try:
        speed = int(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{label} speed must be {low}-{high}") from None
    if not low <= speed <= high:
        raise ValueError(f"{label} speed must be {low}-{high}")
    return speed


def set_speeds(light: Any, jog: Any, move: Any, eject: Any = None) -> tuple[str, ...]:
    """Set jog (60-250) and move (300-2000) speeds, with optional eject speed."""
    commands = [f"JOGSPD {_speed(jog, 'jog', JOG_MIN_SPEED, JOG_MAX_SPEED)}"]
    move_command = f"MOVESPD {_speed(move, 'move', MOVE_MIN_SPEED, MOVE_MAX_SPEED)}"
    if eject is not None:
        move_command += f" {_speed(eject, 'eject', MOVE_MIN_SPEED, MOVE_MAX_SPEED)}"
    commands.append(move_command)
    for command in commands:
        _write(light, command)
    return tuple(commands)


def set_sleep(light: Any, seconds: Any) -> str:
    """Set the idle sleep timer (0-3600 s)."""
    if seconds is None or isinstance(seconds, bool):
        raise ValueError(f"sleep must be 0-{MAX_SLEEP_S} seconds")
    try:
        value = int(seconds)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"sleep must be 0-{MAX_SLEEP_S} seconds") from None
    if not 0 <= value <= MAX_SLEEP_S:
        raise ValueError(f"sleep must be 0-{MAX_SLEEP_S} seconds")
    command = f"SLEEP {value}"
    _write(light, command)
    return command


def set_idle_light(light: Any, rgb: Any = None) -> str:
    """Set the idle light: an RGB triple, a white level, ``off``, or ``auto``."""
    if isinstance(rgb, str):
        mode = rgb.strip().lower()
        if mode in {"off", "auto"}:
            command = f"IDLE {mode.upper()}"
            _write(light, command)
            return command
        raise ValueError("idle light must be an RGB triple, 'off', or 'auto'")
    if rgb is None:
        _write(light, "IDLE OFF")
        return "IDLE OFF"
    level = _number(rgb)
    if level is not None:
        if not 0 <= level <= MAX_IDLE_LEVEL:
            raise ValueError("idle white level must be 0-100")
        command = f"IDLE {_format_number(level)}"
        _write(light, command)
        return command
    try:
        channels = tuple(rgb)
    except TypeError:
        raise ValueError("idle light must be an RGB triple, 'off', or 'auto'") from None
    if len(channels) != 3:
        raise ValueError("idle light must have exactly three RGB levels")
    levels: list[str] = []
    for channel in channels:
        level = _number(channel)
        if level is None or not 0 <= level <= MAX_IDLE_LEVEL:
            raise ValueError("idle RGB levels must be 0-100")
        levels.append(_format_number(level))
    command = f"IDLERGB {' '.join(levels)}"
    _write(light, command)
    return command


__all__ = [
    "FramePlan",
    "MAX_FRAMES",
    "fixed_feed",
    "frames_available",
    "parse_stats",
    "parse_winfill",
    "planned_frames",
    "safe_eject",
    "set_idle_light",
    "set_sleep",
    "set_speeds",
    "stop_motion",
    "wait_idle",
]
