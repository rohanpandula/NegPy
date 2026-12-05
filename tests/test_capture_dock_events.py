"""Lento Dock unsolicited-event parsing, dispatch and reference-light tests.

The Dock's reader thread is replaced by a no-op thread so every test drives the
transport synchronously: no sleeps, no races on the fake serial.
"""

from collections import deque
from typing import Optional

import threading

import pytest

from negpy.infrastructure.capture import lento_transport as lento_dock
from negpy.infrastructure.capture.lento_transport import LentoDock, parse_event


class FakeSerial:
    """Scripted serial. Replies to known commands; `push` queues raw events."""

    def __init__(self) -> None:
        self.writes: list[str] = []
        self.pending: deque[str] = deque(["BOOT LentoDock"])
        self.reference_reply = "REFLIGHT valid=1 cont=210,95,80"
        self.direct = False
        self.filmcfg_reply = "FILMCFG ok"

    def push(self, *lines: str) -> None:
        self.pending.extend(lines)

    def write(self, data: bytes) -> int:
        command = data.decode("ascii").strip()
        self.writes.append(command)
        if command.startswith("VER"):
            self.pending.append("VER fw=1.0.224 model=1200")
        elif command.startswith("REFLIGHT SET"):
            self.pending.append("REFLIGHT ok")
        elif command == "REFLIGHT":
            self.pending.append(self.reference_reply)
        elif command.startswith("WINFILL"):
            self.pending.append("WINFILL need=76")
        elif command.startswith("STATS"):
            self.pending.append("STAT length=2 drops=0 busy=0")
        elif command.startswith("FILMCFG"):
            self.pending.append(self.filmcfg_reply)
        elif command == "MOVESPD":
            self.pending.append("MOVESPD=600 eject=900")
        elif command.startswith("PING"):
            self.pending.append("STATE link=1 busy=0")
        else:
            self.pending.append("OK")
        return len(data)

    def readline(self) -> bytes:
        if self.direct and threading.current_thread().name.startswith("dock"):
            threading.Event().wait(0.02)
            return b""
        if not self.pending:
            return b""
        return (self.pending.popleft() + "\r\n").encode("ascii")

    def reset_input_buffer(self) -> None:
        pass


class _NoThread:
    def __init__(self, target=None, name=None, daemon=None) -> None:
        self.target = target
        self.name = name
        self.daemon = daemon

    def start(self) -> None:
        pass

    def join(self, timeout: Optional[float] = None) -> None:
        pass

    def is_alive(self) -> bool:
        return False


@pytest.fixture
def dock(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(lento_dock.threading, "Thread", _NoThread)
    monkeypatch.setattr(lento_dock.time, "sleep", lambda _s: None)
    serial = FakeSerial()
    driver = LentoDock(serial_obj=serial)
    yield driver, serial
    driver.close()


@pytest.mark.parametrize(
    ("line", "kind", "fields"),
    [
        ("BORDER left", "border", {}),
        ("BORDER right=3", "border", {"right": "3"}),
        ("FILMBORDER left", "border", {}),
        ("ROLLEND frames=4", "roll_end", {"frames": "4"}),
        ("PAUSE 1", "pause", {"value": "1"}),
        ("PAUSE 0", "pause", {"value": "0"}),
        ("SCANACK", "scan", {}),
        ("SCANREQ", "scan", {}),
        ("SEQSHOT R", "seq_shot", {"channel": "R"}),
        ("SEQSHOT g", "seq_shot", {"channel": "G"}),
        ("WINCLEAR", "window_cleared", {}),
        ("END OF ROLL", "roll_end", {}),
        ("ROLL_END_FLAG", "roll_end", {}),
    ],
)
def test_parse_event_classifies(line: str, kind: str, fields: dict[str, str]) -> None:
    event = parse_event(line)
    assert event is not None
    assert event.kind == kind
    assert event.raw == line
    assert event.fields == fields


@pytest.mark.parametrize("line", ["", "OK", "STATE link=1 busy=0", "SOMETHING NEW"])
def test_parse_event_ignores_replies_and_unknown_lines(line: str) -> None:
    assert parse_event(line) is None


def test_s_button_tap_requests_one_scan(dock):
    driver, _serial = dock
    events = []
    driver.set_event_callback(lambda event: events.append(event.kind))
    for line in ("BTN adv=0 back=0 shutter=0", "BTN adv=0 back=0 shutter=1", "BTN adv=0 back=0 shutter=0", "SCANREQ"):
        driver._dispatch(line)
    assert events == ["scan"]


def test_s_button_hold_is_left_to_the_dock(dock):
    driver, _serial = dock
    events = []
    driver.set_event_callback(lambda event: events.append(event.kind))
    driver._dispatch("BTN adv=0 back=0 shutter=1")
    driver._shutter_down_at -= lento_dock.SCAN_BUTTON_HOLD_S
    driver._dispatch("BTN adv=0 back=0 shutter=0")
    assert events == []


def test_scan_request_without_button_polling_requests_a_scan(dock):
    driver, _serial = dock
    events = []
    driver.set_event_callback(lambda event: events.append(event.kind))
    driver._dispatch("SCANREQ")
    assert events == ["scan"]


def test_refused_filmcfg_is_recorded(monkeypatch):
    monkeypatch.setattr(lento_dock.threading, "Thread", _NoThread)
    monkeypatch.setattr(lento_dock.time, "sleep", lambda _s: None)
    serial = FakeSerial()
    serial.filmcfg_reply = "ERR HOST"
    driver = LentoDock(serial_obj=serial)
    assert driver.refused_settings == ["autoalign 0", "startcal 0"]
    driver.close()


@pytest.mark.parametrize(("model", "format_name", "pitch"), [("35", "HALF", 19.0), ("120", "6X7", 70.0)])
def test_insert_preserves_selected_pitch(dock, model, format_name, pitch):
    driver, serial = dock
    driver.model = model
    driver.format(format_name)

    driver.insert()
    driver.advance()

    assert driver.pitch_mm == pitch
    assert f"MOVEBL {pitch:.2f} 600" in serial.writes


def test_dispatch_parses_events_fires_callback_and_next_event_pops(dock) -> None:
    driver, _serial = dock
    seen = []
    driver.set_event_callback(seen.append)

    for line in ("BORDER left", "ROLLEND frames=2", "SEQSHOT B", "OK", "PAUSE 1"):
        driver._dispatch(line)

    assert [event.kind for event in seen] == ["border", "roll_end", "seq_shot", "pause"]
    assert seen[1].fields == {"frames": "2"}
    assert seen[2].fields == {"channel": "B"}

    border = driver.next_dock_event("border", 0.1)
    assert border is not None
    assert border.kind == "border"
    roll_end = driver.next_dock_event("roll_end", 0.1)
    assert roll_end is not None and roll_end.fields == {"frames": "2"}
    shot = driver.next_shot(0.1)
    assert shot == "B"
    # The pause is still queued after the shot, in dispatch order.
    pause = driver.next_dock_event("pause", 0.1)
    assert pause is not None and pause.fields == {"value": "1"}
    assert driver.next_dock_event("seq_shot", 0.1) is None


def test_dispatch_without_callback_still_queues(dock) -> None:
    driver, _serial = dock
    driver._dispatch("WINCLEAR")

    event = driver.next_dock_event("window_cleared", 0.1)
    assert event is not None and event.raw == "WINCLEAR"


def test_reference_light_converts_stored_levels_to_0_255(dock) -> None:
    driver, serial = dock
    serial.push("REFLIGHT valid=1 cont=210,95,80")

    assert driver.reference_light() == (54, 24, 20)


def test_reference_light_returns_none_without_stored_light(dock) -> None:
    driver, serial = dock
    serial.push("REFLIGHT valid=0")

    assert driver.reference_light() is None


def test_store_reference_light_emits_reflight_set_with_cont_units(dock) -> None:
    driver, serial = dock

    driver.store_reference_light(255, 0, 128)

    assert serial.writes[-1] == "REFLIGHT SET 0 0 0 0 0 1000 0 501"


def test_store_reference_light_accepts_plain_ok(dock) -> None:
    driver, serial = dock
    serial.push("OK")

    driver.store_reference_light(10, 20, 30)

    assert serial.writes[-1].startswith("REFLIGHT SET ")


def test_store_reference_light_raises_on_err(dock) -> None:
    driver, serial = dock
    serial.push("ERR REFLIGHT")

    with pytest.raises(RuntimeError):
        driver.store_reference_light(10, 20, 30)


def test_equals_forms_of_pause_and_seqshot() -> None:
    assert parse_event("PAUSE value=1").fields["value"] == "1"
    assert parse_event("SEQSHOT=G").fields["channel"] == "G"


def test_admin_reads_and_settings(dock) -> None:
    driver, _serial = dock
    calls: list[str] = []

    def request(command: str, *args, **kwargs):
        calls.append(command)
        return {"WINFILL": "WINFILL need=76", "STATS": "STATS drops=0"}.get(command, "OK")

    driver._request = request  # type: ignore[method-assign]
    assert driver.window_fill_mm() == 76
    assert driver.stats()["drops"] == 0
    driver.set_speeds(120, 600, 900)
    driver.set_sleep(300)
    driver.set_idle_light((5, 6, 7))
    driver.set_fixed_feed(True, 38)
    assert calls[-6:] == ["JOGSPD 120", "MOVESPD 600 900", "SLEEP 300", "IDLERGB 5 6 7", "FIXFEED ON", "FIXFEED PITCH 38"]
