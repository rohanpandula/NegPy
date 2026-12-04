"""Synthetic protocol replay, including delayed events and a stop during a blocked reply.

These fixtures describe the documented protocol; they are not captured hardware traces.
"""

from collections import deque
import threading
import time
from types import SimpleNamespace

import pytest

from negpy.infrastructure.capture import lento_transport as lento_dock
from negpy.infrastructure.capture.lento_transport import LentoDock


class ReplaySerial:
    is_open = True
    port = "replay"

    def __init__(self):
        self.lines = deque(["BOOT"])
        self.writes = []
        self.replies = {
            "VER": ["VER fw=1.0.224 model=035"],
            "PING": ["STATE seq=1 busy=0 film=YES drops=0"],
            "FORMAT": ["FORMAT=HALF"],
            "JOGSPD": ["JOGSPD=120"],
            "MOVESPD": ["MOVESPD=600 eject=900"],
            "SLEEP": ["SLEEP sec=120"],
            "FIXFEED": ["FIXFEED=1 pitch=19"],
            "IDLE": ["IDLE=OFF"],
            "IDLERGB": ["IDLERGB=10,20,30"],
        }
        self.written = threading.Event()

    @property
    def in_waiting(self):
        return len(self.lines)

    def write(self, data):
        command = data.decode().strip()
        self.writes.append(command)
        self.lines.extend(self.replies.get(command, ["FILMCFG ok"] if command.startswith("FILMCFG") else ["OK"]))
        self.written.set()

    def readline(self):
        if self.lines:
            return (self.lines.popleft() + "\r\n").encode()
        time.sleep(0.005)
        return b""

    def reset_input_buffer(self):
        pass

    def close(self):
        self.is_open = False


@pytest.fixture
def replay(monkeypatch):
    class NoThread:
        def __init__(self, **kwargs):
            pass

        def start(self):
            pass

        def join(self, **kwargs):
            pass

    monkeypatch.setattr(
        lento_dock,
        "threading",
        SimpleNamespace(
            Thread=NoThread,
            Lock=threading.Lock,
            RLock=threading.RLock,
            local=threading.local,
            current_thread=threading.current_thread,
        ),
    )
    monkeypatch.setattr(lento_dock, "time", SimpleNamespace(monotonic=time.monotonic, sleep=lambda _: None))
    serial = ReplaySerial()
    driver = LentoDock(serial_obj=serial)
    serial.writes.clear()
    yield driver, serial
    driver.close()


def run_in_thread(call):
    result = []

    def run():
        try:
            call()
            result.append("done")
        except Exception as exc:
            result.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, result


def wait_command(serial, prefix):
    deadline = time.monotonic() + 1
    while not any(c.startswith(prefix) for c in serial.writes):
        assert time.monotonic() < deadline
        serial.written.wait(0.01)
        serial.written.clear()


def test_stop_interrupts_long_move_reply(replay):
    driver, serial = replay
    serial.replies["MOVEBL 19.00 600"] = []
    thread, result = run_in_thread(lambda: driver.move_mm(19))
    wait_command(serial, "MOVEBL")
    started = time.monotonic()
    driver.stop_motion()
    thread.join(0.5)
    assert time.monotonic() - started < 0.5
    assert not thread.is_alive()
    assert isinstance(result[0], RuntimeError)
    assert "stopped" in str(result[0])
    assert serial.writes[-1] == "MOTORSTOP"


@pytest.mark.parametrize(
    "command,event,call",
    [
        ("WINCLEAR", "WINCLEAR OK steps=120", "clear_window"),
        ("SCAN", "BORDER right=3", "find_next_border"),
    ],
)
def test_ack_does_not_complete_motion(replay, command, event, call):
    driver, serial = replay
    thread, result = run_in_thread(getattr(driver, call))
    wait_command(serial, command)
    thread.join(0.04)
    assert thread.is_alive(), "a generic OK is not a completed move"
    serial.lines.append(event)
    thread.join(1)
    assert result == ["done"]
    assert serial.writes[-1] == "PING"


def test_tail_limit_is_not_reported_as_cleared(replay):
    driver, serial = replay
    serial.replies["WINCLEAR"] = ["OK", "WINCLEAR LIMIT steps=120"]
    with pytest.raises(RuntimeError, match="travel limit"):
        driver.clear_window()


@pytest.mark.parametrize("film", ["0", "1"])
def test_unhomed_tail_uses_eject_only_after_gate_is_empty(replay, film):
    driver, serial = replay
    serial.replies["WINCLEAR"] = ["OK", "WINCLEAR LIMIT steps=0 (no home)"]
    serial.replies["PING"] = [f"STATE seq=1 busy=0 film={film} home=0"]
    if film == "1":
        with pytest.raises(RuntimeError, match="travel limit"):
            driver.clear_window()
        assert "EJECT" not in serial.writes
    else:
        driver.clear_window()
        assert "EJECT" in serial.writes
        assert "WINCLEAR" not in serial.writes


def test_legacy_unhomed_reply_falls_back_to_eject_with_empty_gate(replay):
    driver, serial = replay
    serial.replies["WINCLEAR"] = ["OK", "WINCLEAR LIMIT steps=0 (no home)"]
    serial.replies["PING"] = ["STATE seq=1 busy=0 film=0"]
    driver.clear_window()
    assert "WINCLEAR" in serial.writes and "EJECT" in serial.writes


def test_unhomed_tail_rejects_failed_eject(replay):
    driver, serial = replay
    serial.replies["WINCLEAR"] = ["OK", "WINCLEAR LIMIT steps=0 (no home)"]
    serial.replies["PING"] = ["STATE seq=1 busy=0 film=0 home=0"]
    serial.replies["EJECT"] = ["ERR"]
    with pytest.raises(RuntimeError, match="rejected EJECT"):
        driver.clear_window()


def test_cancel_before_tail_write_never_moves(replay):
    driver, serial = replay
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(RuntimeError, match="stopped"):
        driver.clear_window(cancel=cancel)
    assert "WINCLEAR" not in serial.writes


@pytest.mark.parametrize(
    "line",
    [
        "STATE seq=4 busy=0 drops=0",
        "STATE seq=2 busy=0 drops=1",
        "boot fw=1.0.224 reason=watchdog",
        "UART1 OK",
    ],
)
def test_reset_or_missing_telemetry_stops_and_requires_explicit_recovery(replay, line):
    driver, serial = replay
    driver._frame_index = 4
    driver._dispatch(line)
    assert driver.needs_sync
    assert driver.settings == {}
    assert not driver._on
    assert serial.writes[-1] == "MOTORSTOP"
    with pytest.raises(RuntimeError, match="reconnect"):
        driver.set_color(255, 0, 0)
    with pytest.raises(RuntimeError, match="reconnect"):
        driver.move_mm(1)
    driver.resync()
    assert not driver.needs_sync
    assert driver.settings["move"] == 600
    assert not any(c.startswith(("MOVEBL", "INSERT", "SCAN", "CONT 1")) for c in serial.writes)


def test_readbacks_drive_pitch_and_speed(replay):
    driver, serial = replay
    assert driver.pitch_mm == 19
    assert driver.settings["rgb"] == (10, 20, 30)
    driver.advance()
    assert "MOVEBL 19.00 600" in serial.writes
    serial.replies["FIXFEED"] = ["FIXFEED=0 pitch=70"]
    serial.replies["FORMAT"] = ["FORMAT=FULL"]
    serial.replies["MOVESPD"] = ["MOVESPD=750 eject=900"]
    driver.read_settings()
    assert driver.pitch_mm == 38
    driver.advance()
    assert "MOVEBL 38.00 750" in serial.writes


def test_named_state_format_survives_numeric_format_reply(replay):
    driver, serial = replay
    serial.replies["FORMAT"] = ["FORMAT=0"]
    driver.state["fmt"] = "FULL"
    assert driver.read_settings()["format"] == "FULL"


def test_observed_224_speed_and_fixed_pitch_readbacks(replay):
    driver, serial = replay
    serial.replies["FORMAT"] = ["ERR"]
    serial.replies["MOVESPD"] = ["MOVESPD=2700 eject=2700"]
    serial.replies["FIXFEED"] = ["FIXFEED=1 pitch=3800 fmt=FULL"]
    driver.state["fmt"] = "FULL"
    values = driver.read_settings()
    assert values["pitch_mm"] == 38
    driver.advance()
    assert "MOVEBL 38.00 2700" in serial.writes


def test_unknown_speed_and_wrong_model_format_do_not_move(replay):
    driver, serial = replay
    serial.replies["MOVESPD"] = ["OK"]
    driver.read_settings()
    with pytest.raises(RuntimeError, match="speed unavailable"):
        driver.move_mm(1)
    with pytest.raises(ValueError, match="not supported"):
        driver.format("6X7")
    assert not any(c.startswith("MOVEBL") for c in serial.writes)


def test_silent_serial_is_reported_even_without_io_exception(replay, monkeypatch):
    driver, serial = replay
    events = []
    driver._last_rx = time.monotonic() - 16
    monkeypatch.setattr(driver, "_readline", lambda timeout: "")

    def received(event):
        events.append(event.kind)
        driver._closed = True

    driver.set_event_callback(received)
    driver._event_loop()
    assert events == ["state_lost"]
    assert driver.needs_sync
    assert "MOTORSTOP" in serial.writes


def test_full_synthetic_roll_trace_keeps_events_ordered(replay):
    driver, serial = replay
    events = []
    driver.set_event_callback(lambda event: events.append(event.kind))
    serial.replies["INSERT"] = ["OK", "STATE seq=2 busy=1 film=YES drops=0"]
    serial.replies["PING"] = ["STATE seq=3 busy=0 film=YES drops=0"]
    driver.insert()
    for line in ("SCANACK", "PAUSE 1", "PAUSE 0", "SCANSTOP", "ROLLEND frames=2"):
        driver._dispatch(line)
    serial.replies["WINCLEAR"] = ["OK", "WINCLEAR OK steps=120"]
    driver.clear_window()
    assert events == ["scan", "pause", "pause", "scan_stop", "roll_end", "window_cleared"]
    assert driver.next_dock_event("pause", 0.01).fields["value"] == "1"
    assert driver.next_dock_event("pause", 0.01).fields["value"] == "0"


def test_dock_discovery_precedes_scanlight_probe_that_raises(monkeypatch):
    from negpy.infrastructure.capture import factory

    monkeypatch.setattr(factory, "discover_dock", lambda: "/dev/cu.usbserial-310")

    def missing_scanlight():
        raise RuntimeError("No Pico found")

    monkeypatch.setattr(factory, "discover_scanlight", missing_scanlight)
    assert factory.discover_light() == "/dev/cu.usbserial-310"


@pytest.mark.parametrize("reply,expected", [("FILMIN raw=1702 film=YES", True), ("FILMIN raw=42 film=NO", False)])
def test_film_presence_reads_explicit_sensor_value(replay, reply, expected):
    driver, serial = replay
    serial.replies["PING"] = ["STATE seq=1 busy=0"]
    serial.replies["FILMIN"] = [reply]
    assert driver.film_present() is expected


@pytest.mark.parametrize("reply", ["OK", "FILMIN raw=42", "FILMIN film=?"])
def test_unknown_presence_never_means_an_empty_roll(replay, reply):
    driver, serial = replay
    serial.replies["PING"] = ["STATE seq=1 busy=0"]
    serial.replies["FILMIN"] = [reply]
    with pytest.raises(RuntimeError, match="presence"):
        driver.film_present()


@pytest.mark.parametrize("film,expected", [(0, False), (1, True)])
def test_modern_presence_overrides_uncalibrated_legacy_sensor(replay, film, expected):
    driver, serial = replay
    serial.replies["PING"] = [f"STATE seq=1 busy=0 film={film} home=0"]
    serial.replies["FILMIN"] = ["FILMIN raw=3142 film=YES mode=legacy air=0 delta=50"]
    assert driver.film_present() is expected
    assert "FILMIN" not in serial.writes
