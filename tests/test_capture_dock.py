"""Lento Dock driver protocol tests (fake serial, no hardware)."""

import time

import pytest

from negpy.infrastructure.capture.lento_transport import LentoDock


class FakeSerial:
    port = "/dev/cu.usbserial-test"
    is_open = True

    def __init__(self):
        self.commands = []
        self.lines = ["LENTO DOCK boot", "VER fw=1.0.224 model=35 mcu=STM32", "OK"]
        self.ping_busy = 0
        self.closed = False

    def write(self, raw):
        command = raw.decode().strip()
        self.commands.append(command)
        if command.startswith("FILMCFG"):
            self.lines = ["FILMCFG rollpresence=1 autoalign=0 startcal=0"]
        elif command.startswith("VER"):
            self.lines = ["VER fw=1.0.224 model=35 mcu=STM32"]
        elif command == "MOVESPD":
            self.lines = ["MOVESPD=600 eject=900"]
        elif command.startswith("PING"):
            if self.ping_busy:
                self.ping_busy -= 1
            busy = "1" if self.ping_busy else "0"
            self.lines = [f"STATE link=1 mode=SEMI state=IDLE busy={busy} expmode=CONT frame=-1"]
        elif command.startswith("FRAME NEXT"):
            self.ping_busy = 2
            self.lines = ["OK"]
        else:
            self.lines = ["OK"]

    def readline(self):
        if self.lines:
            return (self.lines.pop(0) + "\n").encode()
        time.sleep(0.001)
        return b""

    def reset_input_buffer(self):
        pass

    def close(self):
        self.closed = True


def make_dock():
    serial = FakeSerial()
    dock = LentoDock("/dev/cu.usbserial-test", serial_obj=serial)
    serial.commands.clear()
    return dock, serial


def test_set_color_keeps_the_program_armed_and_only_changes_rgb():
    dock, serial = make_dock()
    dock.set_color(255, 0, 0)
    assert "CONTRGB 1000 0 0" in serial.commands
    assert "CONT 1 100" not in serial.commands
    serial.commands.clear()
    dock.set_color(0, 128, 0)
    assert "EXPMODE CONT" not in serial.commands
    assert serial.commands == ["CONTRGB 0 501 0"]
    dock.close()
    assert "CONT 0" in serial.commands
    assert serial.closed


def test_off_is_idempotent_and_advance_waits_for_settle():
    dock, serial = make_dock()
    dock.set_color(0, 0, 255)
    dock.advance()
    assert "MOVEBL 38.00 600" in serial.commands
    # advance polls until busy clears
    assert any(c == "PING" for c in serial.commands)
    dock.off()
    dock.off()
    assert serial.commands.count("CONTRGB 0 0 0") == 1


def test_advance_takes_the_rolls_own_distance_and_still_counts_the_frame():
    dock, serial = make_dock()
    dock.insert()
    serial.commands.clear()
    dock.advance(37.56)
    dock.advance()
    assert [c for c in serial.commands if c.startswith("MOVEBL")] == ["MOVEBL 37.56 600", "MOVEBL 38.00 600"]
    assert dock.frame_position() == (2, 3)


@pytest.mark.parametrize("distance", [0, -38.0, 3.9, 120.1, float("nan"), float("inf")])
def test_advance_refuses_a_distance_the_dock_cannot_use(distance):
    dock, serial = make_dock()
    dock.insert()
    serial.commands.clear()
    with pytest.raises(ValueError):
        dock.advance(distance)
    assert not [c for c in serial.commands if c.startswith("MOVEBL")]
    assert dock.frame_position() == (0, 1)


def test_white_overrides_channels():
    dock, serial = make_dock()
    dock.set_color(10, 20, 30, w=255)
    assert "CONTRGB 1000 1000 1000" in serial.commands


def test_frame_position_tracks_goto():
    dock, serial = make_dock()
    dock.insert()
    dock.goto_frame(3)
    assert "MOVEBL 76.00 600" in serial.commands
    assert dock.frame_position() == (2, 3)


def test_format_and_stop_commands():
    dock, serial = make_dock()
    dock.format("HALF")
    dock.stop()
    assert "FORMAT HALF" in serial.commands
    assert "MOTORSTOP" in serial.commands


def test_nudge_is_a_relative_move():
    dock, serial = make_dock()
    serial.lines = []
    original = serial.write

    def with_move(raw):
        original(raw)
        if b"MOVEBL" in raw:
            serial.lines = ["OK"]
        elif b"PING" in raw:
            serial.lines = ["STATE link=1 state=IDLE busy=0"]
        else:
            serial.lines = ["OK"]

    dock.nudge_mm(0.1)
    assert "MOVEBL 0.10 600" in serial.commands


def test_frame_position_detects_loaded_film_without_moving():
    dock, serial = make_dock()
    original = serial.write

    def with_film(raw):
        original(raw)
        if b"FILMIN" in raw:
            serial.lines = ["FILMIN raw=1700 film=YES"]

    serial.write = with_film
    assert dock.frame_position() == (0, 1)
    assert "MOVEBL" not in serial.commands


class MovingSerial(FakeSerial):
    """A Dock whose motor raises busy `rise_after` PINGs after a move and drops it `busy_polls` PINGs later.

    Only the thread that sent the move is counted: the Dock's own event thread polls too, and its PINGs are not the move's.
    """

    def __init__(self, rise_after=0, busy_polls=2):
        super().__init__()
        self.rise_after, self.busy_polls = rise_after, busy_polls
        self.mover = None
        self.polls = 0  # the mover's PINGs since its MOVEBL

    def write(self, raw):
        import threading

        command = raw.decode().strip()
        if command.startswith("MOVEBL"):
            self.commands.append(command)
            self.lines = ["OK"]
            self.mover, self.polls = threading.current_thread(), 0
        elif command.startswith("PING") and threading.current_thread() is self.mover:
            self.commands.append(command)
            busy = "1" if self.rise_after <= self.polls < self.rise_after + self.busy_polls else "0"
            self.polls += 1
            self.lines = [f"STATE link=1 mode=SEMI state=IDLE busy={busy} expmode=CONT frame=-1"]
        else:
            super().write(raw)


def _timed_dock(monkeypatch, serial):
    """A Dock on `serial` with no background threads, and a list of the sleeps this thread makes.

    The event and hold threads would outlive the test, and the next test that mutes the driver's sleeps would find
    them spinning. The start-up wait is capped, and the sleeps after it are real.
    """
    import threading
    import types

    import negpy.infrastructure.capture.lento_transport as dock_module

    class NoThread:
        def __init__(self, **_kwargs):
            pass

        def start(self):
            pass

        def join(self, **_kwargs):
            pass

    real_time, real_threading = dock_module.time, dock_module.threading
    no_threads = types.SimpleNamespace(
        Thread=NoThread,
        Lock=real_threading.Lock,
        RLock=real_threading.RLock,
        local=real_threading.local,
        current_thread=real_threading.current_thread,
    )
    capped = types.SimpleNamespace(monotonic=real_time.monotonic, sleep=lambda seconds: real_time.sleep(min(seconds, 0.01)))
    monkeypatch.setattr(dock_module, "threading", no_threads)
    monkeypatch.setattr(dock_module, "time", capped)
    try:
        dock = LentoDock("/dev/cu.usbserial-test", serial_obj=serial)
    finally:
        monkeypatch.setattr(dock_module, "time", real_time)
        monkeypatch.setattr(dock_module, "threading", real_threading)
    serial.commands.clear()
    mine, sleeps = threading.current_thread(), []

    def record(seconds):
        if threading.current_thread() is mine:
            sleeps.append(seconds)
        real_time.sleep(seconds)

    monkeypatch.setattr(dock_module, "time", types.SimpleNamespace(monotonic=real_time.monotonic, sleep=record))
    monkeypatch.setattr(dock_module, "MOVE_START_WAIT_S", 0.05)
    return dock, sleeps


def test_a_move_goes_on_as_soon_as_the_motor_reports_busy(monkeypatch):
    serial = MovingSerial(rise_after=0, busy_polls=2)
    dock, sleeps = _timed_dock(monkeypatch, serial)

    dock.nudge_mm(1.0)

    assert serial.polls == 3  # busy at once, busy again, then idle
    assert not {0.2, 0.05} & set(sleeps)  # no fixed wait for the motor to start, old or patched


def test_a_move_waits_for_the_motor_to_start_and_then_to_stop(monkeypatch):
    serial = MovingSerial(rise_after=1, busy_polls=2)
    dock, _ = _timed_dock(monkeypatch, serial)

    dock.nudge_mm(1.0)

    # idle, busy: the motor has started; busy, idle: it has stopped. Reading the idle before the start as the end would be 1 PING.
    assert serial.polls == 4


def test_a_move_too_short_to_see_waits_the_old_time_and_returns(monkeypatch):
    serial = MovingSerial(rise_after=99, busy_polls=0)  # the motor never shows busy
    dock, _ = _timed_dock(monkeypatch, serial)
    before = time.monotonic()

    dock.nudge_mm(0.05)

    assert 0.05 <= time.monotonic() - before < 2.0
    assert "MOVEBL 0.05 600" in serial.commands
