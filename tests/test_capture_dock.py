"""Lento Dock driver protocol tests (fake serial, no hardware)."""

import time

import pytest

from negpy.infrastructure.capture.lento_dock import LentoDock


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
