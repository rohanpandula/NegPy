"""Lento Dock driver protocol tests (fake serial, no hardware)."""

import time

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
        if command.startswith("VER"):
            self.lines = ["VER fw=1.0.224 model=35 mcu=STM32"]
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


def test_set_color_arms_continuous_once_then_only_changes_rgb():
    dock, serial = make_dock()
    dock.set_color(255, 0, 0)
    assert "EXPMODE CONT" in serial.commands
    assert "CONTRGB 1000 0 0" in serial.commands
    assert "CONT 1 100" in serial.commands
    serial.commands.clear()
    dock.set_color(0, 128, 0)
    assert serial.commands == ["CONTRGB 0 501 0"]
    dock.close()
    assert "CONT 0" in serial.commands
    assert serial.closed


def test_off_is_idempotent_and_advance_waits_for_settle():
    dock, serial = make_dock()
    dock.set_color(0, 0, 255)
    dock.advance()
    assert "FRAME NEXT" in serial.commands
    # advance polls until busy clears
    assert any(c == "PING" for c in serial.commands)
    dock.off()
    dock.off()
    assert serial.commands.count("CONT 0") == 1


def test_white_overrides_channels():
    dock, serial = make_dock()
    dock.set_color(10, 20, 30, w=255)
    assert "CONTRGB 1000 1000 1000" in serial.commands


def test_frame_position_parses_and_goto():
    dock, serial = make_dock()
    serial.lines = []
    dock.goto_frame(3)
    assert "FRAME GOTO 3" in serial.commands

    original = serial.write

    def with_frames(raw):
        original(raw)
        if b"FRAME ?" in raw:
            serial.lines = ["FRAME idx=3 count=36", "OK"]

    serial.write = with_frames
    assert dock.frame_position() == (3, 36)


def test_format_and_stop_commands():
    dock, serial = make_dock()
    dock.format("HALF")
    dock.stop()
    assert "FORMAT HALF" in serial.commands
    assert "STOP" in serial.commands


def test_nudge_uses_absolute_position():
    dock, serial = make_dock()
    serial.lines = []

    original = serial.write

    def with_pos(raw):
        original(raw)
        if b"POS?" in raw:
            serial.lines = ["POS steps=28 mm=1.00"]
        elif b"MOVEBL" in raw:
            serial.lines = ["OK"]
        elif b"PING" in raw:
            serial.lines = ["STATE link=1 state=IDLE busy=0"]
        else:
            serial.lines = ["OK"]

    serial.write = with_pos
    dock.nudge_mm(0.1)
    assert "MOVEBL 1.10 2000" in serial.commands
