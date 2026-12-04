"""Lento Dock exposure-sequence tests: commands, SEQSHOT gating and restore.

No hardware: a scripted serial stands in for the Dock and a fake light/camera
stand in for the service's dependencies. Reader and hold threads are disabled
so command order and call counts are deterministic.
"""

from collections import deque
from pathlib import Path
from typing import Optional

import pytest

from negpy.infrastructure.capture import lento_transport as lento_dock
from negpy.infrastructure.capture.base import CaptureSettings
from negpy.infrastructure.capture.lento_transport import LentoDock
from negpy.services.capture.service import CaptureService


class FakeSerial:
    """Replies OK to every command and lets tests push unsolicited events."""

    def __init__(self) -> None:
        self.writes: list[str] = []
        self.pending: deque[str] = deque(["BOOT LentoDock"])

    def push(self, *lines: str) -> None:
        self.pending.extend(lines)

    def write(self, data: bytes) -> int:
        command = data.decode("ascii").strip()
        self.writes.append(command)
        if command.startswith("VER"):
            self.pending.append("VER fw=1.0.224 model=1200")
        elif command.startswith("FILMCFG"):
            self.pending.append("FILMCFG ok")
        elif command.startswith("PING"):
            self.pending.append("STATE link=1 busy=0")
        else:
            self.pending.append("OK")
        return len(data)

    def readline(self) -> bytes:
        if not self.pending:
            return b""
        return (self.pending.popleft() + "\r\n").encode("ascii")

    def reset_input_buffer(self) -> None:
        pass


class _NoThread:
    def __init__(self, target=None, name=None, daemon=None) -> None:
        self.target = target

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


def test_prepare_sequence_orders_commands_and_sets_hold_microseconds(dock) -> None:
    driver, serial = dock
    serial.writes.clear()

    driver.prepare_sequence((255, 128, 0), hold_s=5.5)

    assert serial.writes == [
        "CONTRGB 1000 501 0",
        "CONT 1 2000",
        "SHUTTER TETHER",
        "TRT 5500000 5500000 5500000",
        "EXPMODE SEQ",
    ]
    # TRT is the third logical step and must carry the hold in microseconds,
    # not the 5.5 seconds the caller passed.
    tr_index = serial.writes.index("TRT 5500000 5500000 5500000")
    assert serial.writes.index("CONTRGB 1000 501 0") < tr_index < serial.writes.index("EXPMODE SEQ")


def test_next_shot_waits_for_the_matching_seqshot(dock) -> None:
    driver, _serial = dock
    driver._dispatch("BORDER left")
    driver._dispatch("SEQSHOT G")

    assert driver.next_shot(0.1) == "G"
    # The unrelated border survives for the auto-roll consumer.
    assert driver.next_dock_event("border", 0.1).raw == "BORDER left"


def test_next_shot_times_out_without_seqshot(dock) -> None:
    driver, _serial = dock
    with pytest.raises(TimeoutError):
        driver.next_shot(0.01)


def test_end_sequence_restores_cont_and_shutter(dock) -> None:
    driver, serial = dock
    serial.writes.clear()

    driver.end_sequence()

    assert serial.writes == ["EXPMODE CONT", "SHUTTER JACK", "CONTRGB 0 0 0", "CONT 0"]


def _settings(tmp_path: Path, *, firmware_sync: bool = True) -> CaptureSettings:
    return CaptureSettings(
        roll_name="Roll01",
        frame_number=1,
        output_folder=str(tmp_path),
        levels=(255, 128, 0),
        settle_s=0.4,
        inter_exposure_delay_s=0.0,
        min_raw_bytes=1,
        shutters=("1/100", "1/50", "1/25"),
        firmware_sync=firmware_sync,
    )


class FakeSequencedLight:
    supports_sequence = True

    def __init__(self, channels: tuple[str, str, str] = ("R", "G", "B")) -> None:
        self.channels = list(channels)
        self.prepared: list[tuple[tuple[int, int, int], float]] = []
        self.fired = 0
        self.shots = 0
        self.ends = 0
        self.off_count = 0
        self.set_color_calls: list[tuple[int, int, int]] = []

    def prepare_sequence(self, levels, hold_s=5.0) -> None:
        self.prepared.append((levels, hold_s))

    def fire_sequence(self) -> None:
        self.fired += 1

    def next_shot(self, timeout=8.0) -> str:
        self.shots += 1
        return self.channels.pop(0)

    def end_sequence(self) -> None:
        self.ends += 1

    def set_color(self, r: int, g: int, b: int) -> None:
        self.set_color_calls.append((r, g, b))

    def off(self) -> None:
        self.off_count += 1


class FakeCamera:
    def __init__(self, fail_on: Optional[int] = None) -> None:
        self.captures: list[str] = []
        self.fail_on = fail_on

    def capture(self, out_path: str, shutter=None, iso=None, aperture=None) -> str:
        self.captures.append(out_path)
        if self.fail_on is not None and len(self.captures) == self.fail_on:
            raise RuntimeError("camera fell over")
        Path(out_path).write_bytes(b"x")
        return out_path

    def close(self) -> None:
        pass


def test_sequence_branch_captures_once_per_seqshot_without_settle_calls(tmp_path) -> None:
    light = FakeSequencedLight()
    camera = FakeCamera()
    sleeps: list[float] = []
    service = CaptureService(light, camera, sleep=sleeps.append)

    result = service.capture_triplet(_settings(tmp_path))

    assert len(camera.captures) == 3
    assert {Path(path).name for path in result.paths} == {
        "Roll01_Frame001_R.raw",
        "Roll01_Frame001_G.raw",
        "Roll01_Frame001_B.raw",
    }
    assert light.prepared == [((255, 128, 0), 6.94)]
    assert light.fired == 1
    assert light.shots == 3
    assert light.ends == 1
    assert light.set_color_calls == []
    # Only the inter-exposure sleeps remain on the host; no settle wait.
    assert sleeps and all(delay == 0.0 for delay in sleeps)
    assert tmp_path.joinpath("Roll01_Frame001_R.raw").exists()
    assert tmp_path.joinpath("Roll01_Frame001_G.raw").exists()
    assert tmp_path.joinpath("Roll01_Frame001_B.raw").exists()


def test_sequence_branch_restores_dock_when_capture_fails(tmp_path) -> None:
    light = FakeSequencedLight()
    camera = FakeCamera(fail_on=2)
    service = CaptureService(light, camera, sleep=lambda _s: None)

    with pytest.raises(RuntimeError):
        service.capture_triplet(_settings(tmp_path))

    assert len(camera.captures) == 2
    assert light.ends == 1
    assert light.off_count == 1


def test_without_firmware_sync_settle_and_set_color_still_run(tmp_path) -> None:
    light = FakeSequencedLight()
    camera = FakeCamera()
    sleeps: list[float] = []
    service = CaptureService(light, camera, sleep=sleeps.append)

    service.capture_triplet(_settings(tmp_path, firmware_sync=False))

    assert light.prepared == []
    assert light.fired == 0 and light.shots == 0
    assert len(light.set_color_calls) == 3
    assert sleeps.count(0.4) == 3
    assert light.ends == 0


def test_sequence_hold_includes_longest_shutter(tmp_path):
    from dataclasses import replace

    light = FakeSequencedLight()
    service = CaptureService(light, FakeCamera(), sleep=lambda _: None)
    settings = replace(_settings(tmp_path), shutters=("1", "10", "2"), inter_exposure_delay_s=0.3)
    service.capture_triplet(settings)
    assert light.prepared[0][1] == pytest.approx(17.2)


def test_sequence_overrun_does_not_publish_partial_triplet(tmp_path, monkeypatch):
    from negpy.services.capture import service as service_module

    light = FakeSequencedLight()
    camera = FakeCamera()
    original = camera.capture
    clock = [0.0]

    def slow_capture(*args, **kwargs):
        clock[0] += 20
        return original(*args, **kwargs)

    camera.capture = slow_capture
    monkeypatch.setattr(service_module, "time", type("Clock", (), {"perf_counter": staticmethod(lambda: clock[0])}))
    service = CaptureService(light, camera, sleep=lambda _: None)
    with pytest.raises(RuntimeError, match="exceeded"):
        service.capture_triplet(_settings(tmp_path))
    assert list(tmp_path.glob("*.raw")) == []
    assert light.ends == 1


class HoldingCamera(FakeCamera):
    def __init__(self) -> None:
        super().__init__()
        self.holds: list[bool] = []

    def hold_preview(self, hold: bool) -> None:
        self.holds.append(hold)


def test_a_sequenced_triplet_still_parks_live_view_and_releases_it(tmp_path) -> None:
    # The sequenced branch has a local `hold` of its own, the Dock's hold time in seconds.
    camera = HoldingCamera()

    CaptureService(FakeSequencedLight(), camera, sleep=lambda _s: None).capture_triplet(_settings(tmp_path))

    assert camera.holds == [True, False]
