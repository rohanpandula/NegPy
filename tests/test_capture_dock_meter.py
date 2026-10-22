"""DockBaseMeter tests: fake light/camera and a monkeypatched calibration solve, no hardware."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from negpy.services.capture import dock_meter
from negpy.services.capture.calibration import Roi
from negpy.services.capture.dock_meter import (
    DEFAULT_ROI,
    SETTLE_S,
    DockBaseMeter,
    DockMeterBusy,
)
from negpy.services.capture.service import CaptureError


class FakeLight:
    def __init__(self, busy: str = "0") -> None:
        self.state = {"busy": busy}
        self.commands: list[str] = []
        self.colors: list[tuple[int, int, int]] = []

    def set_color(self, r: int = 0, g: int = 0, b: int = 0, w: int = 0) -> None:
        self.colors.append((r, g, b))

    def command(self, command: str) -> None:
        self.commands.append(command)


class FakeCamera:
    def __init__(self, supports: bool | None = None) -> None:
        if supports is not None:
            self.supports_single_capture = supports

    def capture(self) -> None:
        pass


def channel(name: str, level: int, shutter: str, signal: float, clip: float) -> SimpleNamespace:
    return SimpleNamespace(channel=name, level=level, shutter=shutter, signal=signal, target=900, clip_fraction=clip)


def fake_result(levels=(40, 80, 120), shutter="0.4", single=True) -> SimpleNamespace:
    return SimpleNamespace(
        levels=levels,
        shutters=(shutter, shutter, shutter),
        channels={
            "R": channel("R", levels[0], shutter, 901.0, 0.0),
            "G": channel("G", levels[1], shutter, 899.0, 0.01),
            "B": channel("B", levels[2], shutter, 900.0, 0.02),
        },
        single_capture=single,
    )


class FakeService:
    """Stands in for CalibrationService; pinned failures are raised on the calls they name."""

    instances: list["FakeService"] = []

    def __init__(self, light, camera, demosaic, **kwargs) -> None:
        self.light = light
        self.camera = camera
        self.demosaic = demosaic
        self.kwargs = kwargs
        self.calls: list[dict] = []
        self.failures: list[BaseException] = []
        FakeService.instances.append(self)

    def calibrate(self, roi: Roi, scratch_path: str, **kwargs):
        self.calls.append({"roi": roi, "scratch_path": scratch_path, **kwargs})
        if kwargs.get("cancel") is not None and kwargs["cancel"].is_set():
            raise RuntimeError("calibration cancelled")
        if self.failures:
            raise self.failures.pop(0)
        if kwargs.get("progress") is not None:
            kwargs["progress"](1.0, "done")
        return fake_result(single=kwargs.get("single_capture", False))


@pytest.fixture
def meter(monkeypatch, tmp_path):
    FakeService.instances.clear()
    monkeypatch.setattr(dock_meter, "CalibrationService", FakeService)
    light = FakeLight()
    item = DockBaseMeter(
        light, FakeCamera(), lambda path: None, str(tmp_path / "probe.raw"), current_levels=(1, 2, 3), current_shutter="1/125"
    )
    item.light = light
    return item


def test_meters_base_and_returns_corrected_levels(meter, tmp_path):
    result = meter.meter()

    assert result.levels == (40, 80, 120)
    assert result.shutter == "0.4"
    assert result.elapsed >= 0.0
    assert result.signal == {"R": 901.0, "G": 899.0, "B": 900.0}
    assert result.clip == {"R": 0.0, "G": 0.01, "B": 0.02}
    assert result.max_clip == 0.02
    assert result.single_capture is True

    service = FakeService.instances[0]
    assert service.kwargs["settle_s"] == SETTLE_S
    call = service.calls[0]
    assert call["roi"] == DEFAULT_ROI
    assert call["scratch_path"] == str(tmp_path / "probe.raw")
    assert call["start_levels"] == (1, 2, 3)
    assert call["start_shutter"] == "1/125"
    assert call["single_capture"] is True


def test_puts_the_panel_in_continuous_mode_then_dark(meter):
    meter.meter()

    assert meter.light.colors == [(1, 2, 3)]
    assert meter.light.commands == ["EXPMODE CONT", "CONTHOLD 1", "CONTHOLD 0"]


def test_cancel_leaves_the_panel_dark(meter):
    cancel = threading.Event()
    cancel.set()

    with pytest.raises(RuntimeError, match="cancelled"):
        meter.meter(cancel=cancel)

    assert meter.light.commands[-1] == "CONTHOLD 0"


def test_cancel_error_while_calibrating_still_blanks(meter):
    cancel = threading.Event()
    cancel.set()

    class CancelService(FakeService):
        def calibrate(self, roi, scratch_path, **kwargs):
            raise RuntimeError("calibration cancelled")

    dock_meter.CalibrationService = CancelService  # type: ignore[assignment]

    with pytest.raises(RuntimeError, match="cancelled"):
        meter.meter(cancel=cancel)

    assert meter.light.commands[-1] == "CONTHOLD 0"


def test_busy_motion_refuses_without_touching_the_panel(monkeypatch):
    monkeypatch.setattr(dock_meter, "CalibrationService", FakeService)
    light = FakeLight(busy="1")
    item = DockBaseMeter(light, FakeCamera(), lambda path: None, "probe.raw")

    with pytest.raises(DockMeterBusy):
        item.meter()

    assert light.commands == []
    assert light.colors == []


@pytest.mark.parametrize("busy", ["true", "TRUE", "yes"])
def test_busy_guard_accepts_firmware_truthy_spellings(monkeypatch, busy):
    monkeypatch.setattr(dock_meter, "CalibrationService", FakeService)
    item = DockBaseMeter(FakeLight(busy=busy), FakeCamera(), lambda path: None, "probe.raw")

    with pytest.raises(DockMeterBusy):
        item.meter()


def test_panel_dark_even_when_the_solve_explodes(meter):
    class BoomService(FakeService):
        def calibrate(self, roi, scratch_path, **kwargs):
            raise ValueError("solver bug")

    dock_meter.CalibrationService = BoomService  # type: ignore[assignment]

    with pytest.raises(ValueError):
        meter.meter()

    assert meter.light.commands[-1] == "CONTHOLD 0"


def test_retries_once_on_a_transient_capture_error(meter):
    seen: list[int] = []

    class FlakyService(FakeService):
        def calibrate(self, roi, scratch_path, **kwargs):
            seen.append(1)
            if len(seen) == 1:
                raise CaptureError("usb hiccup")
            return super().calibrate(roi, scratch_path, **kwargs)

    dock_meter.CalibrationService = FlakyService  # type: ignore[assignment]

    result = meter.meter()

    assert result.levels == (40, 80, 120)
    assert len(FakeService.instances) == 2
    assert meter.light.commands[-1] == "CONTHOLD 0"


def test_no_retry_when_the_capture_error_coincides_with_cancel(meter):
    class CancellingService(FakeService):
        def calibrate(self, roi, scratch_path, **kwargs):
            self.calls.append(kwargs)
            kwargs["cancel"].set()
            raise CaptureError("unplugged")

    dock_meter.CalibrationService = CancellingService  # type: ignore[assignment]

    with pytest.raises(CaptureError):
        meter.meter(cancel=threading.Event())

    assert len(FakeService.instances) == 1
    assert meter.light.commands[-1] == "CONTHOLD 0"


def test_uses_a_supplied_roi(meter):
    roi = Roi(0.4, 0.4, 0.2, 0.2)
    item = DockBaseMeter(meter.light, FakeCamera(), lambda path: None, "probe.raw", roi=roi)
    item.meter()

    assert FakeService.instances[-1].calls[0]["roi"] == roi


def test_unsupported_single_capture_falls_back_to_per_channel(meter):
    item = DockBaseMeter(meter.light, FakeCamera(supports=False), lambda path: None, "probe.raw")
    item.meter()

    assert FakeService.instances[-1].calls[0]["single_capture"] is False
