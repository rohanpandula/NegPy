"""One-click film-base metering for the Lento Dock.

Meters the clear base under the enlarger, all three LEDs lit together, and hands back the
exposure that puts it on the ETTR target. The exposure solve already exists in
`CalibrationService`; this module only owns the Dock-specific choreography: refuse while the
transport is moving, put the panel in continuous mode for the run, and always leave it dark.

Qt-free and injectable so the hardware-free tests can drive it with fakes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from negpy.infrastructure.capture.base import Camera, LightSource
from negpy.kernel.system.logging import get_logger
from negpy.services.capture.calibration import (
    SHUTTER_CANDIDATES,
    REFERENCE_LEVELS,
    REFERENCE_SHUTTER,
    TARGET_FRACTION,
    CalibrationService,
    DemosaicFn,
    Roi,
)
from negpy.services.capture.service import CaptureError

logger = get_logger(__name__)

SETTLE_S = 0.15
# The central half of the frame: the patch the operator aims at the clear base.
DEFAULT_ROI = Roi(0.25, 0.25, 0.5, 0.5)
BUSY_VALUES = frozenset({"1", "true", "yes", "on"})


class DockMeterBusy(RuntimeError):
    """The Dock transport is moving, so the panel must not be re-lit underneath it."""


class DockMeterUnsupported(RuntimeError):
    """The rig cannot meter the base in one exposure."""


@dataclass(frozen=True)
class DockMeterResult:
    """A successful base meter — levels for all three LEDs lit together at one shutter."""

    levels: tuple[int, int, int]
    shutter: str
    elapsed: float
    signal: dict[str, float] = field(default_factory=dict)
    clip: dict[str, float] = field(default_factory=dict)
    target: int = 0
    single_capture: bool = True

    @property
    def max_clip(self) -> float:
        return max(self.clip.values(), default=0.0)


def _busy(light: LightSource) -> bool:
    state = getattr(light, "state", None) or {}
    return str(state.get("busy", "0")).strip().lower() in BUSY_VALUES


def _send(light: LightSource, command: str) -> None:
    """Write a raw Dock command, preferring a public hook and falling back to the driver's."""
    public = getattr(light, "command", None)
    if callable(public):
        public(command)
        return
    private = getattr(light, "_request", None)
    if callable(private):
        private(command)


def supports_single_capture(light: LightSource, camera: Camera) -> bool:
    """Whether this rig can expose the base with every LED lit at once.

    An explicit capability flag on either side wins; otherwise the protocol methods the
    single-capture solve needs are enough to try it.
    """
    for side in (light, camera):
        flag = getattr(side, "supports_single_capture", None)
        if flag is not None:
            return bool(flag)
    return callable(getattr(light, "set_color", None)) and callable(getattr(camera, "capture", None))


def _position(light: object) -> float | None:
    value = getattr(light, "position_mm", None)
    try:
        return float(value() if callable(value) else value)
    except (TypeError, ValueError):
        return None


class DockBaseMeter:
    """Meters the base on the Dock and returns the corrected RGB LED levels."""

    def __init__(
        self,
        light: LightSource,
        camera: Camera,
        demosaic: DemosaicFn,
        scratch_path: str,
        *,
        current_levels: tuple[int, int, int] = REFERENCE_LEVELS,
        current_shutter: str = REFERENCE_SHUTTER,
        roi: Roi = DEFAULT_ROI,
        target_fraction: float = TARGET_FRACTION,
        candidates: tuple[str, ...] = (),
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._light = light
        self._camera = camera
        self._demosaic = demosaic
        self._scratch_path = scratch_path
        self._current_levels = tuple(int(v) for v in current_levels)
        self._current_shutter = current_shutter
        self._roi = roi
        self._target_fraction = target_fraction
        self._candidates = tuple(candidates)
        self._sleep = sleep
        self._clock = clock

    def _service(self) -> CalibrationService:
        return CalibrationService(
            self._light,
            self._camera,
            self._demosaic,
            sleep=self._sleep,
            settle_s=SETTLE_S,
        )

    def _light_panel(self) -> None:
        """Continuous exposure with the panel on, ready for repeated probes."""
        self._light.set_color(*self._current_levels)
        _send(self._light, "EXPMODE CONT")
        # `CONT 1 1000` also parks the carriage at a fixed continuous position and
        # would yank the centred rebate out of the gate. `CONTHOLD` keeps the panel
        # driven where it already is.
        _send(self._light, "CONTHOLD 1")

    def _dark_panel(self) -> None:
        """Always the last thing a run does, including after a cancel or a failure."""
        try:
            _send(self._light, "CONTHOLD 0")
        except Exception:  # a dead panel must not mask the run's own outcome
            logger.warning("dock meter: could not blank the panel", exc_info=True)

    def meter(self, cancel=None, progress=None) -> DockMeterResult:
        """Run one base meter. `cancel` is a `threading.Event`; `progress(frac, message)` is
        forwarded to the calibration solve."""
        if _busy(self._light):
            raise DockMeterBusy("the Dock is moving; wait for it to settle before metering the base")

        started = self._clock()
        start_mm = _position(self._light)
        logger.info("dock meter start: position=%s mm", start_mm)
        attempts = 2  # one transient CaptureError is retried
        try:
            for attempt in range(1, attempts + 1):
                self._light_panel()
                try:
                    result = self._service().calibrate(
                        self._roi,
                        self._scratch_path,
                        start_levels=self._current_levels,
                        start_shutter=self._current_shutter,
                        target_fraction=self._target_fraction,
                        candidates=self._candidates or SHUTTER_CANDIDATES,
                        progress=progress,
                        cancel=cancel,
                        single_capture=supports_single_capture(self._light, self._camera),
                    )
                except CaptureError:
                    if attempt == attempts:
                        raise
                    logger.info("dock meter: transient capture error, retrying once")
                    if cancel is not None and cancel.is_set():
                        raise
                    continue
                return DockMeterResult(
                    levels=result.levels,
                    shutter=result.shutters[0],
                    elapsed=self._clock() - started,
                    signal={ch: c.signal for ch, c in result.channels.items()},
                    clip={ch: c.clip_fraction for ch, c in result.channels.items()},
                    target=next(iter(result.channels.values())).target if result.channels else 0,
                    single_capture=result.single_capture,
                )
            raise AssertionError("unreachable")  # pragma: no cover - the loop always returns or raises
        finally:
            logger.info(
                "dock meter end: position=%s mm (moved %s mm)",
                _position(self._light),
                None if start_mm is None or _position(self._light) is None else round(float(_position(self._light)) - float(start_mm), 2),
            )
            self._dark_panel()
