"""Background worker for Scanlight + camera triplet capture. Mirrors ScanWorker.

Owns the live Scanlight serial connection (so the RGB sliders stay responsive)
and one libgphoto2 session, held open across captures and shared with live view.
"""

from negpy.infrastructure.capture.scanlight import ScanlightNotFoundError
from negpy.kernel.system.i18n import mark, tr

import math
import os
import statistics
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Callable, Optional

import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

from negpy.infrastructure.capture.base import CAPTURE_ORDER, BulbRelease, CaptureSettings, Channel
from negpy.infrastructure.capture.factory import open_light
from negpy.infrastructure.capture.gphoto import (
    CameraCapabilities,
    CameraClaimedError,
    CameraUnavailable,
    GphotoCamera,
    LiveViewUnsupported,
    list_cameras,
)
from negpy.infrastructure.capture.lento_transport import LentoDock
from negpy.infrastructure.capture.settings import WhiteCaptureMode
from negpy.kernel.system.config import APP_CONFIG
from negpy.kernel.system.logging import get_logger

from negpy.services.capture.align import (
    find_gap_in_band,
    is_clear_film,
    is_dense_film,
    measure_centered_margins,
    measure_frame_shift,
    measure_shift_2d,
    measure_single_edge_offset,
)
from negpy.services.capture.calibration import (
    CLIP_CEILING,
    REFERENCE_LEVELS,
    REFERENCE_SHUTTER,
    CalibrationExposureError,
    CalibrationService,
    Roi,
    normalize_start_point,
    scan_ladder,
    true_seconds,
)
from negpy.services.capture.presets import framing_levels
from negpy.services.capture.service import CaptureError, CaptureService, capture_single

logger = get_logger(__name__)

# Waits on the Auto Roll path, in seconds. Each is the time a part needs to settle.
_LIGHT_SETTLE_S = 0.35  # live view after a change of light colour, before a frame can be trusted
_NUDGE_SETTLE_S = 0.4  # the film after an Align nudge
_PREVIEW_START_WAIT_S = 1.5  # live view to start streaming
_PREVIEW_FRAME_WAIT_S = 1.5  # one live-view frame to arrive
_HANDOFF_MAX_S = 30.0  # a longer pause between two frames is a pause, not the handoff
_DEFAULT_35MM_PITCH_MM = 37.7
_DEFAULT_GAP_RATIO = 48.0 / 1024.0
_STOP_SHORT_MM = 5.0
_LEADER_SEEK_STEP_MM = 6.0
_LEADER_SEEK_MAX_STEPS = 40
_IMPRINT_OFFSET_MM = 3.5  # shift to expose the leading (left-side) inter-frame data imprint cleanly in view


@dataclass
class _FrameTimes:
    """Where one Auto Roll frame spent its seconds, for the summary line in the log."""

    started: float
    handoff: float = 0.0  # from the last frame's request for this one to its start
    align: float = 0.0  # the clear-film check and Align
    exposures: float = 0.0  # the three stills, with the light settles and the Channel Delay
    advance: float = 0.0  # the film move, its position readings and the film check, on the worker thread


# A strip that never reports its end stops here.
_STRIP_FRAME_LIMIT = 60
# The bare light is several stops brighter than the film base the preset exposes for.
_FLAT_START_FACTOR = 1 / 8
_FLAT_ATTEMPTS = 4
_FLAT_LOW, _FLAT_HIGH, _FLAT_TARGET = 0.45, 0.92, 0.75  # brightest channel, fraction of the clip level
_FLAT_CLIPPED_STEP = 1 / 4  # a clipped reference hides its level, so step down two stops


def _current_shutter(camera) -> str:
    """The body's shutter label, or "" when the camera does not report it."""
    read = getattr(camera, "read_settings", None)
    info = (read() if read else {}).get("shutter") or {}
    options, cur = info.get("options") or [], info.get("cur", -1)
    return next((str(o.get("label", "")) for o in options if o.get("raw") == cur), "")


def _flat_peak(path: str) -> float:
    """The brightest channel's high percentile over the lit area, as a fraction of the clip level."""
    import numpy as np

    from negpy.infrastructure.capture.raw_demosaic import linear_demosaic

    rgb = linear_demosaic(path, half_size=True).astype(np.float32)
    brightest = rgb.max(axis=2)
    lit = brightest > 0.35 * np.percentile(brightest, 95)
    return float(max(np.percentile(rgb[..., c][lit], 99.5) for c in range(3)) / CLIP_CEILING)


@dataclass(frozen=True)
class CaptureRequest:
    roll_name: str
    frame_number: int
    output_folder: str
    levels: tuple[int, int, int]
    settle_s: float = 0.4
    inter_exposure_delay_s: float = 0.0
    port: str = ""
    shutters: tuple[str, str, str] = ("", "", "")
    white_mode: bool = False
    w_level: int = 255
    shutter_w: str = ""
    white_process_mode: WhiteCaptureMode = WhiteCaptureMode.AUTO
    is_retake: bool = False  # a retake overwrites an existing frame → keep its files on abort
    rgb_mode: bool = True  # True = Scanlight R/G/B triplet; False = one plain white-light shot (no Scanlight)
    iso: str = ""  # RGB preset's baked ISO/aperture — the triplet forces them; "" = leave as set
    aperture: str = ""
    as_roll: bool = False
    single_capture: bool = False  # RGB preset shot as one exposure with all three LEDs lit
    blend_capture: bool = False  # triplet preset shot as one Bulb exposure, the LEDs lit in turn
    bulb_release: BulbRelease = BulbRelease.USB  # what holds the Blend exposure's shutter open
    keep_bulb: bool = False  # a strip frame: leave the camera in Bulb for the next Blend frame
    sensor_profile: str = ""  # the single-capture preset's sensor profile, for the frame's roll
    channels: tuple[str, ...] = ("R", "G", "B")  # the visible exposures to shoot; a subset shoots alone, into its own files
    shutter_ir: str = ""  # the infrared exposure's own shutter; "" = the body's current
    infrared: bool = False  # end the frame with an infrared exposure at shutter_ir
    capture_delay_s: float = 0.0  # seconds to hold the first exposure; Stop ends the wait
    end_light: tuple[int, int, int, int] = (0, 0, 0, 0)  # r, g, b, w left lit after a successful frame; zeros = off
    crop_ratio: str = ""  # new Dock frame geometry; empty keeps the normal import defaults
    autoalign: bool = True  # CV-centre the frame before the first exposure
    autoroll: bool = False  # scan each frame after one verified pitch
    firmware_sync: bool = False  # let the Dock clock RGB exposures (experimental)
    clear_on_roll_end: bool = True  # run the tail out at the roll end
    expected_frames: int = 0  # frames on the strip in the gate, so Auto Roll scans to the last one; 0 = unknown
    wind_to: int = 0  # a Rescan: the Dock's frame count to wind the strip to before the shot, and back from after it; 0 = stay
    advance_film: bool = False  # after a Scan, move the film to the next frame on a light that has a film transport
    whole_strip: bool = False  # scan and advance frame after frame until the strip ends or Stop
    strip_flat: bool = False  # with whole_strip: after the eject, shoot the empty dock for the roll's Flat Field profile
    scan_imprint: bool = False  # capture a shifted inter-frame imprint shot, stitch a wider negative, and OCR into EXIF
    shutter_ladder: tuple[str, ...] = ()  # the body's shutter labels, for the flat's own exposure


@dataclass(frozen=True)
class ExposureProbeRequest:
    """One RAW probe at the body's current exposure, metered by `meter_frame`."""

    shutter: str  # the body's current shutter label, the probe's
    shutter_candidates: tuple[str, ...] = ()  # this body's writable ladder; empty = the built-in one
    medium: Optional[str] = None  # "negative" or "positive" from the preset; None lets the classifier decide
    session: int = 0  # the live-view session that asked, echoed back so a stopped one's report is dropped
    wb_decode: bool = False  # the import applies the as-shot white balance, so the target must hold after its gain


@dataclass(frozen=True)
class LiveViewRequest:
    """No parameters: libgphoto2 finds the camera itself, over USB."""


@dataclass(frozen=True)
class CalibrationRequest:
    roi: Roi
    output_folder: str
    port: str = ""
    settle_s: float = 0.4
    target_fraction: float = 0.9
    shutter_candidates: tuple[str, ...] = ()  # this body's writable shutter ladder (from the live-view JSON)
    # Phase-1 start point, already normalized to the live ISO/aperture by the sidebar. The
    # defaults keep the fixed reference (ISO 100 / f8) when the caller supplies none.
    start_levels: tuple[int, int, int] = REFERENCE_LEVELS
    start_shutter: str = REFERENCE_SHUTTER
    single_capture: bool = False  # solve for R, G and B lit together in one exposure
    measure_sensor: bool = False  # a triplet run also measures a sensor unmix, for a Blend preset


# The central half of the frame, the region a sensor profile built from files measures.
_SENSOR_ROI = Roi(0.25, 0.25, 0.5, 0.5)


@dataclass(frozen=True)
class SensorResponseRequest:
    """Measure the sensor's response to each Scanlight LED on the bare light. `cancel` stops
    this run alone, so abandoning it never reaches a scan queued on the same worker."""

    port: str = ""
    settle_s: float = 0.4
    cancel: threading.Event = field(default_factory=threading.Event)


class _AnySet:
    """Several cancel events read as one."""

    def __init__(self, *events: threading.Event) -> None:
        self._events = events

    def is_set(self) -> bool:
        return any(e.is_set() for e in self._events)


def _setting_label(info) -> str:
    """The current label of one `read_settings` entry, "" when it has none."""
    if not isinstance(info, dict):
        return ""
    return next((str(o.get("label", "")) for o in info.get("options", []) if o.get("raw") == info.get("cur")), "")


def _blend_seconds(camera, shutter: str) -> float:
    """The true time of the Trichrome shutter, which each Blend channel gets as its light. A built-in
    Trichrome preset names none, so the body's current step stands in."""
    info = camera.read_settings().get("shutter", {}) if hasattr(camera, "read_settings") else {}
    ladder = scan_ladder(str(o.get("label", "")) for o in info.get("options", [])) if isinstance(info, dict) else ()
    label = shutter.strip() or _setting_label(info)
    try:
        seconds = true_seconds(label, ladder)
    except (TypeError, ValueError):
        seconds = 0.0
    if seconds <= 0:
        raise CaptureError(tr("Blend needs a shutter time. Set the camera's shutter to a time, not Bulb, then scan again."))
    return seconds


def _shutters_or_none(shutters: tuple[str, str, str]):
    """UI shutter strings → capture-settings form (None = leave the camera as-is)."""
    if not any(s.strip() for s in shutters):
        return None
    return tuple(s.strip() or None for s in shutters)


class RollSpacing:
    """The frame spacing of the strip in the gate, learned from the frames Auto Align centered.

    A sample is the distance between two centered frames, read from the carriage position before
    each advance. The Dock moves its position baseline with a new strip, so a sample counts only
    while the last advance and Align's nudges were the only moves between the two readings.
    """

    WINDOW = 8  # samples kept
    MIN_SAMPLES = 3
    MAX_SPREAD_MM = 0.25  # largest median absolute deviation that still counts as agreement
    MAX_OFFSET_MM = 1.5  # the learned spacing stays this close to the pitch
    OUTLIER_MM = 1.0  # a sample this far from the median is logged, and left out of the learned spacing
    MAX_TRIM_MM = 3.0  # a gap further than this from the advance sent is no advance plus a trim (a rebased position, say)

    def __init__(self) -> None:
        self._samples: deque[float] = deque(maxlen=self.WINDOW)
        self._last: Optional[tuple[float, float]] = None  # position read before the last advance, and the distance it was sent
        self._pitch = 0.0
        self._learned: Optional[float] = None  # what the log last announced

    @property
    def samples(self) -> tuple[float, ...]:
        return tuple(self._samples)

    def reset(self, why: str) -> None:
        """Forget the strip: its samples, its chain and the pitch they were taken at."""
        if self._learned is not None:
            logger.info("auto roll spacing: forgotten (%s)", why)
        self._samples.clear()
        self._last = None
        self._pitch = 0.0
        self._learned = None

    def break_chain(self) -> None:
        """The film moved by something besides the last advance and Align: the next frame starts a new chain."""
        self._last = None

    def frame_mm(self, pitch: float) -> float:
        """The distance of one frame on this strip: the learned spacing, else the pitch."""
        return self._distance(pitch)

    def next_advance(self, position: float, pitch: float, centered: bool, frame: int = 0) -> float:
        """Take the carriage position read before an advance. Return the distance that advance moves."""
        if pitch != self._pitch:
            self.reset("pitch changed")
            self._pitch = pitch
        last = self._last  # a roll end on the Dock's thread can reset the chain at any point
        if centered and last is not None:
            self._take(position - last[0], last[1], frame)
        distance = self._distance(pitch)
        self._last = (position, distance) if centered else None
        return distance

    def _take(self, sample: float, sent: float, frame: int) -> None:
        if abs(sample - sent) > self.MAX_TRIM_MM:
            logger.info(
                "auto roll spacing: frame %d dropped a %.2f mm gap, %+.2f mm from the %.2f mm advance", frame, sample, sample - sent, sent
            )
            return
        self._samples.append(sample)
        values = list(self._samples)
        if len(values) >= self.MIN_SAMPLES:
            median = statistics.median(values)
            if abs(sample - median) > self.OUTLIER_MM:
                logger.info(
                    "auto roll spacing: frame %d sample %.2f mm is %.2f mm off the %.2f mm median, align may have misread it",
                    frame,
                    sample,
                    abs(sample - median),
                    median,
                )

    def _distance(self, pitch: float) -> float:
        values = list(self._samples)
        if values:
            # A sample that far off is a frame Align may have misread. Counted, two of them put a real
            # strip's spread over the gate and sent ten of its frames back to the pitch.
            rough = statistics.median(values)
            values = [v for v in values if abs(v - rough) <= self.OUTLIER_MM]
        median = round(statistics.median(values), 2) if values else 0.0
        spread = statistics.median(abs(v - median) for v in values) if values else 0.0
        usable = len(values) >= self.MIN_SAMPLES and spread <= self.MAX_SPREAD_MM and abs(median - pitch) <= self.MAX_OFFSET_MM
        learned = median if usable else None
        if learned != self._learned:
            self._learned = learned
            if learned is None:
                logger.info("auto roll spacing: back to the pitch %.2f mm (median %.2f mm, spread %.2f mm)", pitch, median, spread)
            else:
                logger.info("auto roll spacing: %.2f mm from %d frames (pitch %.2f mm)", learned, len(values), pitch)
        return pitch if learned is None else learned


@dataclass
class _GapAnchorState:
    """Learned rig scale, strip pitch, gap width, and unclipped framing light for forward-only gap centering."""

    px_per_mm: float = 0.0
    gap_px: float = 0.0
    base_ref: float = 0.0
    pitch_samples: list[float] = field(default_factory=list)
    prev_gap_x: Optional[float] = None
    prev_center_move_mm: float = 0.0
    framing_levels: Optional[tuple[int, int, int]] = None

    def reset_strip(self) -> None:
        """Clear per-strip tracking while keeping calibrated rig scale."""
        self.pitch_samples.clear()
        self.prev_gap_x = None
        self.prev_center_move_mm = 0.0
        self.base_ref = 0.0
        self.framing_levels = None

    def reset(self) -> None:
        self.px_per_mm = 0.0
        self.gap_px = 0.0
        self.reset_strip()

    def load_rig_calibration(self, px_per_mm: float, gap_px: float = 0.0) -> None:
        if math.isfinite(px_per_mm) and 10.0 <= px_per_mm <= 200.0:
            self.px_per_mm = float(px_per_mm)
        if math.isfinite(gap_px) and 10.0 <= gap_px <= 200.0:
            self.gap_px = float(gap_px)

    def pitch_px(self, width: int) -> float:
        if self.pitch_samples:
            return float(np.median(self.pitch_samples))
        px_mm = self.px_per_mm or (width / 36.6)
        return _DEFAULT_35MM_PITCH_MM * px_mm


@dataclass
class _EarlyAdvance:
    """A film move started while the camera processes a Blend frame, and its `_advance_film` result."""

    thread: Optional[threading.Thread] = None
    moved: Optional[bool] = None


class CaptureWorker(QObject):
    """Drives the Scanlight + camera off the UI thread."""

    light_set = pyqtSignal(int, int, int, int)  # r, g, b, w actually applied
    progress = pyqtSignal(float)  # 0.0..1.0
    countdown = pyqtSignal(int)  # whole seconds left of the Capture Delay; 0 when the shot starts
    channel = pyqtSignal(str)  # "R"/"G"/"B" as each triplet channel starts
    #: One set_camera_setting call ran to completion: verified, rejected, or skipped without a
    #: session. Always fires, so the sidebar's pending-write gate on Scan cannot stick.
    camera_setting_applied = pyqtSignal(str)
    frame_number_captured = pyqtSignal(int)  # emitted just before `finished` so whole-strip frames keep true numbers
    finished = pyqtSignal(list)  # [red_path, green_path, blue_path]
    #: A frame's exposure clipped: (RAW paths, frame number, {letter: clipped share of the middle of the frame}).
    #: Only a frame that clipped reports, and it comes seconds after `finished`.
    clipping_checked = pyqtSignal(list, int, object)
    clipped = pyqtSignal(str, float)  # a single-file capture's path, share of its picture at saturation
    cancelled = pyqtSignal()
    error = pyqtSignal(str)
    status = pyqtSignal(str)
    flat_captured = pyqtSignal(str)  # the bare-light reference shot after a strip
    strip_finished = pyqtSignal(int, bool)  # frames scanned, the strip ran to its end
    scan_button_pressed = pyqtSignal()  # the light's own Scan button
    live_view_started = pyqtSignal(str)  # jpeg path being refreshed
    #: This body advertises no CAPTURE_PREVIEW, so no stream was started (issue #621). Carries
    #: the operator-facing reason; scanning itself is unaffected.
    live_view_unsupported = pyqtSignal(str)
    #: The preview thread died after its retries and the session was dropped (issue #617). It
    #: carries the last gphoto error, so the UI can stop the spinner and offer a retry.
    live_view_failed = pyqtSignal(str)
    focus_magnifier_unavailable = pyqtSignal(str)  # operator-facing reason
    calibration_progress = pyqtSignal(float, str)
    calibration_finished = pyqtSignal(object)  # CalibrationResult
    calibration_exposure = pyqtSignal(str)  # "over"/"under" — target unreachable, run aborted, no preset
    exposure_probe_finished = pyqtSignal(object)  # (session, MeterReading)
    # (session, reason, camera_lost): camera_lost when the capture failed and the session was closed
    exposure_probe_failed = pyqtSignal(object)
    sensor_response_progress = pyqtSignal(float, str)
    sensor_response_measured = pyqtSignal(object)  # 3x3 array: sensor channel rows, LED columns
    sensor_response_failed = pyqtSignal(str)
    presence_polled = pyqtSignal(bool, bool)  # a usable camera is on the bus, the Scanlight answers
    poll_status = pyqtSignal(dict)  # {usb_ok, usb_model, light_ok, light_detail}
    light_temp_polled = pyqtSignal(object)  # Scanlight LED temperature °C, or None (light-only, safe mid-scan)
    transport_done = pyqtSignal(str)
    frame_status = pyqtSignal(str)
    dock_event = pyqtSignal(str, object)  # classified Dock event kind, fields
    scan_requested = pyqtSignal()  # physical Scan button on the Dock
    paused = pyqtSignal(bool)  # physical pause control
    reference_light_ready = pyqtSignal(int, int, int)  # levels restored from Dock flash
    dock_admin_result = pyqtSignal(str, object)
    base_metered = pyqtSignal(int, int, int, str)
    rig_calibration_updated = pyqtSignal(float, float)  # learned px_per_mm, gap_px for this rig
    frame_uncertain = pyqtSignal(int, str)  # frame_number, reason when placement was not visually verified
    imprint_frame_ready = pyqtSignal(str, object)  # stitched TIFF path, dict with crop/analysis rects and parsed EXIF

    def __init__(self) -> None:
        super().__init__()
        self._light: Optional[object] = None
        self._light_port = ""
        self._align_unsupported = False
        self._align_slope: Optional[float] = None  # the response the last successful align confirmed
        self._gap_state = _GapAnchorState()
        self._pre_centered = False  # set when forward-only gap advance already centered the next frame
        self._placement_verified = True  # False when a frame landed without visual gap confirmation
        self._staged_imprint: Optional[tuple] = None  # (TemporaryDirectory, paths) captured at stop-short for next frame
        self._align_moved = False  # the last align moved the film past its probe
        self._paused = threading.Event()
        self._roll_frames = 0
        self._expected_frames = 0
        self._strip_frames = 0  # frames scanned on the strip in the gate, since Auto Roll started or the roll last ended
        self._rescan_home: Optional[tuple[int, float]] = None  # a Rescan's way back: the Dock's frame count it left, and one frame's mm
        self._spacing = RollSpacing()
        self._centered = False  # Auto Align centered the frame being shot
        self._settled_levels: Optional[tuple[int, int, int]] = None  # the light colour live view has already settled on
        self._times: Optional[_FrameTimes] = None
        self._scan_asked_at: Optional[float] = None  # when the last frame asked for the next one
        self._clip_lock = threading.Lock()  # one frame's RAW files are unpacked at a time
        self._autoroll_session = False  # the last capture request ran with Auto Roll on
        self._clear_on_roll_end = True
        self._busy = threading.Event()
        self._roll_ended = threading.Event()
        self._idle_light = (0, 0, 0, 0)  # the last live-control color, put back after a sensor measurement
        self._cancel = threading.Event()
        # One libgphoto2 session serves live view, settings and stills: the body allows a
        # single PTP claim, and GphotoCamera serialises the three internally. Held open across
        # frames, closed on error and at shutdown.
        self._camera: Optional[GphotoCamera] = None
        # Set by a Blend strip: runs once a frame's shutter closes, to move the film while the camera finishes.
        self._after_shutter: Optional[Callable[[], None]] = None
        self._model = ""
        # True after an open failed because another program holds the USB claim; drives the
        # "in use by another app" camera status. Cleared by the next open attempt that does
        # not hit the claim (success, or a different failure).
        self._claimed_elsewhere = False
        # One identify probe per bus appearance (read the body's real model name): tried once,
        # so a body that fails to open for non-claim reasons is not hammered every poll tick.
        self._identify_attempted = False
        # Abilities of the body last opened; None until one has been. Outlives the session so
        # the poll keeps reporting them after the identify probe closes it again.
        self._caps: Optional[CameraCapabilities] = None

    # ----- camera session (one per body, held open) -----

    def _acquire_camera(self) -> GphotoCamera:
        """Return the held session, opening it on first use. Every open attempt re-decides
        the "claimed by another app" verdict — while we hold a session the poll must never
        probe (a probe IS a claim, and would steal the body mid-live-view), so open attempts
        are the verdict's only eyes."""
        if self._camera is None:
            # The callback runs on the camera's own preview thread; the signal hop is what
            # moves the report onto the Qt side.
            self._camera = GphotoCamera(
                on_preview_died=self.live_view_failed.emit,
                # A stream that fails on a body that still answers is the "no preview" state,
                # not a dead camera. Same UI as a body that never advertised one.
                on_preview_unusable=self.live_view_unsupported.emit,
                on_magnifier_unusable=self.focus_magnifier_unavailable.emit,
            )
        if not self._camera.is_open():
            try:
                # A preview session that was just stopped can take a moment to tear its
                # process down. Retry the claim instead of failing the meter on the first
                # refusal while our own preview still owns the interface.
                deadline = time.monotonic() + 8.0
                killed_daemon = False
                while True:
                    try:
                        self._camera.open()
                        break
                    except CameraClaimedError:
                        try:
                            self._camera.close()
                        except Exception:  # noqa: BLE001
                            pass
                        if not killed_daemon:
                            # Stopping the preview hands the body straight back to
                            # macOS's PTP daemon, which then beats the retry. It is
                            # respawned on demand, so killing it is safe.
                            killed_daemon = True
                            subprocess.run(
                                ["pkill", "-9", "ptpcamerad"],
                                check=False,
                                capture_output=True,
                            )
                        if time.monotonic() >= deadline:
                            raise
                        self.status.emit(tr("Waiting for the camera to be released…"))
                        time.sleep(0.3)
            except CameraClaimedError:
                # Another program holds the USB claim (on macOS usually the system's own camera
                # daemon, which needs no visible window). Flip the dot on the False-to-True
                # transition immediately: the next timer poll is seconds away, and "Scan did
                # nothing" against a green dot is the confusion this state exists for. Only on the
                # transition, because the poll's own re-probe lands here too and an unconditional
                # push would recurse.
                first = not self._claimed_elsewhere
                self._claimed_elsewhere = True
                if first:
                    self.poll_connection(self._light_port)
                raise
            except Exception:
                self._claimed_elsewhere = False  # failed differently — not (or no longer) a claim problem
                raise
            self._claimed_elsewhere = False
            self._model = self._camera.model
            # Cached so the poll keeps reporting them once the session is released again, which
            # the last camera window closing does, and the UI gates on the result.
            # Optional, because the `Camera` protocol does not require it: a backend that
            # cannot report abilities must leave the UI ungated instead of breaking the session.
            self._caps = getattr(self._camera, "capabilities", None)
        return self._camera

    def _holds_camera(self) -> bool:
        """True while we own the PTP claim — probing again would be refused by the body."""
        return self._camera is not None and self._camera.is_open()

    def _close_camera(self) -> None:
        if self._camera is not None:
            try:
                self._camera.close()
            except Exception:
                logger.exception("error closing camera session")
            self._camera = None

    # ----- light -----

    def _ensure_light(self, port: str) -> object:
        # Reuse the held connection only while it is the same port and still alive. An
        # unplugged Scanlight leaves a dead handle, and without the health check we would reuse
        # it and never re-detect the device after it is plugged back in.
        if self._light is not None and self._light_port == port and self._light.is_connected():
            return self._light
        if self._light is not None:
            try:
                if hasattr(self._light, "stop_motion"):
                    self._light.stop_motion()
                if hasattr(self._light, "update_filmcfg"):
                    self._light.update_filmcfg(endroll=0, followborders=0)
                self._light.close()
            except Exception:
                logger.exception("error closing previous Scanlight connection")
            self._light = None
        self._align_unsupported = False
        self._align_slope = None
        self._gap_state.reset()
        self._pre_centered = False
        self._spacing.reset("light reconnect")
        self._light = open_light(port or None)
        self._light_port = port
        if hasattr(self._light, "cancel_event"):
            self._light.cancel_event = self._cancel
        if hasattr(self._light, "set_event_callback"):
            self._light.set_event_callback(self._on_dock_event)
        take_control = getattr(self._light, "take_control", None)
        if take_control is not None:
            try:
                take_control()
            except Exception:
                logger.exception("could not put the light under host control")
        if hasattr(self._light, "on_scan_button"):
            self._light.on_scan_button = self.scan_button_pressed.emit
        return self._light

    def _on_dock_event(self, event) -> None:
        """Serial-thread callback: marshal buttons to Qt and keep auto-roll state."""
        if event.kind in ("scan_stop", "state_lost", "reader_stalled"):
            self.cancel()
            self._paused.clear()
        elif event.kind == "pause":
            paused = event.fields.get("value") == "1"
            if paused:
                self._paused.set()
            else:
                self._paused.clear()
            self.paused.emit(paused)
        elif event.kind == "scan" and not self._cancel.is_set():
            self._paused.clear()
            self.scan_requested.emit()
        elif event.kind == "insert":
            self._spacing.reset("insert")
            self._strip_frames = 0
        elif event.kind == "roll_end":
            try:
                frames = int(event.fields.get("frames", "0"))
            except ValueError:
                frames = 0
            if not self._end_roll(frames):
                return  # the sidebar stops Auto Roll on a roll_end event
        self.dock_event.emit(event.kind, event.fields)

    def _end_roll(self, frames: int = 0, *, force: bool = False) -> bool:
        """End the roll. Return False and keep scanning when the strip has frames left and `force` is off."""
        if self._roll_ended.is_set():
            return True
        if not force and 0 < self._strip_frames < self._expected_frames:
            logger.info("roll end refused at frame %d of %d", self._strip_frames, self._expected_frames)
            self.status.emit(
                tr(
                    "The Dock reports the end of the roll at frame {k} of {n}. Scanning on.",
                    k=self._strip_frames,
                    n=self._expected_frames,
                )
            )
            return False
        self._roll_frames = frames
        self._strip_frames = 0
        self._spacing.reset("roll end")
        self._roll_ended.set()
        if self._clear_on_roll_end and self._light is not None:
            threading.Thread(target=self._clear_tail, name="dock-clear", daemon=True).start()
        return True

    def _clear_tail(self) -> None:
        try:
            while self._busy.is_set() and not self._cancel.is_set():
                time.sleep(0.1)
            if self._cancel.is_set():
                return
            self.dock_event.emit("transport_busy", {})
            self.status.emit(tr("End of roll: clearing the tail."))
            self._light.clear_window(cancel=self._cancel)  # type: ignore[union-attr]
            self.status.emit(tr("Tail cleared. Insert the next strip."))
        except Exception as e:
            logger.warning("clear window failed: %s", e)
            self.error.emit(tr("Could not clear the film tail: {e}", e=e))
        finally:
            self.dock_event.emit("transport_idle", {})

    def _wait_while_paused(self) -> None:
        """Block between channels while the physical pause control is held."""
        announced = False
        while self._paused.is_set() and not self._cancel.is_set():
            if not announced:
                self.status.emit(tr("Paused at the Dock. Press the button again to resume."))
                announced = True
            time.sleep(0.1)

    @pyqtSlot(str, str)
    @pyqtSlot(str, object)
    def dock_admin(self, action: str, payload: object) -> None:
        """Non-blocking Dock diagnostics and setup, marshalled onto the worker thread."""
        try:
            light = self._ensure_light(self._light_port)
        except Exception as e:
            self.dock_admin_result.emit("error", {"action": action, "error": str(e)})
            return
        try:
            if action == "settings":
                self.dock_admin_result.emit(action, light.read_settings())
            elif action == "stats":
                state = getattr(light, "state", {})
                data = light.stats()
                data.update(
                    {
                        "link": state.get("link", "?"),
                        "fw": getattr(light, "fw", "?"),
                        "model": getattr(light, "model", "?"),
                        "winfill": light.window_fill_mm(),
                    }
                )
                self.dock_admin_result.emit(action, data)
            elif action == "speeds":
                light.set_speeds(int(payload["jog"]), int(payload["move"]), payload.get("eject"))  # type: ignore
                self.dock_admin_result.emit(action, light.read_settings())
            elif action == "sleep":
                light.set_sleep(int(payload["seconds"]))  # type: ignore
                self.dock_admin_result.emit(action, light.read_settings())
            elif action == "idle":
                data = payload if isinstance(payload, dict) else {}
                if "seconds" in data:
                    light.set_sleep(int(data["seconds"]))
                rgb = data.get("rgb")
                light.set_idle_light(tuple(rgb) if rgb else None)
                self.dock_admin_result.emit(action, light.read_settings())
            elif action == "pitch":
                data = payload if isinstance(payload, dict) else {}
                self._spacing.reset("pitch change")
                light.set_fixed_feed(bool(data["on"]), data.get("pitch_mm"))
                self.dock_admin_result.emit(action, light.read_settings())
            elif action == "plan":
                if self._cancel.is_set():
                    raise RuntimeError("Dock stopped. Reconnect before planning another move.")
                from negpy.services.capture.dock_admin import parse_winfill, planned_frames

                data = payload if isinstance(payload, dict) else {}
                need = parse_winfill(light.window_fill_reply())
                plan = planned_frames(data.get("pitch_mm"), data.get("frames"), need)
                pitch = float(data.get("pitch_mm") or 0)
                # WINFILL is unavailable while the roll has no established window;
                # the Dock clamps at the end, so honour the request rather than
                # silently doing nothing when capacity is unknown.
                frames_to_move = plan.will_scan if need is not None else plan.requested
                direction = -1 if data.get("direction", 1) < 0 else 1
                moved = frames_to_move * pitch * direction
                if moved:
                    self._spacing.break_chain()
                    before = getattr(light, "position_mm", None)
                    started_mm = float(before() if callable(before) else before or 0.0)
                    logger.info("window plan: moving %.1f mm from %.2f mm", moved, started_mm)
                    light.move_mm(moved)
                    after = getattr(light, "position_mm", None)
                    ended_mm = float(after() if callable(after) else after or 0.0)
                    logger.info(
                        "window plan: stopped at %.2f mm (delta %.2f mm)",
                        ended_mm,
                        ended_mm - started_mm,
                    )
                self.dock_admin_result.emit(
                    action,
                    {
                        "moved_mm": moved,
                        "need_mm": need,
                        "capacity_mm": need,
                        "frames": plan.capacity,
                        "requested": plan.requested,
                        "will_scan": plan.will_scan,
                        "short_by": plan.short_by,
                        "warning": f"Short by {plan.short_by} frames" if plan.short_by else "",
                    },
                )
            else:
                self.dock_admin_result.emit("error", {"action": action, "error": "Unknown action"})
        except Exception as e:
            logger.warning("dock admin %s failed: %s", action, e)
            self.dock_admin_result.emit("error", {"action": action, "error": str(e)})

    @pyqtSlot(str, object)
    def meter_base(self, port: str, payload: object) -> None:
        """Meter the clear base and return a corrected exposure for the panel."""
        import tempfile

        from negpy.infrastructure.capture.raw_demosaic import linear_demosaic
        from negpy.services.capture.dock_meter import DockBaseMeter

        try:
            light = self._ensure_light(port)
            self.status.emit(tr("Connecting to camera…"))
            camera = self._acquire_camera()
            # Stop the preview thread and drop the live-view PTP session. A body left in
            # live view refuses stills, and simply reusing the preview session makes
            # `capture()` close and reopen without the daemon retry that lives in
            # `_acquire_camera`.
            camera.stop()
            camera.close()
            camera = self._acquire_camera()
            camera.reset_preview_state()
            data = payload if isinstance(payload, dict) else {}
            with tempfile.TemporaryDirectory(prefix="negpy-meter-") as scratch_dir:
                meter = DockBaseMeter(
                    light,
                    camera,
                    lambda path: linear_demosaic(path, half_size=True),
                    os.path.join(scratch_dir, "capture.raw"),
                    current_levels=tuple(data.get("levels", (100, 100, 100))),
                    current_shutter=str(data.get("shutter", "1/60")),
                    candidates=tuple(data.get("shutter_candidates") or ()),
                    target_fraction=float(data.get("target", 0.9)),
                )
                result = meter.meter(cancel=self._cancel, progress=self.calibration_progress.emit)
            self.status.emit(tr("Base metered at {shutter}.", shutter=result.shutter))
            self.base_metered.emit(*result.levels, result.shutter)
        except Exception as e:
            if self._cancel.is_set():
                self.cancelled.emit()
                return
            logger.exception("base meter failed")
            self.error.emit(tr("Base meter: {e}", e=e))

    def transport(self, action: str, port: str) -> None:
        """Film transport for a Dock: insert, eject, stop, advance."""
        try:
            if self._cancel.is_set():
                return
            light = self._ensure_light(port)
            verb, _, argument = action.partition(" ")
            if verb == "resync":
                self._spacing.reset("resync")
                light.resync()
                self.transport_done.emit(action)
                return
            self.dock_event.emit("transport_busy", {})
            if verb == "align":
                levels = self._idle_light[:3] if any(self._idle_light) else (255, 255, 255)
                self._align_frame(light, levels)
                self.transport_done.emit(action)
                return
            if verb == "rollarm":
                if argument == "on":
                    light.update_filmcfg(rollpresence=1, endroll=1, followborders=1)
                    self.status.emit(tr("Auto Roll armed at the Dock."))
                else:
                    light.update_filmcfg(endroll=0, followborders=0)
                    self.status.emit(tr("Auto Roll off."))
                self.transport_done.emit(action)
                return
            if verb == "refl":
                if argument == "restore":
                    stored = light.reference_light()
                    if stored is None:
                        self.status.emit(tr("No reference light stored on the Dock."))
                    else:
                        self.reference_light_ready.emit(*stored)
                else:
                    levels = self._idle_light[:3] if any(self._idle_light) else (255, 255, 255)
                    light.store_reference_light(*levels)
                    self.status.emit(tr("Stored this light on the Dock."))
                self.transport_done.emit(action)
                return
            if verb in ("insert", "eject", "format"):
                self._spacing.reset(verb)
            else:
                self._spacing.break_chain()
            if verb in ("insert", "eject"):
                self._strip_frames = 0
            if verb == "goto":
                move = partial(light.goto_frame, int(argument))
            elif verb == "next":
                move = light.advance
            elif verb == "prev":
                move = light.prev
            elif verb == "format":
                move = partial(light.format, argument)
            elif verb == "nudge":
                move = partial(light.nudge_mm, float(argument))
            else:
                move = getattr(light, verb, None)
            if move is None:
                raise RuntimeError(f"{type(light).__name__} has no {verb} transport")
            self.status.emit(tr("Film transport: {action}…", action=verb.upper()))
            move()
            if hasattr(light, "frame_position"):
                index, count = light.frame_position()
                self.frame_status.emit(f"{index + 1} / {count}")
            if verb == "format":
                self.dock_admin_result.emit("settings", light.read_settings())
            self.transport_done.emit(action)
        except Exception as e:
            logger.warning("transport %s failed: %s", action, e)
            self.error.emit(tr("Film transport: {e}", e=e))
        finally:
            self.dock_event.emit("transport_idle", {})

    @staticmethod
    def _supports_gap_advance(light) -> bool:
        """True on full-frame 35mm transports that support relative JOG moves and film sensing."""
        if not (getattr(light, "supports_jog", False) and hasattr(light, "nudge_mm") and hasattr(light, "film_present")):
            return False
        info = getattr(light, "info", None)
        model = str(getattr(info, "model", "")).lstrip("0")
        if model and model != "35":
            return False
        dock_format = getattr(light, "dock_format", None)
        fmt = dock_format() if callable(dock_format) else ""
        return fmt in ("", "FULL")

    def set_rig_calibration(self, px_per_mm: float, gap_px: float = 0.0) -> None:
        """Seed framing scale learned on this rig across strips and resumes."""
        self._gap_state.load_rig_calibration(px_per_mm, gap_px)

    def _align_frame(self, light, levels: tuple[int, int, int]) -> bool:
        """Centre the frame horizontally from live-view edges, self-calibrating the nudge sign."""
        if self._pre_centered:
            self._pre_centered = False
            return True
        self._align_dimmed = False
        try:
            return self._centre_frame(light, levels)
        finally:
            if self._align_dimmed:
                light.set_color(r=levels[0], g=levels[1], b=levels[2])

    def _auto_framing_levels(self, light, camera, levels: tuple[int, int, int]) -> tuple[Optional[np.ndarray], int]:
        """Set a framing light level whose live view stays unclipped and above LED turn-on."""
        cur = self._gap_state.framing_levels or framing_levels(*levels)
        # Keep channels balanced and above zero when dimming.
        cur = tuple(max(1, c) if orig > 0 else 0 for c, orig in zip(cur, levels))
        seq = camera.preview_sequence()
        frame = None
        for _ in range(5):
            self._align_dimmed = True
            light.set_color(r=cur[0], g=cur[1], b=cur[2])
            time.sleep(_LIGHT_SETTLE_S)
            seq = camera.preview_sequence()
            _, seq = camera.wait_preview_frame(seq, timeout=_PREVIEW_FRAME_WAIT_S)
            frame, seq = camera.wait_preview_frame(seq, timeout=_PREVIEW_FRAME_WAIT_S)
            if frame is None:
                return None, seq
            p99 = float(np.percentile(frame, 99))
            if 110.0 <= p99 <= 238.0:
                self._gap_state.framing_levels = cur
                return frame, seq
            if p99 > 238.0:
                nxt = tuple(max(6, c // 2) if c > 0 else 0 for c in cur)
                if nxt == cur:
                    nxt = tuple(max(1, c - 2) if c > 0 else 0 for c in cur)
            else:
                nxt = tuple(min(orig, max(c + 4, int(round(c * 1.5)))) if orig > 0 else 0 for c, orig in zip(cur, levels))
            if nxt == cur:
                break
            cur = nxt
        self._gap_state.framing_levels = cur
        return frame, seq

    def _seek_first_frame_from_leader(
        self, light, camera, frame: np.ndarray, seq: int
    ) -> tuple[Optional[np.ndarray], int]:
        """Step forward past a fogged film tip and clear leader until Frame 1 enters the gate."""
        width = frame.shape[1]
        px_per_mm = self._gap_state.px_per_mm or (width / 36.6)
        gap_px = self._gap_state.gap_px or (_DEFAULT_GAP_RATIO * width)
        self.status.emit(tr("Advancing past film leader to Frame 1…"))
        cur = frame
        for _ in range(_LEADER_SEEK_MAX_STEPS):
            has_film = light.film_present() or (hasattr(light, "strip_waiting") and light.strip_waiting())
            if self._cancel.is_set() or not has_film:
                return None, seq
            self._align_moved = True
            light.nudge_mm(_LEADER_SEEK_STEP_MM)
            time.sleep(_NUDGE_SETTLE_S)
            _, seq = camera.wait_preview_frame(seq, timeout=_PREVIEW_FRAME_WAIT_S)
            cur, seq = camera.wait_preview_frame(seq, timeout=_PREVIEW_FRAME_WAIT_S)
            if cur is None:
                return None, seq
            self.dock_event.emit("alignment_preview", {"frame": cur})
            if is_dense_film(cur) or is_clear_film(cur):
                continue
            if measure_centered_margins(cur) is not None:
                return cur, seq
            reading = find_gap_in_band(cur, int(width * 0.04), int(width * 0.96), expected_gap_px=gap_px)
            if reading is None:
                continue
            if reading.mode == "left_only":
                # Trailing edge of a fogged leader tip moving into clear leader: keep advancing.
                continue
            if reading.mode in ("right_only", "imprint"):
                if reading.right > width * 0.78:
                    # Wait until Frame 1's leading edge sits well inside the gate before centering.
                    continue
                self._gap_state.base_ref = reading.base
                frame_px = min(width - 4.0, px_per_mm * 36.0)
                target_left = 0.5 * (width - frame_px)
                want_left_px = reading.right - target_left
                move_mm = max(0.0, min(30.0, want_left_px / px_per_mm))
                if move_mm >= 0.5 and not self._cancel.is_set():
                    light.nudge_mm(move_mm)
                    time.sleep(_NUDGE_SETTLE_S)
                    _, seq = camera.wait_preview_frame(seq, timeout=_PREVIEW_FRAME_WAIT_S)
                    after, seq = camera.wait_preview_frame(seq, timeout=_PREVIEW_FRAME_WAIT_S)
                    if after is not None:
                        self.dock_event.emit("alignment_preview", {"frame": after})
                        return after, seq
                return cur, seq
            # mode == "both": full gap visible between Frame 1 and Frame 2.
            return cur, seq
        return None, seq

    def _try_tight_frame_margins(self, light, camera, levels: tuple[int, int, int]) -> Optional[bool]:
        """Tight-fill alignment for Frame 1 or resumed frames: seek past leader, polish thin borders, or recover from gap."""
        if not self._supports_gap_advance(light):
            return None
        if self._cancel.is_set():
            return False
        frame, seq = self._auto_framing_levels(light, camera, levels)
        if frame is None:
            return None
        self.dock_event.emit("alignment_preview", {"frame": frame})
        width = frame.shape[1]
        px_per_mm = self._gap_state.px_per_mm or (width / 36.6)
        margins = measure_centered_margins(frame)
        if margins is None and (is_dense_film(frame) or is_clear_film(frame)):
            found, seq = self._seek_first_frame_from_leader(light, camera, frame, seq)
            if found is None:
                return False
            frame = found
            margins = measure_centered_margins(frame)
        if margins is None:
            # First close the 8–30 px dead zone where one edge is clipped and the other margin is too thin for a full gap.
            edge_shift = measure_single_edge_offset(frame, expected_frame_px=min(width - 4.0, px_per_mm * 36.0))
            if edge_shift is not None and abs(edge_shift) >= 2.0:
                move_mm = max(-10.0, min(10.0, edge_shift / px_per_mm))
                if self._cancel.is_set():
                    return False
                self._align_moved = True
                light.nudge_mm(move_mm)
                time.sleep(_NUDGE_SETTLE_S)
                _, seq = camera.wait_preview_frame(seq, timeout=_PREVIEW_FRAME_WAIT_S)
                after, seq = camera.wait_preview_frame(seq, timeout=_PREVIEW_FRAME_WAIT_S)
                if after is not None:
                    self.dock_event.emit("alignment_preview", {"frame": after})
                    lag, corr = measure_shift_2d(frame, after, -int(round(edge_shift)), window=40)
                    if corr >= 0.35 and abs(move_mm) >= 1.0 and abs(lag) >= 15:
                        px_per_mm = 0.7 * px_per_mm + 0.3 * (abs(lag) / abs(move_mm))
                        self._gap_state.px_per_mm = px_per_mm
                    frame = after
                    margins = measure_centered_margins(frame)
                    if margins is None and corr >= 0.35:
                        self._placement_verified = True
                        logger.info("tight align: centered via single edge (%.2f mm, r=%.2f)", move_mm, corr)
                        return True
        if margins is None:
            # A grossly misaligned tight frame shows an inter-frame gap inside the view instead of thin edge slivers.
            gap_px = self._gap_state.gap_px or (_DEFAULT_GAP_RATIO * width)
            reading = find_gap_in_band(frame, int(width * 0.05), int(width * 0.95), expected_gap_px=gap_px)
            if reading is None:
                return None
            pitch_px = self._gap_state.pitch_px(width)
            if reading.mode == "both":
                self._gap_state.gap_px = reading.width
                self._gap_state.base_ref = reading.base
            # Snap whichever frame occupies most of the view (left of a right-side gap, or right of a left-side gap).
            if reading.center >= width * 0.5:
                want_left_px = (reading.center - pitch_px / 2.0) - (width / 2.0)
            else:
                want_left_px = (reading.center + pitch_px / 2.0) - (width / 2.0)
            move_mm = max(-20.0, min(20.0, want_left_px / px_per_mm))
            if self._cancel.is_set():
                return False
            self._align_moved = True
            light.nudge_mm(move_mm)
            time.sleep(_NUDGE_SETTLE_S)
            _, seq = camera.wait_preview_frame(seq, timeout=_PREVIEW_FRAME_WAIT_S)
            after, seq = camera.wait_preview_frame(seq, timeout=_PREVIEW_FRAME_WAIT_S)
            verified = False
            if after is not None:
                self.dock_event.emit("alignment_preview", {"frame": after})
                lag, corr = measure_shift_2d(frame, after, -int(round(want_left_px)), window=45)
                verified = corr >= 0.35
                err_px = want_left_px - (-lag)
                if corr >= 0.35 and abs(move_mm) >= 1.5 and abs(lag) >= 20:
                    px_per_mm = 0.7 * px_per_mm + 0.3 * (abs(lag) / abs(move_mm))
                    self._gap_state.px_per_mm = px_per_mm
                    self.rig_calibration_updated.emit(px_per_mm, self._gap_state.gap_px)
                if corr >= 0.35 and abs(err_px) >= 2.5 and not self._cancel.is_set():
                    light.nudge_mm(max(-2.0, min(2.0, err_px / px_per_mm)))
                    time.sleep(_NUDGE_SETTLE_S)
                    _, seq = camera.wait_preview_frame(seq, timeout=_PREVIEW_FRAME_WAIT_S)
                    after, seq = camera.wait_preview_frame(seq, timeout=_PREVIEW_FRAME_WAIT_S)
                if after is not None:
                    frame = after
                    margins = measure_centered_margins(frame)
            if margins is None:
                self._placement_verified = verified
                logger.info(
                    "tight align: recovered from gap at %.1fpx (%s) via %.2f mm (verified=%s)",
                    reading.center,
                    reading.mode,
                    move_mm,
                    verified,
                )
                return True
        left, right = margins
        frame_px = width - left - right
        if frame_px <= 0.88 * width:
            return None
        px_per_mm = frame_px / 36.0
        self._gap_state.px_per_mm = px_per_mm
        self.rig_calibration_updated.emit(px_per_mm, self._gap_state.gap_px)
        diff_px = left - right  # positive: frame is too far right, move left (+JOG)
        if abs(diff_px) <= 6:
            self._placement_verified = True
            logger.info("tight align: already centered (L=%dpx R=%dpx, %.2f px/mm)", left, right, px_per_mm)
            self.status.emit(tr("Align: frame is already centered."))
            return True
        want_left_px = diff_px / 2.0
        move_mm = want_left_px / px_per_mm
        if self._cancel.is_set():
            return False
        self._align_moved = True
        light.nudge_mm(move_mm)
        time.sleep(_NUDGE_SETTLE_S)
        _, seq = camera.wait_preview_frame(seq, timeout=_PREVIEW_FRAME_WAIT_S)
        after, _ = camera.wait_preview_frame(seq, timeout=_PREVIEW_FRAME_WAIT_S)
        verified = False
        if after is not None:
            self.dock_event.emit("alignment_preview", {"frame": after})
            lag, r = measure_shift_2d(frame, after, -int(round(want_left_px)), window=30)
            verified = r >= 0.35
            err_px = want_left_px - (-lag)
            if r >= 0.35 and abs(err_px) >= 2.5 and not self._cancel.is_set():
                light.nudge_mm(err_px / px_per_mm)
                time.sleep(_NUDGE_SETTLE_S)
        self._placement_verified = verified
        logger.info("tight align: nudged %.2f mm from L=%dpx R=%dpx (verified=%s)", move_mm, left, right, verified)
        return True

    def _advance_and_center_by_gap(
        self, light, levels: tuple[int, int, int], *, imprint_req: Optional[CaptureRequest] = None
    ) -> Optional[bool]:
        """Forward-only stop-short advance that reads the full inter-frame gap, then centers the next frame.

        Returns True at end of strip, False when the next frame is positioned, or None to fall back
        (only before any film motion has occurred).
        """
        if not self._supports_gap_advance(light) or self._align_unsupported:
            return None
        camera = self._acquire_camera()
        if not hasattr(camera, "wait_preview_frame"):
            return None
        if not light.film_present():
            return True
        if self._cancel.is_set():
            return None
        if not camera.is_running():
            try:
                camera.start()
            except LiveViewUnsupported:
                self._align_unsupported = True
                return None
            deadline = time.monotonic() + _PREVIEW_START_WAIT_S
            while not camera.is_running() and time.monotonic() < deadline:
                time.sleep(0.05)
        if not camera.is_running():
            return None

        state = self._gap_state
        self._align_dimmed = False
        try:
            self.status.emit(tr("Moving the film to the next frame…"))
            if state.framing_levels is None:
                seed, _ = self._auto_framing_levels(light, camera, levels)
                if seed is None:
                    return None
                width = seed.shape[1]
            else:
                self._align_dimmed = True
                fl = state.framing_levels
                light.set_color(r=fl[0], g=fl[1], b=fl[2])
                time.sleep(_LIGHT_SETTLE_S)
                _, seq = camera.wait_preview_frame(camera.preview_sequence(), timeout=_PREVIEW_FRAME_WAIT_S)
                seed, _ = camera.wait_preview_frame(seq, timeout=_PREVIEW_FRAME_WAIT_S)
                if seed is None:
                    return None
                width = seed.shape[1]

            if self._cancel.is_set():
                return None

            px_per_mm = state.px_per_mm or (width / 36.6)
            pitch_px = state.pitch_px(width)
            gap_px = state.gap_px or (_DEFAULT_GAP_RATIO * width)
            short_mm = max(26.0, pitch_px / px_per_mm - _STOP_SHORT_MM)
            # Once the film moves, never return None: the caller would run _advance_film and skip a frame.
            light.nudge_mm(short_mm)
            time.sleep(_NUDGE_SETTLE_S)

            def grab(retries: int = 1):
                for _ in range(retries + 1):
                    s = camera.preview_sequence()
                    _, s = camera.wait_preview_frame(s, timeout=_PREVIEW_FRAME_WAIT_S)
                    f, s = camera.wait_preview_frame(s, timeout=_PREVIEW_FRAME_WAIT_S)
                    if f is not None:
                        self.dock_event.emit("alignment_preview", {"frame": f})
                        return f
                    if self._cancel.is_set():
                        return None
                return None

            def finish_unverified(reason: str, extra_mm: float = _STOP_SHORT_MM) -> bool:
                if extra_mm > 0.0 and not self._cancel.is_set():
                    light.nudge_mm(extra_mm)
                    time.sleep(_NUDGE_SETTLE_S)
                state.prev_gap_x = None
                self._placement_verified = False
                self._pre_centered = True
                logger.warning("gap advance: %s; finished by learned pitch", reason)
                if not light.film_present():
                    return True
                return False

            f_gap = grab(retries=1)
            if f_gap is None:
                return finish_unverified("live view timed out after stop-short")

            base_ref = state.base_ref if state.base_ref > 0.0 else None
            if is_clear_film(f_gap, base_ref=base_ref):
                if not light.film_present():
                    logger.info("gap advance: clear film and no film at sensor; end of strip")
                    return True
                return finish_unverified("blank or very pale frame while film is still present")

            reading = find_gap_in_band(f_gap, int(width * 0.04), int(width * 0.35), expected_gap_px=gap_px)
            if reading is None:
                return finish_unverified("no inter-frame gap found in search band")

            if state.prev_gap_x is not None and reading.mode == "both":
                measured_pitch = (state.prev_center_move_mm + short_mm) * px_per_mm + (reading.center - state.prev_gap_x)
                if 0.90 * width <= measured_pitch <= 1.15 * width:
                    state.pitch_samples.append(measured_pitch)
                    del state.pitch_samples[:-8]
                    pitch_px = state.pitch_px(width)
            if reading.mode == "both":
                state.gap_px = 0.7 * gap_px + 0.3 * reading.width
                state.base_ref = reading.base

            # When Scan Data Imprint is on, capture the left-side inter-frame imprint right here at stop-short
            # (strictly forward-only: zero rewind, zero extra jogs!).
            if imprint_req is not None and not self._cancel.is_set():
                self._stage_stop_short_imprint(light, camera, imprint_req)
                fl = state.framing_levels
                if fl is not None:
                    self._align_dimmed = True
                    light.set_color(r=fl[0], g=fl[1], b=fl[2])
                    time.sleep(_LIGHT_SETTLE_S)

            want_left_px = (reading.center + pitch_px / 2.0) - (width / 2.0)
            move_mm = max(0.0, min(12.0, want_left_px / px_per_mm))
            if self._cancel.is_set():
                return False
            light.nudge_mm(move_mm)
            time.sleep(_NUDGE_SETTLE_S)
            f_cen = grab(retries=1)
            if f_cen is None:
                self._placement_verified = False
                self._pre_centered = True
                logger.warning("gap advance: final preview timed out after %.2f mm move", move_mm)
                return False
            if is_clear_film(f_cen, base_ref=state.base_ref or None) and not light.film_present():
                logger.info("gap advance: clear film after centering and no film at sensor; end of strip")
                return True

            lag, corr = measure_shift_2d(f_gap, f_cen, -int(round(want_left_px)), window=45)
            actual_left_px = -lag
            err_px = want_left_px - actual_left_px
            trim_mm = 0.0
            verified = corr >= 0.35
            if corr >= 0.35 and abs(move_mm) >= 1.5 and abs(actual_left_px) >= 20:
                px_per_mm = 0.7 * px_per_mm + 0.3 * (actual_left_px / move_mm)
                state.px_per_mm = px_per_mm
                self.rig_calibration_updated.emit(px_per_mm, state.gap_px)
            # Prefer forward-only trim; only reverse on significant overshoot and verify the correction.
            if corr >= 0.35 and err_px >= 2.5 and not self._cancel.is_set():
                trim_mm = min(1.5, err_px / px_per_mm)
                light.nudge_mm(trim_mm)
                time.sleep(_NUDGE_SETTLE_S)
                grab(retries=0)
            elif corr >= 0.35 and err_px <= -4.5 and not self._cancel.is_set():
                trim_mm = max(-1.5, err_px / px_per_mm)
                light.nudge_mm(trim_mm)
                time.sleep(_NUDGE_SETTLE_S)
                f_trim = grab(retries=0)
                if f_trim is not None:
                    t_lag, t_corr = measure_shift_2d(f_cen, f_trim, -int(round(err_px)), window=25)
                    verified = t_corr >= 0.35 and abs(err_px - (-t_lag)) <= 4.0

            state.prev_gap_x = reading.center if reading.mode == "both" else None
            state.prev_center_move_mm = move_mm + trim_mm
            self._placement_verified = verified
            logger.info(
                "gap advance: gap=%.1fpx (%s) pitch=%.1fpx move=%.2f%+.2fmm err=%+.1fpx (r=%.2f verified=%s)",
                reading.center,
                reading.mode,
                pitch_px,
                move_mm,
                trim_mm,
                err_px,
                corr,
                verified,
            )
            self._pre_centered = True
            self.status.emit(tr("The next frame is in place."))
            return False
        finally:
            if self._align_dimmed:
                light.set_color(r=levels[0], g=levels[1], b=levels[2])

    def _centre_frame(self, light, levels: tuple[int, int, int]) -> bool:
        self._align_moved = False
        camera = self._acquire_camera()
        if self._align_unsupported:
            self.status.emit(tr("Align: live view is not supported on this body."))
            return False
        if not camera.is_running():
            try:
                camera.start()
            except LiveViewUnsupported as exc:
                # Reopening from a failed live-view attempt otherwise leaves the PTP
                # session half-closed and the first capture dies with a claim error.
                self._align_unsupported = True
                logger.warning("frame auto-align disabled: %s", exc)
                try:
                    camera.stop()
                    camera.close()
                except Exception:  # noqa: BLE001
                    pass
                return False
            deadline = time.monotonic() + _PREVIEW_START_WAIT_S
            while not camera.is_running() and time.monotonic() < deadline:
                time.sleep(0.05)
        if not camera.is_running():
            self.status.emit(tr("Align: live view is not available."))
            return False
        light.set_color(r=levels[0], g=levels[1], b=levels[2])
        if self._settled_levels != tuple(levels):  # the clear-film check has just settled this colour
            time.sleep(_LIGHT_SETTLE_S)
        seq = camera.preview_sequence()
        reference = None  # the first reading that sees both borders; later readings track it

        def _measure(settle: bool = False):
            nonlocal seq, reference
            if settle:
                # The first preview after a move can have been exposed while the film still slid,
                # and it reads as a move that barely happened: measure the one after it.
                _, seq = camera.wait_preview_frame(seq, timeout=_PREVIEW_FRAME_WAIT_S)
            frame, seq = camera.wait_preview_frame(seq, timeout=_PREVIEW_FRAME_WAIT_S)
            if frame is None:
                return None
            self.dock_event.emit("alignment_preview", {"frame": frame})
            measured = measure_frame_shift(frame, reference=reference)
            if reference is None and measured.left_x is not None and measured.right_x is not None and measured.confidence >= 0.35:
                reference = measured
            return measured

        dim = framing_levels(*levels)
        if self._supports_gap_advance(light):
            tight = self._try_tight_frame_margins(light, camera, levels)
            if tight is not None:
                return tight
        first = _measure()
        if first is not None and first.confidence < 0.35:
            # The scan mix can clip the gap and a thin frame together; the framing mix keeps them apart.
            self._align_dimmed = True
            light.set_color(r=dim[0], g=dim[1], b=dim[2])
            time.sleep(_LIGHT_SETTLE_S)
            first = _measure(settle=True)
        if first is not None:
            logger.info("auto align measured %.3f mm, confidence %.3f", first.error_mm, first.confidence)
        if first is None or first.confidence < 0.35:
            self.status.emit(tr("Align: could not find the frame edge."))
            return False
        if abs(first.error_mm) < 0.12:
            self.status.emit(tr("Align: frame is already centered."))
            return True

        # A short known move reveals both the direction and the preview's mm-per-mm response.
        self.status.emit(tr("Align: measuring…"))
        # Toward the target, so the probe never pushes a border near the side out of the view.
        probe = math.copysign(0.8, -first.error_mm / (self._align_slope or -1.0))
        if self._cancel.is_set():
            return False
        light.nudge_mm(probe)
        time.sleep(_NUDGE_SETTLE_S)
        second = _measure(settle=True)
        trusted = self._align_slope
        lost = second is None or second.confidence < 0.25
        slope = 0.0 if lost else (second.error_mm - first.error_mm) / probe
        if not lost:
            logger.info("auto align response %.3f measured mm per motor mm", slope)
        if trusted is not None and (lost or slope * trusted <= 0 or not 0.5 <= abs(slope / trusted) <= 2.0):
            # The optics and the transport do not change between frames, so a response that flips
            # sign or halves is a misread preview: on a pale frame the search takes an edge inside
            # the picture for the border. The first reading and the trusted response place the frame.
            logger.warning(
                "auto align response %.3f disagrees with the trusted %.3f; placing by the trusted one, not confirmed", slope, trusted
            )
            if self._cancel.is_set():
                return False
            self._align_moved = True
            light.nudge_mm(max(-5.0, min(5.0, -(first.error_mm + trusted * probe) / trusted)))
            time.sleep(_NUDGE_SETTLE_S)
            self._align_slope = trusted
            return True
        if lost:
            light.nudge_mm(-probe)
            self.status.emit(tr("Align: frame edge lost while measuring."))
            return False
        if abs(slope) < 0.2:
            light.nudge_mm(-probe)
            self.status.emit(tr("Align: edge did not respond to the transport."))
            return False

        delta = max(-5.0, min(5.0, -second.error_mm / slope))
        final = second
        for _ in range(5):
            if abs(final.error_mm) < 0.12 or abs(delta) < 0.04 or self._cancel.is_set():
                break
            self._align_moved = True
            light.nudge_mm(delta)
            time.sleep(_NUDGE_SETTLE_S)
            measured = _measure(settle=True)
            if measured is None or measured.confidence < 0.25:
                self._align_slope = None
                self.status.emit(tr("Align: frame edge lost while measuring."))
                return False
            if trusted is not None and abs(measured.error_mm - (final.error_mm + slope * delta)) > 0.6:
                # The move was the one the response predicts, so a reading far from it is a misread.
                logger.warning("auto align reading %.3f mm is not where the move put the frame; not confirmed", measured.error_mm)
                self._align_slope = trusted
                return True
            response = (measured.error_mm - final.error_mm) / delta
            # A short move reads its own response too coarsely to replace the probe's.
            if abs(delta) >= 0.3 and abs(response) >= 0.2 and response * slope > 0:
                slope = response
            final = measured
            delta = max(-0.8, min(0.8, -final.error_mm / slope))
        remaining = abs(final.error_mm)
        self.status.emit(tr("Aligned frame ({error:.2f} mm out).", error=remaining))
        logger.info("auto align residual %.3f mm", remaining)
        # A miss forgets the trusted response, so a rig that really changed is learned again.
        self._align_slope = slope if remaining < 0.3 else None
        return remaining < 0.3

    @pyqtSlot(int, int, int, int, str)
    def set_light(self, r: int, g: int, b: int, w: int, port: str) -> None:
        """Live light control — RGB for framing/preview, or white (w) for focus."""
        try:
            self._ensure_light(port).set_color(r=r, g=g, b=b, w=w)
            self._idle_light = (r, g, b, w)
            self.light_set.emit(r, g, b, w)
        except Exception as e:
            msg = str(e)
            logger.warning("set_light failed: %s", msg)
            # A missing Scanlight is a persistent condition the Light LED already shows, so keep
            # it out of the shared status line, where it would linger and go stale.
            if not (isinstance(e, ScanlightNotFoundError) or "auto-discover" in msg or "No serial ports" in msg):
                self.error.emit(tr("Light: {e}", e=e))

    # ----- capture -----

    def _frame_done(self, req: CaptureRequest, light=None) -> None:
        """Count a shot that landed on the strip, then roll the film on."""
        if not req.is_retake:
            self._strip_frames += 1
            self._report_slot(req, light)
        self._advance_transport(req, light)

    def _report_slot(self, req: CaptureRequest, light) -> None:
        """Say where on the strip the shot frame sits, by the Dock's own frame count, so a Rescan can wind back to it."""
        position = getattr(light, "frame_position", None)
        index = position()[1] if position is not None else 0
        if index > 0:
            self.dock_event.emit("frame_shot", {"frame": req.frame_number, "index": index})

    def _wind_to(self, light, index: int) -> bool:
        """Wind the strip to frame *index* of the Dock's count by the learned spacing, and remember the way back (_unwind).
        False, with a status line, when there is no strip in the gate to wind."""
        here = light.frame_position()[1] if hasattr(light, "frame_position") else 0
        if not here or not hasattr(light, "goto_frame") or not light.film_present():
            self.status.emit(tr("The Dock reports no film in the gate. Insert the strip, then Rescan again."))
            return False
        self._rescan_home = (here, self._spacing.frame_mm(light.pitch_mm))
        self._goto(light, index, self._rescan_home[1])
        return True

    def _unwind(self, light) -> None:
        """Put the strip back at the frame that a Rescan wound it from."""
        home, self._rescan_home = self._rescan_home, None
        if home is not None and light is not None:
            self._goto(light, *home)

    def _goto(self, light, index: int, frame_mm: float) -> None:
        self.dock_event.emit("transport_busy", {})
        try:
            light.goto_frame(index, frame_mm)
        finally:
            self.dock_event.emit("transport_idle", {})

    def _advance_transport(self, req: CaptureRequest, light=None) -> None:
        """Roll the Dock to the next frame after a successful shot (not a retake). A Rescan puts the strip back instead."""
        light = light or self._light
        if req.wind_to:
            try:
                self._unwind(light)
            except Exception as e:  # noqa: BLE001  the new files have landed, so a strip left out of place must not discard them
                self.status.emit(tr("Film advance failed: {error}", error=str(e)))
            return
        if req.is_retake or light is None:
            return
        logger.info("advance transport retake=%s autoroll=%s light=%r", req.is_retake, req.autoroll, type(light).__name__)
        advance = getattr(light, "advance", None)
        if advance is None:
            return
        started = time.perf_counter()
        if req.autoroll and req.expected_frames and self._strip_frames >= req.expected_frames:
            self._end_roll(force=True)
            self.dock_event.emit("roll_end", {})
            return
        self.status.emit(tr("Advancing film…"))
        self.dock_event.emit("transport_busy", {})
        try:
            if req.autoroll:
                before = light.position_mm()
                pitch = light.pitch_mm
                distance = pitch
                if isinstance(light, LentoDock):
                    distance = self._spacing.next_advance(before, pitch, self._centered, req.frame_number)
                    advance = partial(advance, distance)
            else:
                self._spacing.break_chain()
            advance()
            if req.autoroll:
                after = light.position_mm()
                logger.info("auto roll advance: %.2f mm -> %.2f mm (pitch %.2f mm)", before, after, pitch)
                if abs(after - before - distance) > 3:
                    self.status.emit(tr("Searching for the next frame border…"))
                    self._spacing.break_chain()
                    light.find_next_border()
                if self._roll_ended.is_set() or self._cancel.is_set():
                    return
                # Film-presence telemetry stays usable without WINFILL's home reference.
                present = light.film_present() if hasattr(light, "film_present") else None
                logger.info("auto roll film present: %r", present)
                if present is False:
                    if self._end_roll():
                        self.dock_event.emit("roll_end", {})
                        return
                    logger.info(
                        "auto roll: frame %d of %d, scanning on despite the roll-end reading", self._strip_frames, req.expected_frames
                    )
                logger.info("requesting the next Auto Roll frame")
                self._scan_asked_at = time.perf_counter()
                self.scan_requested.emit()
        except Exception as e:
            # A failed advance must not discard RAW files that already landed.
            self._spacing.break_chain()
            self.status.emit(tr("Film advance failed: {error}", error=str(e)))
            self.dock_event.emit("advance_failed", {"error": str(e), "stopped": self._cancel.is_set()})
        finally:
            if self._times is not None:
                self._times.advance += time.perf_counter() - started
            self.dock_event.emit("transport_idle", {})

    @pyqtSlot(CaptureRequest)
    def run_capture(self, req: CaptureRequest) -> bool:
        """Capture one frame, or a whole strip. True when the frame is on disk; a failure or Stop
        has emitted `error` or `cancelled`."""
        # With camera centering the frame in the window is the first frame: the dock is not asked to feed
        # the strip, because a feed that fails leaves the film out of place.
        light_for_feed = self._light
        if light_for_feed is None and req.rgb_mode and (req.whole_strip or req.advance_film) and req.autoalign:
            try:
                light_for_feed = self._ensure_light(req.port)
            except Exception:
                light_for_feed = None
        centers = req.autoalign and self._supports_gap_advance(light_for_feed)
        if (req.whole_strip or req.advance_film) and not req.is_retake and not centers and not self._feed_strip(req.port):
            return False
        if req.whole_strip:
            self._run_strip(req)
            return False
        _t0 = time.perf_counter()
        self._busy.set()
        self._roll_ended.clear()
        self._centered = False
        self._settled_levels = None
        times = self._times = _FrameTimes(started=_t0, handoff=self._take_handoff(req))
        if req.is_retake:
            self._spacing.break_chain()
        self._clear_on_roll_end = req.clear_on_roll_end
        self._rescan_home = None
        if req.autoroll and not self._autoroll_session:
            self._strip_frames = 0
        self._autoroll_session = req.autoroll
        self._expected_frames = req.expected_frames if req.autoroll else 0
        try:
            if not self._holds_camera():
                self.status.emit(tr("Connecting to camera…"))
            # The same session that streams live view takes the shot: no reconnect, and the
            # preview pauses for the second or two the body needs.
            camera = self._acquire_camera()
            logger.info("run_capture setup %.0f ms", (time.perf_counter() - _t0) * 1000)

            if not req.rgb_mode:
                # Normal white-light scanning, with no Scanlight: one plain camera shot imported
                # as an ordinary single RAW, with no LED control and no triplet. The operator's
                # own light stays on, and the shutter is whatever the live-view steppers set.
                self._wait_before_capture(req.capture_delay_s)
                self.status.emit(tr("Capturing…"))
                path = capture_single(
                    camera,
                    roll_name=req.roll_name,
                    frame_number=req.frame_number,
                    output_folder=req.output_folder,
                    shutter=(req.shutters[0] or None),
                    cancel=self._cancel,
                )
                self._frame_done(req)
                self._finish_frame(req, [path])
                self._report_clipping(path)
                return True

            # RGB / white-preset captures drive the Scanlight, so it must be connected.
            light = self._ensure_light(req.port)
            if hasattr(light, "ready_for_capture"):
                light.ready_for_capture()

            def _finish_empty_roll() -> bool:
                if not req.autoroll or req.wind_to or not hasattr(light, "film_present") or light.film_present():
                    return False
                self._end_roll(force=True)
                self.dock_event.emit("roll_end", {})
                self.finished.emit([])
                return True

            if _finish_empty_roll():
                return False
            from negpy.desktop.file_manager import move_to_trash
            from negpy.services.capture import service as capture_service

            service = CaptureService(light, camera)
            if isinstance(service, capture_service.CaptureService):
                # A re-shot or rescanned frame's previous files go to the Trash, so a rescan of the wrong frame is undoable.
                service.trash = move_to_trash
            # Only the frame's last exposure leaves the light lit; an earlier one hands straight to the next.
            visible_end = None if req.infrared else req.end_light

            def _capture_ir() -> str:
                """The infrared exposure at its own shutter, with the body's shutter put back after,
                so a frame shot at the body's shutter never inherits the infrared one."""
                shutter = req.shutter_ir.strip() or None
                readable = shutter is not None and hasattr(camera, "read_settings") and hasattr(camera, "set_shutter")
                before = camera.read_settings().get("shutter", {}).get("cur", -1) if readable else -1
                try:
                    return service.capture_channel(
                        roll_name=req.roll_name,
                        frame_number=req.frame_number,
                        output_folder=req.output_folder,
                        channel=Channel.IR,
                        level=255,
                        shutter=shutter,
                        iso=req.iso or None,
                        aperture=req.aperture or None,
                        settle_s=req.settle_s,
                        cancel=self._cancel,
                        end_light=req.end_light,
                    )
                finally:
                    if isinstance(before, int) and before >= 0:
                        camera.set_shutter(before)

            def _with_ir(paths: list) -> list:
                """Append the frame's infrared exposure when the preset asks for one. The visible
                exposures are on disk by now, so a failed infrared one ends the frame without it
                instead of failing the frame, which would delete them as a partial capture."""
                if not req.infrared:
                    return paths
                self.channel.emit("IR")
                self.status.emit(tr("Capturing IR channel…"))
                try:
                    paths.append(_capture_ir())
                except Exception as exc:  # noqa: BLE001
                    logger.exception("infrared exposure failed")
                    self.status.emit(tr("Infrared exposure failed, frame kept without it: {error}", error=exc))
                self.progress.emit(1.0)
                return paths

            if req.wind_to and not self._wind_to(light, req.wind_to):
                self.finished.emit([])
                return False
            self._wait_before_capture(req.capture_delay_s)  # after the light check, so a dead light fails at once
            self._wait_while_paused()
            if self._cancel.is_set():
                raise CaptureError("Dock capture stopped")
            if req.shutters[0] and hasattr(camera, "prepare_shutter"):
                camera.prepare_shutter(req.shutters[0])
            align_started = time.perf_counter()
            if req.autoroll and not req.is_retake and hasattr(camera, "wait_preview_frame") and hasattr(light, "advance"):
                # Clear leader can still cover the presence sensor. Skip it without
                # exposing, and let the sensor (or the next picture) decide where to stop.
                for _ in range(8):
                    self._wait_while_paused()
                    if self._cancel.is_set():
                        raise CaptureError("Dock capture stopped")
                    if not camera.is_running():
                        try:
                            camera.start()
                        except LiveViewUnsupported:
                            break
                    light.set_color(r=req.levels[0], g=req.levels[1], b=req.levels[2])
                    time.sleep(_LIGHT_SETTLE_S)
                    self._settled_levels = tuple(req.levels)
                    # The first JPEG can still show the light/motion transition.
                    _, seq = camera.wait_preview_frame(camera.preview_sequence(), timeout=_PREVIEW_FRAME_WAIT_S)
                    frame, _ = camera.wait_preview_frame(seq, timeout=_PREVIEW_FRAME_WAIT_S)
                    clear = frame is not None and is_clear_film(frame)
                    logger.info("auto roll clear-film check: %s (preview %s)", clear, "ready" if frame is not None else "unavailable")
                    if not clear:
                        break
                    if self._cancel.is_set():
                        raise CaptureError("Dock capture stopped")
                    logger.info("auto roll skipping clear film without an exposure")
                    self.dock_event.emit("transport_busy", {})
                    self._spacing.break_chain()
                    try:
                        light.advance()
                    finally:
                        self.dock_event.emit("transport_idle", {})
                    if _finish_empty_roll():
                        return False
                else:
                    raise CaptureError("No picture found after eight clear-film advances; check the film and exposure.")
            if req.autoalign and hasattr(light, "nudge_mm"):
                try:
                    aligned = self._align_frame(light, req.levels)
                    self._centered = bool(aligned)
                except Exception as exc:  # noqa: BLE001 — alignment must not lose the scan
                    logger.warning("frame auto-align failed: %s", exc)
                    aligned = True
                if req.autoroll and not aligned and self._align_moved:
                    # The align moved the film and could not centre it, so the frame would be shot
                    # off-centre: Auto Roll stops for a look instead of saving it.
                    raise CaptureError(f"Frame {req.frame_number} could not be centered. Check the framing, then start Scan to resume.")
                if req.wind_to and not aligned and self._align_moved:
                    self.status.emit(
                        tr(
                            "Frame {frame} could not be centered. Its files stay. Check the framing, then Rescan again.",
                            frame=req.frame_number,
                        )
                    )
                    self._unwind(light)
                    self.finished.emit([])
                    return False
            times.align = time.perf_counter() - align_started
            if _finish_empty_roll():
                return False
            if req.white_mode:  # one broadband white exposure (slide / B&W), no RGB triplet
                self.status.emit(tr("Capturing white frame…"))
                path = service.capture_white(
                    roll_name=req.roll_name,
                    frame_number=req.frame_number,
                    output_folder=req.output_folder,
                    w_level=req.w_level,
                    shutter=req.shutter_w or None,
                    settle_s=req.settle_s,
                    cancel=self._cancel,
                    end_light=visible_end,
                )
                self._frame_done(req, light)
                self._finish_frame(req, _with_ir([path]))
                if not hasattr(light, "advance"):  # a transport has moved the film on: Retake would shoot the next frame
                    self._report_clipping(path)
                return True

            settings = CaptureSettings(
                roll_name=req.roll_name,
                frame_number=req.frame_number,
                output_folder=req.output_folder,
                levels=req.levels,
                settle_s=req.settle_s,
                inter_exposure_delay_s=req.inter_exposure_delay_s,
                shutters=_shutters_or_none(req.shutters),
                iso=req.iso or None,  # force the preset's exposure on the body before each shot
                aperture=req.aperture or None,
                firmware_sync=req.firmware_sync,
            )
            if req.single_capture:  # one narrowband exposure, imported as an ordinary single RAW
                self.status.emit(tr("Capturing…"))
                path = service.capture_rgb_single(settings, cancel=self._cancel, end_light=visible_end)
                self._frame_done(req, light)
                self._finish_frame(req, _with_ir([path]))
                if not hasattr(light, "advance"):  # a transport has moved the film on: Retake would shoot the next frame
                    self._report_clipping(path)
                return True

            if req.blend_capture:  # R, G and B in turn inside one Bulb exposure, imported as a single RAW
                self.status.emit(tr("Capturing Blend exposure…"))
                path = service.capture_blend(
                    settings,
                    seconds=_blend_seconds(camera, req.shutters[0]),
                    release=BulbRelease(req.bulb_release),
                    cancel=self._cancel,
                    on_channel=self.channel.emit,
                    end_light=visible_end,
                    keep_bulb=req.keep_bulb,
                    on_closed=self._after_shutter,
                )
                self._frame_done(req, light)
                self._finish_frame(req, _with_ir([path]))
                if not hasattr(light, "advance"):  # a transport has moved the film on: Retake would shoot the next frame
                    self._report_clipping(path)
                return True

            if tuple(req.channels) != ("R", "G", "B"):  # a subset of the visible exposures, each shot alone
                paths = []
                last = [ch for ch in CAPTURE_ORDER if ch.letter in req.channels][-1:]
                for i, ch in enumerate(CAPTURE_ORDER):
                    if ch.letter not in req.channels:
                        continue
                    self.channel.emit(ch.letter)
                    self.status.emit(tr("Capturing {channel} channel…", channel=ch.letter))
                    paths.append(
                        service.capture_channel(
                            roll_name=req.roll_name,
                            frame_number=req.frame_number,
                            output_folder=req.output_folder,
                            channel=ch,
                            level=req.levels[i] or 255,
                            shutter=req.shutters[i].strip() or None,
                            iso=req.iso or None,
                            aperture=req.aperture or None,
                            settle_s=req.settle_s,
                            cancel=self._cancel,
                            end_light=visible_end if [ch] == last else None,
                        )
                    )
                self._frame_done(req, light)
                self._check_clipping_later(paths, req.frame_number)
                self._finish_frame(req, _with_ir(paths))
                return True

            self.status.emit(tr("Capturing R / G / B…"))
            _names = {"R": mark("red"), "G": mark("green"), "B": mark("blue")}

            def _on_channel(letter: str) -> None:
                self.channel.emit(letter)
                self.status.emit(tr("Capturing {value} channel…", value=tr(_names.get(letter, letter))))

            exposures_started = time.perf_counter()
            if req.scan_imprint and self._supports_gap_advance(light):
                final_paths = self._capture_triplet_with_imprint(req, light, service, settings, _on_channel, visible_end)
                times.exposures = time.perf_counter() - exposures_started
                self._frame_done(req, light)
                self._log_frame_times(req)
                self._finish_frame(req, _with_ir(final_paths))
                return True

            result = service.capture_triplet(
                settings,
                progress=lambda f: self.progress.emit(f * (0.75 if req.infrared else 1.0)),
                cancel=self._cancel,
                on_channel=_on_channel,
                before_channel=self._wait_while_paused,
                end_light=visible_end,
            )
            times.exposures = time.perf_counter() - exposures_started

            self._frame_done(req, light)
            self._log_frame_times(req)
            self._check_clipping_later(result.paths, req.frame_number)
            self._finish_frame(req, _with_ir(result.paths))
            return True
        except Exception as e:
            self._cleanup_partial_frame(req)  # keep the folder a clean multiple of 3 for NegPy's grouper
            if self._cancel.is_set():
                # Deliberate cancellation is not a camera failure. The staged capture was
                # discarded before promotion, so keep the healthy live-view session.
                self._rescan_home = None  # a Stop leaves the strip where it is
                self.cancelled.emit()
                return False
            self._close_camera()  # discard a possibly-broken held session
            logger.exception("capture failed")
            try:
                self._unwind(self._light)
            except Exception:  # noqa: BLE001  the failure being reported is the one that matters
                logger.exception("could not put the strip back after a failed Rescan")
            self.error.emit(str(e))
            return False
        finally:
            self._settled_levels = None
            self._busy.clear()

    def _check_clipping_later(self, paths: list, frame_number: int) -> None:
        """Check the exposures for clipped highlights on another thread: the unpack must not hold up the next frame."""
        threading.Thread(target=self._check_clipping, args=(list(paths), frame_number), name="capture-clipping", daemon=True).start()

    def _check_clipping(self, paths: list, frame_number: int) -> None:
        try:
            from negpy.services.capture.clipping import clipped_channels

            with self._clip_lock:
                clipped = clipped_channels(paths)
        except Exception:  # noqa: BLE001  the check informs the operator and must never end a scan
            logger.exception("clipping check failed for frame %d", frame_number)
            return
        if clipped:
            logger.warning("frame %d clipped: %s", frame_number, ", ".join(f"{letter} {share:.2%}" for letter, share in clipped.items()))
            self.clipping_checked.emit(paths, frame_number, clipped)

    def _take_handoff(self, req: CaptureRequest) -> float:
        """Seconds since the last frame asked for this one. 0 for a first frame, a manual scan or a long pause."""
        asked, self._scan_asked_at = self._scan_asked_at, None
        if asked is None or not req.autoroll:
            return 0.0
        gap = time.perf_counter() - asked
        return gap if 0.0 <= gap <= _HANDOFF_MAX_S else 0.0

    def _log_frame_times(self, req: CaptureRequest) -> None:
        """One line per Auto Roll frame that says where its seconds went."""
        t = self._times
        if t is None or not req.autoroll:
            return
        total = t.handoff + time.perf_counter() - t.started
        other = max(0.0, total - t.handoff - t.exposures - t.advance - t.align)
        logger.info(
            "auto roll frame %d: exposures %.1f s, advance %.1f s, align %.1f s, handoff %.1f s, other %.1f s, total %.1f s",
            req.frame_number,
            t.exposures,
            t.advance,
            t.align,
            t.handoff,
            other,
            total,
        )

    def _clear_staged_imprint(self) -> None:
        staged = self._staged_imprint
        self._staged_imprint = None
        if staged is not None:
            try:
                staged[0].cleanup()
            except Exception:
                pass

    def _stage_stop_short_imprint(self, light, camera, req: CaptureRequest) -> None:
        """Shoot the next frame's left-side inter-frame imprint while already paused at stop-short."""
        import tempfile

        self._clear_staged_imprint()
        tmp = tempfile.TemporaryDirectory(prefix="negpy-imprint-stopshort-")
        try:
            self.status.emit(tr("Moving to capture the data imprint…"))
            service = CaptureService(light, camera)
            settings = CaptureSettings(
                roll_name=req.roll_name,
                frame_number=req.frame_number,
                output_folder=tmp.name,
                levels=req.levels,
                settle_s=req.settle_s,
                inter_exposure_delay_s=req.inter_exposure_delay_s,
                shutters=_shutters_or_none(req.shutters),
                iso=req.iso or None,
                aperture=req.aperture or None,
                firmware_sync=req.firmware_sync,
            )
            res = service.capture_triplet(
                settings,
                cancel=self._cancel,
                before_channel=self._wait_while_paused,
                end_light=None,
            )
            self._staged_imprint = (tmp, list(res.paths))
        except Exception as exc:  # noqa: BLE001
            logger.warning("stop-short imprint capture failed: %s", exc)
            try:
                tmp.cleanup()
            except Exception:
                pass

    def _capture_triplet_with_imprint(self, req: CaptureRequest, light, service, settings, on_channel, visible_end) -> list[str]:
        """Shoot the centered picture triplet paired with its left-side inter-frame data imprint,
        stitch into one wider 16-bit linear TIFF, and OCR the imprint into EXIF metadata."""
        import shutil
        import tempfile

        from negpy.services.capture.imprint import build_imprint_tiff_from_captures

        staged = self._staged_imprint
        self._staged_imprint = None
        with tempfile.TemporaryDirectory(prefix="negpy-imprint-") as scratch_dir:
            try:
                main_dir = os.path.join(scratch_dir, "main")
                imp_dir = os.path.join(scratch_dir, "imprint")
                os.makedirs(main_dir, exist_ok=True)
                os.makedirs(imp_dir, exist_ok=True)

                if staged is not None:
                    imp_paths = staged[1]
                else:
                    # First frame of strip: briefly shift back to expose the leading (left) gap, then step forward into center.
                    self.status.emit(tr("Moving to capture the data imprint…"))
                    light.nudge_mm(-_IMPRINT_OFFSET_MM)
                    time.sleep(_NUDGE_SETTLE_S)
                    imp_settings = replace(settings, output_folder=imp_dir)
                    imp_res = service.capture_triplet(
                        imp_settings,
                        progress=lambda f: self.progress.emit(f * 0.45),
                        cancel=self._cancel,
                        on_channel=on_channel,
                        before_channel=self._wait_while_paused,
                        end_light=None,
                    )
                    imp_paths = imp_res.paths
                    if self._cancel.is_set():
                        raise CaptureError("Capture canceled")
                    light.nudge_mm(_IMPRINT_OFFSET_MM)
                    time.sleep(_NUDGE_SETTLE_S)

                main_settings = replace(settings, output_folder=main_dir)
                main_res = service.capture_triplet(
                    main_settings,
                    progress=lambda f: self.progress.emit(0.45 + f * 0.45),
                    cancel=self._cancel,
                    on_channel=on_channel,
                    before_channel=self._wait_while_paused,
                    end_light=visible_end,
                )

                self.status.emit(tr("Stitching frame with data imprint and reading EXIF…"))
                os.makedirs(req.output_folder, exist_ok=True)
                out_name = f"{req.roll_name}_Frame{req.frame_number:03d}_imprint.tif"
                out_path = os.path.join(req.output_folder, out_name)
                try:
                    stitched = build_imprint_tiff_from_captures(main_res.paths, imp_paths, out_path, side="left")
                except Exception as exc:  # noqa: BLE001 — never lose the centered frame if imprint stitch fails
                    logger.warning("imprint stitch failed on frame %d: %s; saving centered triplet", req.frame_number, exc)
                    saved: list[str] = []
                    for src in main_res.paths:
                        dst = os.path.join(req.output_folder, os.path.basename(src))
                        shutil.copy2(src, dst)
                        saved.append(dst)
                    self.status.emit(tr("Imprint stitch failed on frame {frame}; saved the centered frame.", frame=req.frame_number))
                    return saved

                data = stitched.imprint_data
                payload = {
                    "picture_rect": stitched.picture_rect,
                    "crop_rect": stitched.crop_rect,
                    "exposure_override": data.exposure_override(),
                    "focal_length_mm": data.focal_length_mm,
                    "capture_date": data.capture_date,
                }
                self.imprint_frame_ready.emit(out_path, payload)
                self.progress.emit(1.0)
                return [out_path]
            finally:
                if staged is not None:
                    try:
                        staged[0].cleanup()
                    except Exception:
                        pass

    def _finish_frame(self, req: CaptureRequest, paths: list) -> None:
        """Report the frame, then move the film when asked. The import starts at once; the next
        capture waits on this thread until the film is in place. A Retake never moves the film."""
        self.frame_number_captured.emit(req.frame_number)
        self.finished.emit(paths)
        if req.advance_film and not req.is_retake:
            self._advance_film(req.port)

    def _feed_strip(self, port: str) -> bool:
        """Feed a strip that waits at the light's entrance to its first frame. False when the feed
        failed and `error` has been emitted."""
        try:
            light = self._ensure_light(port)
            if not getattr(light, "strip_waiting", lambda: False)():
                return True
            self.status.emit(tr("Feeding the strip to the first frame…"))
            light.insert_strip()
        except Exception as exc:  # noqa: BLE001
            logger.exception("strip feed failed")
            self.error.emit(tr("The dock did not feed the strip: {error}. Insert it again.", error=exc))
            return False
        return True

    def _advance_film(self, port: str, eject: bool = True) -> Optional[bool]:
        """Move the light's film one frame. True at the end of the strip, False when the next frame
        is in place, None when the light has no film transport or the move failed. With `eject`,
        the strip leaves the dock at its end."""
        try:
            light = self._ensure_light(port)
            advance = getattr(light, "advance_frame", None)
            if advance is None:
                return None
            self.status.emit(tr("Moving the film to the next frame…"))
            at_end = advance() is None
        except Exception as exc:  # noqa: BLE001
            logger.exception("film advance failed")
            self.status.emit(tr("The film did not move: {error}. Move it with the dock's buttons.", error=exc))
            return None
        if not at_end:
            self.status.emit(tr("The next frame is in place."))
            return False
        if not eject:
            return True
        # The last frame stops in the window, short of the exit.
        if self._eject(light) is not False:
            self.status.emit(tr("End of the strip. Insert the next strip."))
        return True

    def _eject(self, light) -> Optional[bool]:
        """True when the strip is out, False when the eject failed, None for a light that has no eject."""
        eject = getattr(light, "eject", None)
        if eject is None:
            return None
        try:
            self.status.emit(tr("Ejecting the film…"))
            eject()
        except Exception as exc:  # noqa: BLE001
            logger.exception("eject failed")
            self.status.emit(tr("The film did not eject: {error}. Use the dock's buttons.", error=exc))
            return False
        return True

    @pyqtSlot(str)
    def eject_film(self, port: str) -> None:
        """The Eject button: move the strip out of a light with a film transport."""
        try:
            light = self._ensure_light(port)
        except Exception as exc:  # noqa: BLE001
            self.status.emit(tr("The film did not eject: {error}. Use the dock's buttons.", error=exc))
            return
        if self._eject(light):
            self.status.emit(tr("The film is out. Insert the next strip."))

    def _run_strip(self, req: CaptureRequest) -> None:
        """Scan frame after frame, moving the film after each, until the strip ends, a frame fails
        or Stop. At the end the strip leaves the dock; with `strip_flat`, the empty dock is shot next.
        The dock cannot advance after it moves the film out of the window and back, so the flat
        never comes first."""
        scanned, at_end = 0, False
        self._gap_state.reset_strip()
        self._pre_centered = False
        self._placement_verified = True
        self._clear_staged_imprint()
        try:
            for frame_number in range(req.frame_number, req.frame_number + _STRIP_FRAME_LIMIT):
                if self._cancel.is_set():
                    self.cancelled.emit()
                    return
                one = replace(
                    req,
                    frame_number=frame_number,
                    whole_strip=False,
                    autoroll=False,
                    strip_flat=False,
                    advance_film=False,
                    keep_bulb=True,
                )
                early = _EarlyAdvance()
                if req.blend_capture:
                    self._after_shutter = lambda: self._start_advance(req.port, early)
                try:
                    captured = self.run_capture(one)
                finally:
                    self._after_shutter = None
                    if early.thread is not None:
                        early.thread.join()
                if not captured:
                    if early.thread is not None:
                        self.status.emit(
                            tr(
                                "Frame {frame} failed after the film moved on. Move the film back one frame, then click Retake.",
                                frame=frame_number,
                            )
                        )
                    return
                if not self._placement_verified:
                    self.frame_uncertain.emit(frame_number, tr("Centering could not be verified for frame {frame}.", frame=frame_number))
                scanned += 1
                if early.thread is not None:
                    moved = early.moved
                elif req.autoalign and not req.blend_capture:
                    try:
                        light = self._ensure_light(req.port)
                        if self._supports_gap_advance(light):
                            next_imp = replace(req, frame_number=frame_number + 1) if req.scan_imprint else None
                            moved = self._advance_and_center_by_gap(light, req.levels, imprint_req=next_imp)
                            if moved is None and not self._cancel.is_set():
                                moved = self._advance_film(req.port, eject=False)
                        else:
                            moved = self._advance_film(req.port, eject=False)
                    except Exception as exc:  # noqa: BLE001
                        if self._cancel.is_set():
                            self.cancelled.emit()
                            return
                        logger.exception("film advance failed during strip scan")
                        self.error.emit(tr("Film advance: {error}", error=exc))
                        break
                else:
                    moved = self._advance_film(req.port, eject=False)
                if moved is None:
                    break
                if moved:
                    at_end = True
                    break
        finally:
            self._pre_centered = False
            self._clear_staged_imprint()
            self._release_bulb()  # before the flat, which meters from the camera's own shutter step
        flat_error = ""
        if at_end and self._eject(self._ensure_light(req.port)) and req.strip_flat and not self._cancel.is_set():
            try:
                self.flat_captured.emit(self._capture_flat(req))
            except Exception as exc:  # noqa: BLE001
                if not self._cancel.is_set():
                    logger.exception("flat field capture failed")
                    flat_error = tr("Flat Field: {error}", error=exc)
        self.strip_finished.emit(scanned, at_end)
        if flat_error:
            self.status.emit(flat_error)

    def _start_advance(self, port: str, result: "_EarlyAdvance") -> None:
        """Move the film on a thread of its own once a Blend frame's shutter has closed, so the move
        overlaps the camera's processing of the shot. `result` gets the thread and the move's outcome."""

        def _run() -> None:
            result.moved = self._advance_film(port, eject=False)

        result.thread = threading.Thread(target=_run, name="film-advance", daemon=True)
        result.thread.start()

    def _release_bulb(self) -> None:
        """Put back the shutter step a Blend strip held at Bulb. A failure is logged, never raised:
        the next plain capture and the session's close put it back as well."""
        release = getattr(self._camera, "release_bulb", None)
        if release is None:
            return
        try:
            release()
        except Exception:  # noqa: BLE001
            logger.exception("could not put the camera's shutter back after the strip")

    def _capture_flat(self, req: CaptureRequest) -> str:
        """Shoot the empty dock at the frame's LED levels and a shutter that puts the brightest
        channel in range. The file goes beside the Flat Field profiles, never into the roll."""
        from negpy.services.capture.meter import shutter_at_most

        camera = self._acquire_camera()
        light = self._ensure_light(req.port)
        ladder = scan_ladder(req.shutter_ladder)
        start = next((label for label in (req.shutters[0], _current_shutter(camera)) if label), "")
        if not ladder or not start:
            raise CaptureError(tr("The camera reports no shutter speeds."))
        shutter = shutter_at_most(true_seconds(start, ladder) * _FLAT_START_FACTOR, ladder) or ladder[0]
        folder = os.path.join(APP_CONFIG.flatfield_dir, "references")
        service = CaptureService(light, camera)
        self.status.emit(tr("Shooting the Flat Field on the empty dock…"))
        for _attempt in range(_FLAT_ATTEMPTS):
            settings = CaptureSettings(
                roll_name=f"{req.roll_name}_FlatField",
                frame_number=0,
                output_folder=folder,
                levels=req.levels,
                settle_s=req.settle_s,
                shutters=(shutter, shutter, shutter),
                iso=req.iso or None,
                aperture=req.aperture or None,
            )
            path = service.capture_rgb_single(settings, cancel=self._cancel)
            peak = _flat_peak(path)
            if _FLAT_LOW <= peak <= _FLAT_HIGH:
                return path
            factor = _FLAT_CLIPPED_STEP if peak > _FLAT_HIGH else _FLAT_TARGET / max(peak, 1e-3)
            better = shutter_at_most(true_seconds(shutter, ladder) * factor, ladder)
            if better is None or better == shutter:
                break
            shutter = better
        if peak <= _FLAT_HIGH:
            return path  # darker than ideal, but unclipped: the gain is a ratio
        raise CaptureError(tr("The Flat Field clips at the fastest shutter. Close the aperture or lower the ISO."))

    def _report_clipping(self, path: str) -> None:
        """Emit `clipped` when a single-file capture clips as Meter judges a probe. Runs after
        `finished`, so the import does not wait; a failed check never fails the frame."""
        from negpy.infrastructure.capture.raw_demosaic import linear_demosaic
        from negpy.services.capture.meter import picture_clipping

        try:
            share = picture_clipping(linear_demosaic(path, half_size=True))
        except Exception:  # noqa: BLE001
            logger.exception("clipping check failed: %s", path)
            return
        if share is not None:
            self.clipped.emit(path, share)

    def _wait_before_capture(self, delay_s: float) -> None:
        """Hold the first exposure for `delay_s`; Stop ends the wait as a cancellation."""
        if delay_s <= 0:
            return
        deadline = time.monotonic() + delay_s
        while (left := deadline - time.monotonic()) > 0:
            self.countdown.emit(math.ceil(left))
            if self._cancel.wait(min(left, 1.0)):
                raise CaptureError(tr("canceled before the first exposure"))
        self.countdown.emit(0)

    def _cleanup_partial_frame(self, req: CaptureRequest) -> None:
        """After a cancelled/failed capture, delete this frame's exposures so the output
        folder stays a clean multiple of three. NegPy groups triplets by consecutive
        sort order, so 1–2 leftover exposures would shift every following frame's grouping.

        Skipped for white-light captures (a single frame is already complete, not a triplet)
        and for retakes (the frame existed complete; overwriting leaves three files in place).
        """
        if req.white_mode or req.single_capture or req.blend_capture or req.is_retake or not req.rgb_mode:
            return  # single-file captures (white / single RGB / normal) aren't triplets → nothing to keep aligned
        prefix = f"{req.roll_name}_Frame{req.frame_number:03d}_"  # trailing _ → only channel files
        try:
            names = os.listdir(req.output_folder)
        except OSError:
            return
        for name in names:
            if name.startswith(prefix):  # any RAW suffix — the camera chose it
                path = os.path.join(req.output_folder, name)
                try:
                    os.remove(path)
                    logger.info("removed partial capture file %s", path)
                except OSError:
                    logger.exception("could not remove partial capture file %s", path)

    def cancel(self) -> None:
        self._cancel.set()
        if self._light is not None and hasattr(self._light, "stop_motion"):
            try:
                self._light.stop_motion()  # type: ignore[union-attr]
            except Exception:
                logger.debug("Dock motor stop failed", exc_info=True)

    def arm(self) -> None:
        """Clears a Stop left from an earlier run. Called on the GUI thread before dispatch,
        so a Stop pressed before the queued run starts is kept."""
        self._cancel.clear()

    @pyqtSlot(str)
    def poll_light_temp(self, port: str) -> None:
        """Read the Scanlight's cached LED temperature (telemetry, no serial request, no
        camera) and emit it. Safe to call even during live-view/scan — the light is a
        separate device from the camera's single SDK session."""
        temp = None
        try:
            temp = self._ensure_light(port).last_temp_c
        except Exception:
            pass
        self.light_temp_polled.emit(temp)

    @pyqtSlot(str)
    def poll_presence(self, port: str) -> None:
        """Whether a camera and the Scanlight are there to capture with. Enumerates the bus and
        never opens the body, so a caller that owns no camera window leaves no claim behind."""
        try:
            camera = bool(list_cameras()) and not self._claimed_elsewhere
        except Exception:
            camera = False
        try:
            self._ensure_light(port).describe()
            light = True
        except Exception:
            light = False
        self.presence_polled.emit(camera, light)

    @pyqtSlot(str)
    def poll_connection(self, port: str) -> None:
        """Lightweight presence check for the auto-connect UI: is a body enumerated, and is
        the light up? Off the UI thread; called on a timer. Enumerating does not claim the
        camera, so this is safe to run while live view streams."""
        status = {
            "usb_ok": False,
            "usb_model": "",
            "light_ok": False,
            "light_detail": "not connected",
            "light_has_white": True,
            "light_has_ir": False,
            "light_moves_film": False,
            "usb_claimed_elsewhere": False,
            # Advertised abilities of the last body opened. Optimistic until a session has been
            # opened: never grey a control out on an uninspected body.
            "camera_preview": True,
            "camera_config": True,
        }
        try:
            # Always ask the bus, never our own handle: unplugging the camera leaves the handle
            # behind and it reports "connected" forever. Enumerating does not claim the device,
            # so this is safe even mid-stream.
            found = list_cameras()
            if found:
                identify = not self._model and not self._identify_attempted
                if (self._claimed_elsewhere or identify) and not self._holds_camera():
                    # One probe open (open, read, close), for two jobs. Safe in both states
                    # because we hold no session ourselves:
                    # * First sight of a body: read its real model name. libgphoto2's database
                    #   labels newer bodies "USB PTP Class Camera" (#431), and only the device
                    #   knows its name. Tried ONCE per bus appearance, so a body that fails to
                    #   open for other reasons is not hammered every tick. This also detects a
                    #   foreign claim before the user's first live-view or scan attempt.
                    # * Claimed verdict standing: retry until the other app lets go. Only an
                    #   open can clear the verdict, and Scan and Calibrate are gated while it
                    #   stands, so without this the dot stayed red after Preview closed.
                    self._identify_attempted = True
                    try:
                        self._acquire_camera()
                        # The claim is kept, never handed back. A freed PTP interface is taken by
                        # the OS camera daemon within seconds and held for minutes, so a probe that
                        # opened and closed left the user's first live view or scan refused. The
                        # poll runs only while the camera panel is visible, so holding follows the
                        # user; the last camera window closing still releases it.
                    except Exception:
                        pass  # verdict already updated by _acquire_camera's except paths
                # A body on the bus that refused our last open, because another app holds the
                # claim, is not usable. Surface that instead of a healthy "connected" dot.
                status["usb_ok"], status["usb_model"] = True, self._model or found[0]["model"]
                status["usb_claimed_elsewhere"] = self._claimed_elsewhere
                # Nothing republishes the body's settings while no preview streams, so the poll
                # does: the card's exposure steppers fill before Live View ever opens.
                publish = getattr(self._camera, "publish_settings", None) if self._holds_camera() else None
                if publish is not None:
                    publish()
                if self._caps is not None:
                    status["camera_preview"], status["camera_config"] = self._caps.preview, self._caps.config
            elif self._claimed_elsewhere:
                # A claimed body routinely DROPS OFF gphoto's enumeration while the other app
                # holds it, because macOS's daemons answer the bus in our stead. That flapping
                # is part of the claimed state, not an unplug: clearing the verdict here made
                # the dot snap back to green one poll tick after the failed open.
                status["usb_ok"], status["usb_claimed_elsewhere"] = True, True
                status["usb_model"] = self._model or "USB PTP Class Camera"
            else:
                # A genuinely absent body, with no claim verdict standing: forget its name and
                # allow a fresh identify, since the next body to appear may be a different one.
                self._model = ""
                self._identify_attempted = False
                self._caps = None  # the next body may be a different one
                if self._camera is not None:
                    logger.info("camera disappeared from the bus — dropping the session")
                    self._close_camera()
        except CameraUnavailable as e:
            status["usb_model"] = str(e)
        except Exception:
            logger.exception("camera poll failed")
        try:
            light = self._ensure_light(port)
            if getattr(light, "model", ""):
                light.get_fw_version()  # raises on a dead link, so the status below is of a live Dock
                status["light_ok"] = True
                status["light_detail"] = f"Lento Dock {light.model}mm (fw {light.fw})"
                status["light_has_white"] = True
                status["light_has_ir"] = False
                status["dock_model"] = light.model
                status["dock_state"] = dict(light.state)
                status["dock_settings"] = dict(light.settings)
                status["dock_needs_sync"] = light.needs_sync
            else:
                detail, has_white, has_ir = light.describe()
                status["light_ok"], status["light_detail"] = True, detail
                status["light_has_white"], status["light_has_ir"] = has_white, has_ir
                info = getattr(light, "info", None)
                if info is not None and getattr(info, "model", ""):
                    status["light_model"] = info.model
                dock_format = getattr(light, "dock_format", None)
                if callable(dock_format):
                    status["light_format"] = dock_format()
            status["light_moves_film"] = hasattr(light, "advance_frame")
        except Exception:
            pass
        self.poll_status.emit(status)

    # ----- live view -----

    @pyqtSlot(LiveViewRequest)
    def start_live_view(self, req: LiveViewRequest) -> None:
        try:
            camera = self._acquire_camera()
            camera.start_preview()  # capture-only sessions must enable the stream
            self.live_view_started.emit(camera.jpeg_path)
        except LiveViewUnsupported as e:
            # Not a failure: the body scans fine, it only has no preview to show. Reported on
            # its own signal, so the scan window opens without a stream instead of erroring.
            logger.info("live view unavailable: %s", e)
            self.live_view_unsupported.emit(str(e))
        except Exception as e:
            logger.exception("start_live_view failed")
            self.error.emit(tr("Live view: {e}", e=e))

    @pyqtSlot()
    def stop_live_view(self) -> None:
        """Stop the preview thread but keep the session — a scan still needs it."""
        if self._camera is not None:
            try:
                self._camera.stop()
            except Exception:
                logger.exception("error stopping live view")

    @pyqtSlot()
    def close_camera_session(self) -> None:
        """Release the held PTP session (called once neither the scan window nor the
        preset-calibration pop-up is open). Some bodies (Fuji in particular) get stuck
        in a tethered-capture state on the camera side until the session is cleanly
        exited — leaving it open past the last window that uses it makes the *next*
        connection attempt hang rather than reconnect."""
        self._close_camera()

    def _camera_control_failed(self, action: str, exc: Exception) -> None:
        """Turn a failed Qt camera-control callback into a recoverable disconnect."""
        logger.exception("%s failed", action)
        self._close_camera()
        self.error.emit(tr("Camera control failed: {exc}. Reconnect and try again.", exc=exc))

    @pyqtSlot(bool)
    def set_focus_magnifier(self, on: bool) -> None:
        """Toggle the camera's hardware focus magnifier."""
        try:
            if self._holds_camera():
                self._camera.set_focus_magnifier(on)
        except Exception as exc:  # noqa: BLE001 — exceptions cannot cross a Qt slot
            self._camera_control_failed("set_focus_magnifier", exc)

    @pyqtSlot(int, int)
    def set_focus_magnifier_pos(self, x: int, y: int) -> None:
        """Aim the magnifier at (x, y) on the 640x480 preview grid."""
        try:
            if self._holds_camera():
                self._camera.set_focus_magnifier_at(x, y)
        except Exception as exc:  # noqa: BLE001 — exceptions cannot cross a Qt slot
            self._camera_control_failed("set_focus_magnifier_pos", exc)

    @pyqtSlot(str, int, str)
    def set_camera_setting(self, which: str, raw: int, label: str = "") -> None:
        """Change a live camera setting (iso/shutter/wb/aperture); `raw` is a choice index and
        `label` the text the panel shows for it, which the body must still list there. Takes the
        session like a scan does: the card's steppers write with no Live View window open, after
        the window's close released it."""
        try:
            if self._claimed_elsewhere and not self._holds_camera():
                return  # the camera dot already says another app holds it; the poll's retry clears that
            cam = self._acquire_camera()
            {
                "iso": cam.set_iso,
                "shutter": cam.set_shutter,
                "aperture": cam.set_aperture,
            }.get(which, lambda _r, _l=None: None)(*((raw, label) if label else (raw,)))
        except Exception as exc:  # noqa: BLE001 — exceptions cannot cross a Qt slot
            self._camera_control_failed("set_camera_setting", exc)
        finally:
            self.camera_setting_applied.emit(which)

    # ----- calibration -----

    @pyqtSlot(CalibrationRequest)
    def run_calibration(self, req: CalibrationRequest) -> None:
        try:
            import tempfile

            from negpy.infrastructure.capture.raw_demosaic import linear_demosaic

            light = self._ensure_light(req.port)
            if not self._holds_camera():
                self.status.emit(tr("Connecting to camera…"))
            camera = self._acquire_camera()  # the same session live view streams on
            # Half-res decode: calibration only meters a uniform base patch, so it is much
            # faster. The raw-Bayer clip check stays full-res, and the scans still decode
            # full-res.
            service = CalibrationService(light, camera, lambda p: linear_demosaic(p, half_size=True), settle_s=req.settle_s)
            # Calibration fires several throwaway RAWs. Keep them outside the user's roll: the
            # camera replaces `.raw` with its own suffix, so deleting one guessed filename left
            # files behind and could overwrite a user file of that name. A directory boundary
            # cleans every suffix on every success, error and cancel path.
            with tempfile.TemporaryDirectory(prefix="negpy-calibration-") as scratch_dir:
                scratch = os.path.join(scratch_dir, "capture.raw")
                result = service.calibrate(
                    req.roi,
                    scratch,
                    start_levels=req.start_levels,
                    start_shutter=req.start_shutter,  # normalized to the live ISO/aperture by the sidebar
                    target_fraction=req.target_fraction,
                    candidates=req.shutter_candidates,  # empty → calibrate falls back to the built-in ladder
                    progress=self.calibration_progress.emit,
                    cancel=self._cancel,
                    single_capture=req.single_capture,
                    measure_sensor=req.measure_sensor,
                )
            self.calibration_finished.emit(result)
        except CalibrationExposureError as e:
            # An expected outcome, not a broken session: the target is unreachable at these
            # aperture and hardware limits. Keep the camera claim, since the user adjusts the
            # aperture and retries at once and a reconnect would cost seconds for nothing.
            logger.info("calibration aborted: %s", e)
            self.calibration_exposure.emit(e.status)
        except Exception as e:
            self._close_camera()  # discard a possibly-broken held session
            if self._cancel.is_set():
                self.cancelled.emit()
                return
            logger.exception("calibration failed")
            self.error.emit(tr("Calibration: {e}", e=e))

    @pyqtSlot(ExposureProbeRequest)
    def run_exposure_probe(self, req: ExposureProbeRequest) -> None:
        """One probe under the light as lit, at the body's current exposure, into a scratch
        directory the way calibration shoots; the reading says which shutter to set."""
        # Every outcome reports exactly once, tagged with the session that asked: a reading, a
        # failure that kept the camera, or a capture failure that closed it.
        import tempfile

        from negpy.infrastructure.capture.raw_demosaic import as_shot_wb, linear_demosaic
        from negpy.services.capture.meter import meter_frame

        try:
            scratch = tempfile.TemporaryDirectory(prefix="negpy-meter-", ignore_cleanup_errors=True)
        except OSError as e:
            self.exposure_probe_failed.emit((req.session, tr("no scratch directory: {error}", error=e), False))
            return
        with scratch as scratch_dir:
            try:
                if not self._holds_camera():
                    self.status.emit(tr("Connecting to camera…"))
                camera = self._acquire_camera()
                # Pinned to the label the reading is computed against, not whatever a queued
                # stepper write leaves on the body.
                written = camera.capture(os.path.join(scratch_dir, "probe.raw"), shutter=req.shutter)
            except Exception as e:
                logger.exception("meter probe failed")
                try:
                    self._close_camera()  # discard a possibly-broken held session
                finally:
                    self.exposure_probe_failed.emit((req.session, str(e), True))
                return
            try:
                img = linear_demosaic(written, half_size=True)
                wb = as_shot_wb(written) if req.wb_decode else None
                reading = meter_frame(img, req.shutter, req.shutter_candidates, medium=req.medium, wb=wb)
            except Exception as e:  # the camera session stands; only the decode or the maths failed
                logger.exception("meter failed")
                self.exposure_probe_failed.emit((req.session, str(e), False))
                return
        self.exposure_probe_finished.emit((req.session, reading))

    @pyqtSlot(SensorResponseRequest)
    def measure_sensor_response(self, req: SensorResponseRequest) -> None:
        """Shoot each LED alone on the bare light and report the sensor's response. Needs no
        live view: the frame is uniform, so the patch is fixed and the ladder is read here."""
        if req.cancel.is_set():
            return
        self._cancel.clear()
        held = self._holds_camera()
        on_camera = False
        try:
            import tempfile

            from negpy.infrastructure.capture.raw_demosaic import linear_demosaic

            self.sensor_response_progress.emit(0.0, "Connecting…")
            light = self._ensure_light(req.port)
            on_camera = True
            camera = self._acquire_camera()
            settings = camera.read_settings()
            shutter = settings.get("shutter") or {}
            candidates = scan_ladder(o.get("label", "") for o in shutter.get("options", []))
            if not candidates or not shutter.get("writable", True):
                # The built-in ladder is one vendor's vocabulary; another body ignores it (#768).
                raise RuntimeError(tr("This camera is not reporting settable shutter speeds. Set it to Manual (M), then try again."))
            aperture = settings.get("aperture") or {}
            start_levels, start_shutter = normalize_start_point(
                _setting_label(settings.get("iso")),
                _setting_label(aperture) if aperture.get("writable", False) else "",
                candidates=candidates,
            )
            service = CalibrationService(light, camera, lambda p: linear_demosaic(p, half_size=True), settle_s=req.settle_s)
            with tempfile.TemporaryDirectory(prefix="negpy-sensor-") as scratch_dir:
                response = service.measure_sensor_response(
                    _SENSOR_ROI,
                    os.path.join(scratch_dir, "capture.raw"),
                    start_levels=start_levels,
                    start_shutter=start_shutter,
                    candidates=candidates,
                    progress=self.sensor_response_progress.emit,
                    cancel=_AnySet(req.cancel, self._cancel),
                )
            self.sensor_response_measured.emit(response)
        except CalibrationExposureError as e:
            logger.info("sensor measurement aborted: %s", e)
            self.sensor_response_failed.emit(
                tr(
                    "The {channel} exposure clips even at the fastest shutter. Close the aperture or lower the ISO, then try again.",
                    channel=e.channel,
                )
            )
        except Exception as e:
            if req.cancel.is_set() or self._cancel.is_set():
                return
            logger.exception("sensor measurement failed")
            if held and on_camera:
                # A session someone else opened is dropped with the failure, so its windows hear of it.
                held = False
                self.live_view_failed.emit(str(e))
            self.sensor_response_failed.emit(str(e))
        finally:
            if not held:
                self._close_camera()
            if any(self._idle_light) and self._light is not None:
                try:
                    self._light.set_color(*self._idle_light)
                except Exception:
                    logger.exception("failed to restore the Scanlight after the sensor measurement")

    def shutdown(self) -> None:
        """Stop any capture and release the light (called on app teardown)."""
        self._cancel.set()
        self.stop_live_view()
        self._close_camera()  # release the held keep-alive session
        if self._light is not None:
            try:
                if hasattr(self._light, "update_filmcfg"):
                    self._light.update_filmcfg(endroll=0, followborders=0)
                self._light.off()
            except Exception:
                logger.exception("error turning Scanlight off on shutdown")
            try:
                self._light.close()
            except Exception:
                logger.exception("error closing Scanlight on shutdown")
            self._light = None
