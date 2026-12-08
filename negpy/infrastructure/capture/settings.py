"""Persisted Scanlight-capture panel settings (stored as a global setting dict)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from negpy.features.process.models import ProcessMode
from negpy.infrastructure.capture.base import BulbRelease


class WhiteCaptureMode(StrEnum):
    """What a white-light capture is: a slide, a B&W or color negative, or left to autodetect."""

    AUTO = "auto"
    BW = ProcessMode.BW
    C41 = ProcessMode.C41
    E6 = ProcessMode.E6

    @classmethod
    def _missing_(cls, value: object) -> "WhiteCaptureMode":
        """Pre-rename mode names in a saved `scanlight_settings` dict, and anything stale."""
        legacy = {"e-6": cls.E6, "b&w": cls.BW}
        return legacy.get(str(value).lower(), cls.AUTO)


class KeepMode(StrEnum):
    """What a scanned Trichrome frame leaves on disk. Every choice but RAW files trashes the three RAW files once its outputs are saved."""

    RAW = "raw"
    TIFF = "tiff"
    TIFF_JPEG = "tiff_jpeg"
    JPEG = "jpeg"

    @classmethod
    def _missing_(cls, value: object) -> "KeepMode":
        """A stale or hand-edited saved value keeps the RAW files, the one choice that trashes nothing."""
        return cls.RAW

    @property
    def writes_tiff(self) -> bool:
        return self in (KeepMode.TIFF, KeepMode.TIFF_JPEG)

    @property
    def writes_jpeg(self) -> bool:
        return self in (KeepMode.TIFF_JPEG, KeepMode.JPEG)


# The megapixel sizes below Full that the Size menu offers, largest first.
KEEP_SIZES_MP = (50, 25, 12)


@dataclass(frozen=True)
class ScanlightSettings:
    """Sticky settings for the Scanlight capture sidebar.

    Persisted via the session repo under the `scanlight_settings` key, mirroring
    `ScannerSettings`. `port` empty = auto-discover the Scanlight serial port; the
    camera carries no settings at all, libgphoto2 finds it on the USB bus.
    """

    r_level: int = 255
    g_level: int = 255
    b_level: int = 255
    shutter_r: str = ""
    shutter_g: str = ""
    shutter_b: str = ""
    white_mode: bool = False
    w_level: int = 0  # RGB scanning uses no white; a white-light preset raises it to 255
    shutter_w: str = ""
    shutter_ir: str = ""  # the infrared exposure's own shutter, set by hand; "" = the body's current
    infrared: bool = False  # end every frame with an infrared exposure at shutter_ir
    iso: str = ""  # RGB preset's calibrated ISO/aperture, forced on the body at scan time
    aperture: str = ""  # "" for a manual-aperture lens (set by hand on the ring)
    single_capture: bool = False  # the RGB preset lights R, G and B together for one exposure
    blend_capture: bool = False  # the preset lights R, G and B in turn inside one Bulb exposure
    bulb_release: BulbRelease = BulbRelease.USB  # what holds a Blend exposure's shutter open
    blend_sensor_profile: str = ""  # the sensor crosstalk profile a Blend frame's roll takes; Blend needs one
    inter_exposure_delay_ms: int = 0
    white_process_mode: WhiteCaptureMode = WhiteCaptureMode.AUTO
    port: str = ""  # Scanlight serial port ("" = autodetect); the camera needs no address
    keep_light_on: bool = False  # re-light the framing light after each scan without Live View
    autoalign: bool = True  # CV-centre the frame horizontally before each scan
    autoroll: bool = False  # scan each frame after one verified pitch
    expected_frames: int = 0  # frames on the strip in the gate, so Auto Roll scans to the last one; 0 = unknown
    firmware_sync: bool = False  # let the Dock clock the RGB sequence
    clear_on_roll_end: bool = True  # run the tail out at the roll end
    film_transport: str = "off"  # a light that moves film: "off", "next" (one frame per Scan) or "strip" (the whole strip)
    strip_flat: bool = False  # after a whole strip ejects, shoot the empty dock for the roll's Flat Field profile
    scan_imprint: bool = False  # capture a shifted inter-frame imprint shot, stitch a wider negative, and OCR exposure into EXIF
    capture_delay_s: float = 0.0  # seconds Scan and Retake hold the first exposure
    keep: KeepMode = KeepMode.RAW  # what a scanned Trichrome frame leaves on disk
    size_mp: int = 0  # megapixels the kept TIFF and JPEG shrink to; 0 = full size
    source_pixels: int = 0  # the camera's own pixel count, learned from the last kept frame; 0 = not yet known
    adopted_presets: tuple[str, ...] = ()  # built-in presets added to the dropdown; the rest stay under +

    def __post_init__(self) -> None:
        # A dict saved before the process-mode rename still carries the old names.
        object.__setattr__(self, "white_process_mode", WhiteCaptureMode(self.white_process_mode))
        object.__setattr__(self, "keep", KeepMode(self.keep))
        object.__setattr__(self, "size_mp", int(self.size_mp) if self.size_mp in KEEP_SIZES_MP else 0)
        known = isinstance(self.source_pixels, (int, float)) and self.source_pixels > 0
        object.__setattr__(self, "source_pixels", int(self.source_pixels) if known else 0)
        object.__setattr__(self, "bulb_release", BulbRelease(self.bulb_release))
        # A saved list reads back as a list; anything else in the file is not a list of names.
        adopted = self.adopted_presets if isinstance(self.adopted_presets, (list, tuple)) else ()
        object.__setattr__(self, "adopted_presets", tuple(n for n in adopted if isinstance(n, str)))

    @classmethod
    def defaults(cls) -> "ScanlightSettings":
        return cls()
