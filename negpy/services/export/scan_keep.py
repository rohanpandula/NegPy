"""The sizes Keep and Size save a scanned frame at. Megapixels count the same on every camera."""

import math
from typing import Optional

from negpy.features.geometry.logic import get_manual_rect_coords
from negpy.features.geometry.models import GeometryConfig
from negpy.infrastructure.capture.settings import KEEP_SIZES_MP


def size_choices(source_pixels: int) -> tuple[int, ...]:
    """The megapixel sizes Size offers: those below the camera's own pixel count, all of them while it is unknown (0)."""
    return tuple(mp for mp in KEEP_SIZES_MP if not source_pixels or mp * 1_000_000 < source_pixels)


def shrunk_long_edge(megapixels: int, width: int, height: int) -> Optional[int]:
    """The long edge a width x height picture takes at *megapixels* with its aspect kept; None for a picture that size or smaller."""
    if megapixels <= 0 or megapixels * 1_000_000 >= width * height:
        return None
    return max(1, round(math.sqrt(megapixels * 1_000_000 * max(width, height) / min(width, height))))


def cropped_size(geometry: GeometryConfig, width: int, height: int) -> tuple[int, int]:
    """The size of the print the geometry cuts from a width x height frame: turned by its rotation, then cut to its crop rect.
    The crop offset margin is left out, so the print may come out a few pixels smaller."""
    if geometry.rotation % 2:
        width, height = height, width
    if not geometry.crop_rect:
        return width, height
    top, bottom, left, right = get_manual_rect_coords((height, width), geometry.crop_rect)
    return max(1, right - left), max(1, bottom - top)
