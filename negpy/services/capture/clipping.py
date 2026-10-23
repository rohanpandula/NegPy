"""Which colours of a frame's R, G and B exposures clip, read from the raw photosites.

Each exposure counts only the sensor colour its own LED lights: the red exposure judges the red
photosites. The camera JPEG clips earlier than the raw data, so the check never uses it. No Qt and
no desktop code: the scan panel and a headless engine call the same function.
"""

from __future__ import annotations

import re
from typing import Iterable, Optional

import numpy as np

from negpy.kernel.system.logging import get_logger

logger = get_logger(__name__)

CLIP_LEVEL = 0.98  # a photosite at or above this share of the white level counts as clipped
CLIP_FRACTION = 0.001  # a colour clips when more than this share of the region's photosites do
CLIP_REGION = (0.25, 0.25, 0.75, 0.75)  # left, top, right, bottom: the middle of the frame, clear of the bright surround

_EXPOSURE = re.compile(r"_([RGB])\.[^./\\]+$", re.IGNORECASE)


def exposure_letter(path: str) -> Optional[str]:
    """R, G or B from a frame's file name (`Roll_Frame012_G.raf`), None for anything else, such as an infrared file."""
    match = _EXPOSURE.search(path)
    return match.group(1).upper() if match else None


def clip_share(raw: np.ndarray, pattern: np.ndarray, wanted: Iterable[int], white_level: int, origin: tuple[int, int] = (0, 0)) -> float:
    """The share of CLIP_REGION's photosites of the `wanted` colours at or above CLIP_LEVEL of `white_level`.

    `raw` is the visible mosaic and `pattern` its repeating colour tile, as LibRaw reports them. `origin` is the
    sensor margin above and left of `raw`, which shifts the tile. Each colour is read as a strided view of the mosaic.
    """
    height, width = raw.shape
    left, top, right, bottom = CLIP_REGION
    x0, y0, x1, y1 = round(left * width), round(top * height), round(right * width), round(bottom * height)
    wanted = set(wanted)
    limit = int(np.ceil(CLIP_LEVEL * white_level))
    rows, columns = pattern.shape
    sites = clipped = 0
    for dy in range(rows):
        for dx in range(columns):
            if int(pattern[(dy + origin[0]) % rows, (dx + origin[1]) % columns]) not in wanted:
                continue
            tile = raw[y0 + (dy - y0) % rows : y1 : rows, x0 + (dx - x0) % columns : x1 : columns]
            sites += tile.size
            clipped += int(np.count_nonzero(tile >= limit))
    return clipped / sites if sites else 0.0


def _file_share(path: str, letter: str) -> float:
    import rawpy

    with rawpy.imread(path) as raw:
        pattern, white_level = raw.raw_pattern, int(raw.white_level or 0)
        if pattern is None or white_level <= 0:
            return 0.0  # not a flat mosaic, or no white level to judge against
        names = raw.color_desc.decode("ascii", errors="ignore")
        wanted = [i for i, name in enumerate(names) if name.upper() == letter]
        margins = raw.sizes
        return clip_share(raw.raw_image_visible, pattern, wanted, white_level, (margins.top_margin, margins.left_margin))


def clipped_channels(
    paths: Iterable[str], *, min_fraction: float = CLIP_FRACTION, letters: Optional[Iterable[Optional[str]]] = None
) -> dict[str, float]:
    """The colours whose own exposure clips, each with its clipped share of the region.

    A colour is listed when its share is more than `min_fraction`, a number from 0 to 1. The default hides a share of exactly
    CLIP_FRACTION, and 0.0 lists every share above zero. `paths` are RAW files named for their exposure. `letters` gives the
    exposure of each path in place of the letter in its name, or None to skip it. Others are skipped, and so is a file that
    cannot be read: the check informs the operator and never stops a scan.
    """
    if isinstance(min_fraction, bool) or not isinstance(min_fraction, (int, float)) or not 0 <= min_fraction <= 1:
        raise ValueError("min_fraction must be a number from 0 to 1")
    files = tuple(paths)
    if letters is None:
        named = [exposure_letter(path) for path in files]
    else:
        named = [None if one is None else one.upper() for one in letters]
        if len(named) != len(files):
            raise ValueError("letters must name each path")
    clipped: dict[str, float] = {}
    for path, letter in zip(files, named):
        if letter is None:
            continue
        try:
            share = _file_share(path, letter)
        except Exception as exc:  # noqa: BLE001  one bad file leaves the other colours checked
            logger.warning("clipping check skipped %s: %s", path, exc)
            continue
        if share > min_fraction:
            clipped[letter] = share
    return clipped
