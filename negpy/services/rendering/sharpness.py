"""Is a frame softer than the rest of its roll? A score read off the preview, and the roll's verdict on it.

Film grain is what a scan's focus lands on. A frame that is out of focus has smooth grain and soft edges all over, while
a sharp frame whose background is out of focus still has crisp detail where its subject is. So the score is how much of
the finest detail survives in the tiles that have the most detail, set against the detail one octave coarser. Exposure
and contrast scale both alike and cancel, which a plain Laplacian variance does not: on ten real frames of one roll that
variance spread a hundredfold with the scene, while this ratio put the seven sharp frames within 1.9-fold of each other
and the three soft ones well below them.

The preview is 1600 px, so a score sees blur wider than about one preview pixel (some 25 microns at the film plane of a
1:1 scan of a GFX sensor): a frame must be clearly soft to show. Qt-free, so the headless engine calls it as the desktop
does.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Hashable, Mapping
from typing import Optional

import negpy_core
import numpy as np

from negpy.domain.types import LUMA_COEFFS

# Bump with any change that moves the scores, so the ones already stored are read as missing and measured again.
SCORE_VERSION = 1

# A frame is soft when its score is under this share of its roll's median, once this many frames have a score.
# A median of the roll, not a spread around it: on PoolDayROll2 three frames of ten are soft, which swells a MAD until
# median - 4 MADs is below zero and nothing is ever flagged, while the ratio stands in the gap between the sharp frames
# (at least 0.86 of the median) and the soft ones (at most 0.45).
SOFT_RATIO = 0.7
MIN_ROLL_FRAMES = 4

# The score reads this long edge. A bigger buffer (HQ) is averaged down to it, so its score is the one the preview gives.
ANALYSIS_EDGE = 1600
# The share of the picture (of its crop, when there is one) that is read, around its middle: the rebate, the holder and the
# neighbouring frame stay out of it.
CENTRE = 0.6
_TILE = 96  # px, aim: the region is read in a grid of about this size
# A tile whose coarser detail is under this has none to judge: flat film, a lens cap, noise alone. Real frames sit three
# orders above it, and a noisy flat tile (noise reads as a ratio of 4) would otherwise stand for a soft frame as sharp.
_FEATURELESS = 1e-6


def _region(image: np.ndarray, crop_rect: Optional[tuple[float, float, float, float]]) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (0.0, 0.0, 1.0, 1.0) if crop_rect is None else crop_rect
    x1, y1, x2, y2 = (min(max(v, 0.0), 1.0) for v in (x1, y1, x2, y2))
    cx, cy, half_w, half_h = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) * CENTRE / 2, (y2 - y1) * CENTRE / 2
    return image[round((cy - half_h) * h) : round((cy + half_h) * h), round((cx - half_w) * w) : round((cx + half_w) * w)]


def _laplacian(img: np.ndarray) -> np.ndarray:
    """The four-neighbour second difference over a reflected border (`cv2.Laplacian`, ksize=1)."""
    p = np.pad(img, 1, mode="reflect")
    return p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4.0 * img


def sharpness_score(buffer: np.ndarray, crop_rect: Optional[tuple[float, float, float, float]] = None) -> float:
    """How sharp *buffer* is, as the ratio of its finest detail to the detail one octave coarser, over the half of its
    tiles that have the most detail: about 0.25 to 0.45 for a sharp 1600 px scan of film, a third of that for a clearly soft one.
    Only the ratio between frames of one roll means anything. NaN when the picture has no detail to judge.

    *buffer* is a linear RGB preview (or one plane), and *crop_rect* the (x1, y1, x2, y2) of the picture in it as fractions,
    from the crop when the frame has one. The middle 60% of that is read, on luminance, as its square root, which
    steadies the noise of the dense areas of a negative."""
    image = np.asarray(buffer, dtype=np.float32)
    region = _region(image, crop_rect)
    if region.ndim == 3:
        region = region @ LUMA_COEFFS if region.shape[2] == 3 else region.mean(axis=2)
    scale = ANALYSIS_EDGE / max(image.shape[:2])
    if scale < 1.0:
        size = (max(1, round(region.shape[1] * scale)), max(1, round(region.shape[0] * scale)))
        region = negpy_core.resize_area(np.ascontiguousarray(region, dtype=np.float32), size)
    gy, gx = region.shape[0] // _TILE, region.shape[1] // _TILE
    if min(gy, gx) < 2:
        return math.nan
    h, w = region.shape[0] // (2 * gy) * 2 * gy, region.shape[1] // (2 * gx) * 2 * gx  # whole tiles, each an even size
    fine = np.sqrt(np.clip(region[:h, :w], 0.0, None), dtype=np.float32)
    coarse = negpy_core.resize_area(np.ascontiguousarray(fine), (w // 2, h // 2))
    # Laplacian energy per tile at each scale.
    e1 = (_laplacian(fine) ** 2).reshape(gy, h // gy, gx, w // gx).mean(axis=(1, 3)).ravel()
    e2 = (_laplacian(coarse) ** 2).reshape(gy, h // 2 // gy, gx, w // 2 // gx).mean(axis=(1, 3)).ravel()
    # The median, not a pooled sum: a few specks or one hard edge cannot carry a frame's score.
    detailed = (e2 >= np.median(e2)) & (e2 > _FEATURELESS)
    return float(np.median(e1[detailed] / e2[detailed])) if detailed.any() else math.nan


def soft_frames(scores_by_frame: Mapping[Hashable, Optional[float]], ratio: float = SOFT_RATIO) -> set[Hashable]:
    """The frames of one roll that are clearly softer than the rest: those scoring under *ratio* (SOFT_RATIO unless the
    roll sets its own) of the roll's median, once MIN_ROLL_FRAMES frames have a score. A frame with no score, or NaN for
    nothing to judge, is neither counted nor flagged, and fewer than MIN_ROLL_FRAMES scores flag nothing: the roll has
    not said yet what sharp is."""
    scores = {frame: s for frame, s in scores_by_frame.items() if s is not None and math.isfinite(s)}
    if len(scores) < MIN_ROLL_FRAMES:
        return set()
    median = statistics.median(scores.values())
    return {frame for frame, s in scores.items() if s < ratio * median}
