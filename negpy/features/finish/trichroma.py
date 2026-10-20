"""Recovered Trichroma/HR-500 print look, baked from a ground-truth chain pair.

The cube is a ridge-fit of the recovered SP-500 stage on the audit
``setup.tif`` → ``output.tif`` pair, normalised from the pair's black and
white codes, then rebaked onto scene-linear input so it composes with the
finish stage's working space and converted from sRGB to the Adobe RGB
working primaries.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

_LUT_PATH = Path(__file__).with_name("trichroma_lut.npz")


@lru_cache(maxsize=1)
def _cube() -> np.ndarray:
    with np.load(_LUT_PATH) as data:
        return data["cube"].astype(np.float32) / 255.0


def apply_trichroma(image: np.ndarray) -> np.ndarray:
    """Map scene-linear RGB through the recovered Trichroma print look (trilinear)."""
    cube = _cube()
    n = cube.shape[0] - 1
    rgb = np.clip(image[..., :3], 0.0, 1.0)
    # A neutral image is left alone: the tail is a colour print look, not a B&W tone.
    if float(np.max(rgb) - np.min(rgb)) < 0.004:
        return image
    p = rgb * n
    i = np.minimum(np.floor(p).astype(np.int32), n - 1)
    f = p - i
    r, g, b = i[..., 0], i[..., 1], i[..., 2]
    fr, fg, fb = f[..., 0], f[..., 1], f[..., 2]
    out = np.zeros_like(rgb)
    for dr in (0, 1):
        wr = fr if dr else 1.0 - fr
        for dg in (0, 1):
            wg = fg if dg else 1.0 - fg
            for db in (0, 1):
                wb = fb if db else 1.0 - fb
                out += (wr * wg * wb)[..., None] * cube[r + dr, g + dg, b + db]
    return np.concatenate((out, image[..., 3:]), axis=-1) if image.shape[-1] > 3 else out
