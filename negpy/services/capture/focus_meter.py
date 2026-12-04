"""Focus meter for the camera live view: frame sharpness against the best seen so far."""

from __future__ import annotations

from typing import Optional

import negpy_core
import numpy as np
import cv2

#: Mean level (0..255) below which a frame carries no usable contrast: the light is off.
MIN_MEAN_LEVEL = 4.0
#: Weight of the newest frame in the running reading.
SMOOTHING = 0.3


def focus_peaking(gray: np.ndarray) -> np.ndarray:
    """Strong local edges for a preview overlay, not a guarantee of critical focus."""
    image = np.asarray(gray, dtype=np.float32)
    mask = np.zeros(image.shape, dtype=bool)
    if image.ndim != 2 or min(image.shape) < 3 or float(image.mean()) < MIN_MEAN_LEVEL:
        return mask
    smooth = cv2.GaussianBlur(image, (3, 3), 0.7)
    dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3) / 4
    dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3) / 4
    # Suppress low-contrast grain/noise without normalising every blurry frame to a peak.
    noise = float(np.median(np.abs(image - smooth))) * 1.4826
    return cv2.magnitude(dx, dy) > max(24.0, 4 * noise)


def sharpness(gray: np.ndarray) -> float:
    """Mean squared Laplacian over mean level squared, so a light change does not read as focus.

    0.0 for a frame too dark or too small.
    """
    img = np.ascontiguousarray(gray, dtype=np.float32)
    if img.ndim != 2 or min(img.shape) < 3:
        return 0.0
    return negpy_core.sharpness(img, MIN_MEAN_LEVEL)


class FocusMeter:
    """Smoothed sharpness as a fraction of its peak since the last reset."""

    def __init__(self) -> None:
        self._value: Optional[float] = None
        self._peak = 0.0

    def reset(self) -> None:
        self._value = None
        self._peak = 0.0

    def update(self, gray: np.ndarray) -> Optional[float]:
        """Feed one frame. Returns the reading in 0..1 of the peak, or None for a dark frame."""
        score = sharpness(gray)
        if score <= 0.0:
            return None
        self._value = score if self._value is None else self._value + SMOOTHING * (score - self._value)
        self._peak = max(self._peak, self._value)
        return self._value / self._peak
