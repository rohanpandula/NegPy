"""Measure how far a film frame sits from the gate's target position in a camera preview.

The Lento Dock moves the film HORIZONTALLY.  The frame's two VERTICAL borders locate it:
the gate may clip either one, and whichever is visible is enough.  The preview shows a
picture inside a film rebate and holder. This module only *measures* —
it drives no hardware; the caller turns the result into `correction_steps` and sends those
nudges to the dock.

Both edge polarities are searched in vertical bands near the left and right of the
picture. The frame centre is the midpoint of a corroborated pair, or is estimated as
`left_edge + expected_half_width` or `right_edge - expected_half_width`. The
frame's expected extent comes from `target_margin`: the frame should run from that share of
the width to its mirror.

Sign convention: a positive `error_mm` means the frame's centre is RIGHT of the target, i.e.
the frame is too far right and must move left.  The dock's command convention is positive
millimetres for a leftward move, so a positive error yields positive `correction_steps`.
A negative value means the frame is too far left; its steps are negative.

`measure_frame_shift` is pure and safe to call on every live-view frame.  An invalid,
tiny, featureless, or ambiguous frame comes back with confidence 0 and error 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import negpy_core
import numpy as np

#: Shortest side (pixels) below which a preview cannot resolve a frame border.
MIN_SIDE = 24
#: Columns searched at each end for that end's vertical border, as a share of the width.
SEARCH_BAND = 0.28
#: Outer border skipped by the search, as a share of the picture width.
BORDER = 0.01
#: Share of the frame's physical width in the gate (36 mm frame / 36 mm gate).
FRAME_TO_GATE = 1.0
#: Central share of rows supporting the main profile.
CENTRAL_BAND = 0.60
#: The two independent row bands, as `(start, end)` shares of the height, for the agreement check.
TOP_BAND = (0.22, 0.34)
BOTTOM_BAND = (0.66, 0.78)
#: Agreement tolerance between those bands, as a share of the width.
AGREEMENT_TOLERANCE = 0.025
#: The edge peak must beat the profile's median and p90 by these factors.
MIN_MEDIAN_RATIO = 1.15
MIN_P90_RATIO = 1.0
#: ...and this absolute Sobel response, so sensor noise alone is not an edge.
MIN_PEAK = 2.0
#: Denominate the contrast score with at least this many gray levels of profile floor.
CONTRAST_FLOOR = 1.5
#: Sobel x response treated as fully strong when scoring.
STRONG_PEAK = 64.0
#: Longest acceptable half-maximum ridge, as a share of the width.
BROAD_EDGE = 0.04
#: Hard limit on the reported shift.
MAX_ERROR_MM = 8.0


def is_clear_film(preview_bgr: np.ndarray) -> bool:
    """Recognize transmissive, featureless film without mistaking a dark preview for it."""
    if not isinstance(preview_bgr, np.ndarray) or preview_bgr.ndim != 3 or preview_bgr.shape[2] != 3 or preview_bgr.dtype != np.uint8:
        return False
    height, width = preview_bgr.shape[:2]
    if min(height, width) < MIN_SIDE:
        return False
    gray = negpy_core.bgr_to_gray(np.ascontiguousarray(preview_bgr, dtype=np.uint8))
    # Stay inside the picture area, away from the holder and perforations.
    interior = gray[int(height * 0.2) : int(height * 0.7), int(width * 0.2) : int(width * 0.8)]
    low, median, high = np.percentile(interior, (2, 50, 98))
    return bool(96 < median < 235 and high - low < 12)


@dataclass(frozen=True)
class AlignmentMeasurement:
    """One preview's verdict.  `error_mm` is positive when the film must move left.

    `edge_x` is the strongest border actually used (left preferred when both are seen), and
    `target_x` is where the frame's left border belongs.
    """

    error_mm: float
    confidence: float
    edge_x: int | None
    target_x: int


@dataclass(frozen=True)
class _Edge:
    """One detected border column and how much its own evidence supports it."""

    x: int
    confidence: float


def _blank(target_x: int) -> AlignmentMeasurement:
    return AlignmentMeasurement(error_mm=0.0, confidence=0.0, edge_x=None, target_x=target_x)


def _smooth(profile: np.ndarray) -> np.ndarray:
    """Gaussian-smooth a 1-D profile while keeping it 1-D."""
    if profile.size == 0:
        return profile
    return negpy_core.gaussian_blur(np.ascontiguousarray(profile, dtype=np.float32).reshape(-1, 1), (1, 5), 1.2).ravel()


def _profile(response: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    """Keep edges supported across most rows, instead of a strong feature in the scene."""
    return _smooth(np.percentile(response[y0:y1, x0:x1], 25, axis=0))


def _peak(profile: np.ndarray) -> tuple[int, float] | None:
    """Strongest column in a profile as `(index, peak)`, or None when the evidence is weak."""
    if profile.size == 0:
        return None
    peak_idx = int(np.argmax(profile))
    peak = float(profile[peak_idx])
    if not math.isfinite(peak) or peak < MIN_PEAK:
        return None
    median = float(np.median(profile))
    p90 = float(np.percentile(profile, 90))
    if peak < MIN_MEDIAN_RATIO * median or peak < MIN_P90_RATIO * p90:
        return None
    return peak_idx, peak


def _half_max_width(profile: np.ndarray, peak_idx: int, peak: float) -> int:
    """Width of the half-maximum ridge around `peak_idx`, in columns."""
    half = peak * 0.5
    low = peak_idx
    while low > 0 and profile[low - 1] >= half:
        low -= 1
    high = peak_idx
    while high < profile.size - 1 and profile[high + 1] >= half:
        high += 1
    return high - low + 1


def _agreement(response: np.ndarray, x0: int, x1: int, width: int) -> float:
    """1.0 when both row bands pick the same border column, falling off past the tolerance."""
    tolerance = max(1.0, AGREEMENT_TOLERANCE * width)
    found: list[float] = []
    for start, end in (TOP_BAND, BOTTOM_BAND):
        band = _profile(response, int(start * response.shape[0]), int(end * response.shape[0]), x0, x1)
        peak = _peak(band)
        if peak is not None:
            found.append(float(peak[0]))
    if len(found) < 2:
        return 0.0
    difference = abs(found[0] - found[1])
    if difference <= tolerance:
        return 1.0
    return float(np.clip(1.0 - (difference - tolerance) / (2.0 * tolerance), 0.0, 1.0))


def _measure_edge(response: np.ndarray, y0: int, y1: int, x0: int, x1: int, width: int) -> _Edge | None:
    """Score the strongest vertical border in one search band, or None when it is weak."""
    main = _profile(response, y0, y1, x0, x1)
    peak = _peak(main)
    if peak is None:
        return None
    peak_idx, value = peak
    median = float(np.median(main))
    p90 = float(np.percentile(main, 90))

    # Contrast and sharpness scores, each saturating well before a clean border does.
    contrast = value / max(median, CONTRAST_FLOOR)
    strength = value / max(p90, CONTRAST_FLOOR)
    contrast_score = float(np.clip((contrast - MIN_MEDIAN_RATIO) / 9.0, 0.0, 1.0))
    strength_score = float(np.clip((strength - MIN_P90_RATIO) / 1.4, 0.0, 1.0))
    peak_score = float(np.clip(value / STRONG_PEAK, 0.0, 1.0))
    ridge = _half_max_width(main, peak_idx, value)
    sharpness_score = float(np.clip(1.0 - (ridge - 3.0) / max(1.0, BROAD_EDGE * width), 0.0, 1.0))
    agreement_score = _agreement(response, x0, x1, width)

    confidence = 0.35 * contrast_score + 0.15 * strength_score + 0.20 * peak_score + 0.15 * sharpness_score + 0.15 * agreement_score
    return _Edge(x=x0 + peak_idx, confidence=float(np.clip(confidence, 0.0, 1.0)))


def measure_frame_shift(
    preview_bgr: np.ndarray,
    *,
    gate_mm: float = 36.0,
    target_margin: float = 0.055,
) -> AlignmentMeasurement:
    """Measure the frame's horizontal position against the target set by `target_margin`.

    `preview_bgr` is the live view (`HxWx3` uint8).  `gate_mm` is the gate width the picture
    spans, used to turn pixels into millimetres.  The frame should run from `target_margin`
    to `1 - target_margin` of the width, so either visible border places its centre.  The
    returned error is positive when the frame is too far right (and must move left), clamped
    to ±8 mm; confidence is 0 when neither border is usable.
    """
    if not isinstance(preview_bgr, np.ndarray) or preview_bgr.ndim != 3 or preview_bgr.shape[2] != 3 or preview_bgr.dtype != np.uint8:
        return _blank(0)
    height, width = preview_bgr.shape[:2]
    target_x = int(round(width * target_margin))
    if min(height, width) < MIN_SIDE or not (0.0 < target_margin < 0.5) or gate_mm <= 0.0:
        return _blank(target_x)

    x0 = max(1, int(math.ceil(width * BORDER)))
    x1 = min(width - 1, max(x0 + 4, int(round(width * SEARCH_BAND))))
    rx0 = max(x0, min(width - 1, int(round(width * (1.0 - SEARCH_BAND)))))
    rx1 = min(width - 1, width - int(math.ceil(width * BORDER)))
    if x1 - x0 < 4 or rx1 - rx0 < 4:
        return _blank(target_x)

    # The central share of rows, symmetric about the middle.
    half = CENTRAL_BAND / 2.0
    y0 = max(1, int(round(height * (0.5 - half))))
    y1 = min(height - 1, max(y0 + 3, int(round(height * (0.5 + half)))))
    if y1 - y0 < 3:
        return _blank(target_x)

    gray = negpy_core.bgr_to_gray(np.ascontiguousarray(preview_bgr, dtype=np.uint8)).astype(np.float32)
    gray = negpy_core.gaussian_blur(gray, (5, 5), 1.2)
    # The frame should span from target_margin to its mirror, but never more than the
    # physical frame's share of the gate.  Half of that is the centre-to-border distance.
    expected_px = min(width * (1.0 - 2.0 * target_margin), width * FRAME_TO_GATE)
    expected_half = expected_px / 2.0
    centre_target = width / 2.0

    response = negpy_core.sobel(gray, 1, 0)
    candidates = []
    for polarity in (1, -1):
        left = _measure_edge(polarity * response, y0, y1, x0, x1, width)
        right = _measure_edge(-polarity * response, y0, y1, rx0, rx1, width)
        if left is not None and right is not None and right.x - left.x < 0.65 * expected_px:
            # A clipped picture can leave a vertical scene feature in the opposite band.
            if left.confidence < right.confidence:
                left = None
            else:
                right = None
        if right is None and left is not None and left.x < 0.03 * width:
            left = None
        if left is None and right is not None and right.x > 0.97 * width:
            right = None
        if left is not None or right is not None:
            edges = [edge for edge in (left, right) if edge is not None]
            score = sum(edge.confidence for edge in edges)
            candidates.append((score, left, right))
    if not candidates:
        return _blank(target_x)
    if len(candidates) == 2:
        for candidate, other in ((candidates[0], candidates[1]), (candidates[1], candidates[0])):
            _, inner_left, inner_right = candidate
            _, outer_left, outer_right = other
            if all(edge is not None for edge in (inner_left, inner_right, outer_left, outer_right)):
                if inner_left.x > outer_left.x and inner_right.x < outer_right.x:
                    # Opposite-polarity enclosing edges belong to the holder, not the picture.
                    candidates = [candidate]
                    break
    _, left, right = max(candidates, key=lambda candidate: candidate[0])

    if left is not None and right is not None:
        # The midpoint stays centered even when the two borders have different contrast.
        left_weight = max(left.confidence, 1e-3) ** 2
        right_weight = max(right.confidence, 1e-3) ** 2
        centre = (left.x + right.x) / 2.0
        edge_confidence = (left.confidence * left_weight + right.confidence * right_weight) / (left_weight + right_weight)
        # Seeing both borders corroborates the measurement, especially at a sane frame width.
        frame_width = float(right.x - left.x)
        fit = 1.0 - min(1.0, abs(frame_width - expected_px) / max(1.0, expected_px))
        confidence = min(1.0, 0.85 * edge_confidence + 0.10 * fit + 0.05)
        edge_x = left.x
    elif right is not None:
        # A clipped left border leaves only the less-informative right edge.
        centre = right.x - expected_half
        confidence = 0.75 * right.confidence
        edge_x = right.x
    else:
        assert left is not None
        centre = left.x + expected_half
        confidence = 0.75 * left.confidence
        edge_x = left.x

    mm_per_px = gate_mm / width
    error_mm = float(np.clip((centre - centre_target) * mm_per_px, -MAX_ERROR_MM, MAX_ERROR_MM))
    return AlignmentMeasurement(error_mm=error_mm, confidence=float(np.clip(confidence, 0.0, 1.0)), edge_x=edge_x, target_x=target_x)


def correction_steps(error_mm: float, *, deadband_mm: float = 0.12, max_step_mm: float = 2.5) -> list[float]:
    """Split an error into at most two signed nudges: a leading move and a smaller trim.

    Steps are positive when the error is positive, because the dock moves left for positive
    millimetres and a positive error means the frame sits too far right.  A deadband
    suppresses noise-sized errors and the total never exceeds `max_step_mm`.
    """
    error = float(error_mm)
    if not math.isfinite(error) or not math.isfinite(max_step_mm) or max_step_mm <= 0.0:
        return []
    total = min(abs(error), max_step_mm)
    if not math.isfinite(deadband_mm) or total <= max(deadband_mm, 0.0):
        return []
    sign = 1.0 if error > 0.0 else -1.0
    lead = min(total * 0.7, max_step_mm * 0.7)
    trim = total - lead
    steps = [sign * lead]
    if trim > 1e-9:
        steps.append(sign * trim)
    return steps
