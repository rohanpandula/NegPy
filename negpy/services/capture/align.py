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
#: The gap between two frames as a share of the frame width (2 mm beside a 36 mm picture).
GAP_TO_FRAME = 2.0 / 36.0
#: The base band must stand this many gray levels above the picture inside it.
GAP_STEP = 1.0
#: A band this close to the brightest columns, in gray levels, is clear film base.
BASE_TOLERANCE = 4.0
#: Hard limit on the reported shift.
MAX_ERROR_MM = 8.0


def is_clear_film(preview_bgr: np.ndarray, *, base_ref: float | None = None) -> bool:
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
    if not (96 < median < 235 and high - low < 12):
        return False
    if base_ref is not None and math.isfinite(base_ref):
        return abs(float(median) - base_ref) <= max(14.0, base_ref * 0.10)
    return True


def is_dense_film(preview_bgr: np.ndarray) -> bool:
    """Recognize a uniformly opaque fogged film tip before the clear leader."""
    if not isinstance(preview_bgr, np.ndarray) or preview_bgr.ndim != 3 or preview_bgr.shape[2] != 3 or preview_bgr.dtype != np.uint8:
        return False
    height, width = preview_bgr.shape[:2]
    if min(height, width) < MIN_SIDE:
        return False
    gray = negpy_core.bgr_to_gray(np.ascontiguousarray(preview_bgr, dtype=np.uint8))
    interior = gray[int(height * 0.2) : int(height * 0.7), int(width * 0.2) : int(width * 0.8)]
    low, median, high = np.percentile(interior, (2, 50, 98))
    return bool(median < 45.0 and high - low < 20.0)


@dataclass(frozen=True)
class AlignmentMeasurement:
    """One preview's verdict.  `error_mm` is positive when the film must move left.

    `edge_x` is the strongest border actually used (left preferred when both are seen).
    The side coordinates, polarity and image shape identify a paired-centre reference.
    """

    error_mm: float
    confidence: float
    edge_x: int | None
    target_x: int
    left_x: int | None = None
    right_x: int | None = None
    polarity: int | None = None
    image_shape: tuple[int, int] | None = None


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
    return negpy_core.gaussian_blur(np.ascontiguousarray(profile.reshape(-1, 1), dtype=np.float32), (1, 5), 1.2).ravel()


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


def _gap_inside(gray: np.ndarray, y0: int, y1: int, edge_x: int, inward: int, expected_px: float) -> float:
    """The gap width when the band inside a lone edge is clear base, else 0.

    A thin negative can fade into the gap, so the only edge left is the neighbour's border:
    the base band inside it is the gap, and this picture ends one gap width further in."""
    gap = expected_px * GAP_TO_FRAME
    columns = gray[y0:y1].mean(axis=0)
    a, b = sorted((edge_x + inward * 3, edge_x + inward * int(round(gap))))
    band = columns[max(0, a) : max(0, b)]
    # Compared with its surroundings only: the light falls off across the gate.
    reach = int(round(columns.size * SEARCH_BAND / 2))
    near = columns[max(0, edge_x - reach) : edge_x + reach]
    level = float(np.median(band)) if band.size >= 3 else 0.0
    outside = columns[max(0, min(edge_x - inward * 3, edge_x - inward * 9)) : max(0, max(edge_x - inward * 3, edge_x - inward * 9))]
    if band.size < 3 or outside.size == 0 or level < float(np.percentile(near, 98)) - BASE_TOLERANCE:
        return 0.0
    if float(np.median(outside)) > level - BASE_TOLERANCE:
        return 0.0  # the film is not darker outside the edge, so the edge is this picture's own
    c, d = sorted((edge_x + inward * int(round(gap * 1.2)), edge_x + inward * int(round(gap * 2.2))))
    picture = columns[max(0, c) : max(0, d)]
    if picture.size < 3 or level - float(np.median(picture)) < GAP_STEP:
        return 0.0  # no step where the gap would end: a bright picture against a dark holder
    return gap


def measure_frame_shift(
    preview_bgr: np.ndarray,
    *,
    gate_mm: float = 36.0,
    target_margin: float = 0.055,
    reference: AlignmentMeasurement | None = None,
) -> AlignmentMeasurement:
    """Measure the frame's horizontal position against the target set by `target_margin`.

    `preview_bgr` is the live view (`HxWx3` uint8).  `gate_mm` is the gate width the picture
    spans, used to turn pixels into millimetres.  The frame should run from `target_margin`
    to `1 - target_margin` of the width, so either visible border places its centre.  The
    returned error is positive when the frame is too far right (and must move left), clamped
    to ±8 mm; confidence is 0 when neither border is usable. A paired `reference` keeps
    its centre offset and uses same-polarity border displacement within the same image geometry.
    """
    if not isinstance(preview_bgr, np.ndarray) or preview_bgr.ndim != 3 or preview_bgr.shape[2] != 3 or preview_bgr.dtype != np.uint8:
        return _blank(0)
    height, width = preview_bgr.shape[:2]
    target_x = int(round(width * target_margin))
    if min(height, width) < MIN_SIDE or not (0.0 < target_margin < 0.5) or gate_mm <= 0.0:
        return _blank(target_x)

    if reference is not None and (
        reference.image_shape != (height, width)
        or reference.target_x != target_x
        or reference.polarity not in (-1, 1)
        or reference.left_x is None
        or reference.right_x is None
    ):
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
        if reference is not None and polarity != reference.polarity:
            continue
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
            candidates.append((score, left, right, polarity))
    if not candidates:
        return _blank(target_x)
    if len(candidates) == 2:
        for candidate, other in ((candidates[0], candidates[1]), (candidates[1], candidates[0])):
            _, inner_left, inner_right, _ = candidate
            _, outer_left, outer_right, _ = other
            if all(edge is not None for edge in (inner_left, inner_right, outer_left, outer_right)):
                if inner_left.x > outer_left.x and inner_right.x < outer_right.x:
                    # Opposite-polarity enclosing edges belong to the holder, not the picture.
                    candidates = [candidate]
                    break
    _, left, right, polarity = max(candidates, key=lambda candidate: candidate[0])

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
        centre = right.x - _gap_inside(gray, y0, y1, right.x, -1, expected_px) - expected_half
        confidence = 0.75 * right.confidence
        edge_x = right.x
    else:
        assert left is not None
        centre = left.x + _gap_inside(gray, y0, y1, left.x, 1, expected_px) + expected_half
        confidence = 0.75 * left.confidence
        edge_x = left.x

    mm_per_px = gate_mm / width
    error_mm = float(np.clip((centre - centre_target) * mm_per_px, -MAX_ERROR_MM, MAX_ERROR_MM))
    if reference is not None:
        # Keep the original centre offset when a paired border becomes a single visible border.
        displacement = [
            edge.x - previous
            for edge, previous in ((left, reference.left_x), (right, reference.right_x))
            if edge is not None and previous is not None
        ]
        error_mm = float(np.clip(reference.error_mm + sum(displacement) / len(displacement) * mm_per_px, -MAX_ERROR_MM, MAX_ERROR_MM))
    return AlignmentMeasurement(
        error_mm=error_mm,
        confidence=float(np.clip(confidence, 0.0, 1.0)),
        edge_x=edge_x,
        target_x=target_x,
        left_x=left.x if left is not None else None,
        right_x=right.x if right is not None else None,
        polarity=polarity,
        image_shape=(height, width),
    )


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


@dataclass(frozen=True)
class GapReading:
    """One inter-frame clear-base gap located inside a search band."""

    left: float
    right: float
    center: float
    width: float
    contrast: float
    base: float
    mode: str  # "both", "left_only", or "right_only"


_PEAKING_BLUE_MARGIN = 25.0


def _peaking_masked_gray(preview_bgr: np.ndarray) -> np.ndarray:
    """Grayscale preview with camera blue focus-peaking overlays masked to NaN."""
    b = preview_bgr[:, :, 0].astype(np.float32)
    g = preview_bgr[:, :, 1].astype(np.float32)
    r = preview_bgr[:, :, 2].astype(np.float32)
    gray = (r + g + b) / 3.0
    peaking = (b - np.maximum(r, g)) > _PEAKING_BLUE_MARGIN
    if peaking.any():
        gray[peaking] = np.nan
    return gray


def _gap_profiles(preview_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-column (p50, p80, upper_spread) over central rows; p80 and p94-p74 ignore heavy inter-frame data print."""
    gray = _peaking_masked_gray(preview_bgr)
    height = gray.shape[0]
    band = gray[int(height * 0.12) : int(height * 0.85), :]
    p50 = np.nanpercentile(band, 50, axis=0).astype(np.float32)
    p80 = np.nanpercentile(band, 80, axis=0).astype(np.float32)
    spread = (np.nanpercentile(band, 94, axis=0) - np.nanpercentile(band, 74, axis=0)).astype(np.float32)
    return p50, p80, spread


def find_f6_imprint_in_band(
    preview_bgr: np.ndarray,
    x_min: int,
    x_max: int,
    *,
    expected_gap_px: float = 48.0,
) -> GapReading | None:
    """Locate an inter-frame LED data imprint (e.g. Nikon F6) inside a clear-base gap.

    The imprint sits in a narrow clear-base band (~1.5% of width) with sparse dark characters
    spread vertically while most rows stay at clear base and adjacent left columns stay clean.
    Because it appears only between frames, finding it confirms gap position even when both
    neighboring exposures are very dark or pale.
    """
    if not isinstance(preview_bgr, np.ndarray) or preview_bgr.ndim != 3 or preview_bgr.shape[2] != 3:
        return None
    height, width = preview_bgr.shape[:2]
    if min(height, width) < MIN_SIDE:
        return None
    lo, hi = max(8, int(x_min)), min(width - 8, int(x_max))
    if hi - lo < 24:
        return None
    gray_full = _peaking_masked_gray(preview_bgr)
    y0, y1 = int(height * 0.08), int(height * 0.92)
    band = gray_full[y0:y1, :]
    p50, p80, spread = _gap_profiles(preview_bgr)
    seg, sp = p80[lo:hi], spread[lo:hi]
    flat_mask = sp <= max(10.0, float(np.percentile(sp, 35)) + 4.0)
    flat_vals = seg[flat_mask] if int(flat_mask.sum()) >= 10 else seg
    base = float(np.percentile(flat_vals, 98))
    if not math.isfinite(base) or base >= 250.0 or base < 40.0:
        return None
    p02 = np.nanpercentile(band, 2, axis=0).astype(np.float32)
    is_clear = (p80 >= base - max(6.0, base * 0.04)) & (spread <= max(12.0, base * 0.06))
    # Sparse dark characters in clear base: p02 drops sharply while median stays near clear base.
    imp_col = is_clear & ((p80 - p02) >= max(18.0, base * 0.10)) & ((base - p50) <= max(12.0, base * 0.06))
    edges = np.flatnonzero(np.diff(np.concatenate(([0], imp_col[lo:hi].astype(np.int8), [0]))))
    min_w = max(6, int(round(width * 0.008)))
    max_w = max(24, int(round(width * 0.030)))
    best: tuple[float, float, float, float] | None = None
    for a0, b0 in zip(edges[::2], edges[1::2]):
        a, b = lo + int(a0), lo + int(b0)
        if not (min_w <= b - a <= max_w):
            continue
        # Require clean clear base immediately left of the imprint (no picture clutter right beside it).
        left_pad = max(0, a - max(8, int(round(width * 0.012))))
        if a - left_pad < 6:
            continue
        left_clean = is_clear[left_pad:a] & ((p80[left_pad:a] - p02[left_pad:a]) < max(16.0, base * 0.08))
        if float(left_clean.mean()) < 0.70:
            continue
        # Verify dark characters are spread vertically (distinct top/bottom fields), not one localized blob.
        sub = band[:, a:b]
        dark_rows = np.nanmin(sub, axis=1) < (base - max(16.0, base * 0.09))
        row_idx = np.flatnonzero(dark_rows)
        if row_idx.size < 8:
            continue
        v_span = (int(row_idx[-1]) - int(row_idx[0])) / max(1, band.shape[0])
        if v_span < 0.35 or float(dark_rows.mean()) > 0.45:
            continue
        strength = float(np.nanmax(p80[a:b] - p02[a:b]))
        # F6 prints on the right half of the gap, ~1.65% of view width left of the frame's leading edge.
        cx = 0.5 * (a + b)
        right_edge = cx + width * 0.0165
        left_edge = right_edge - expected_gap_px
        if best is None or strength > best[0]:
            best = (strength, left_edge, right_edge, base)
    if best is None:
        return None
    strength, le, re, base_val = best
    return GapReading(
        left=le,
        right=re,
        center=0.5 * (le + re),
        width=re - le,
        contrast=strength,
        base=base_val,
        mode="imprint",
    )


def find_gap_in_band(
    preview_bgr: np.ndarray,
    x_min: int,
    x_max: int,
    *,
    expected_gap_px: float = 48.0,
) -> GapReading | None:
    """Locate the bright, vertically uniform inter-frame gap inside `[x_min, x_max]`.

    Prefers a gap bounded by sharp steps on both sides; falls back to a single strong border
    paired with `expected_gap_px` when one neighboring negative is too pale to separate from base.
    Returns None when the view is clipped, dark, or shows no clear-base gap in the band.
    """
    if not isinstance(preview_bgr, np.ndarray) or preview_bgr.ndim != 3 or preview_bgr.shape[2] != 3:
        return None
    height, width = preview_bgr.shape[:2]
    if min(height, width) < MIN_SIDE:
        return None
    lo, hi = max(4, int(x_min)), min(width - 4, int(x_max))
    if hi - lo < 16:
        return None

    _, p80, spread = _gap_profiles(preview_bgr)
    seg, sp = p80[lo:hi], spread[lo:hi]
    flat_mask = sp <= max(10.0, float(np.percentile(sp, 35)) + 4.0)
    flat_vals = seg[flat_mask] if int(flat_mask.sum()) >= 10 else seg
    base = float(np.percentile(flat_vals, 98))
    if not math.isfinite(base) or base >= 250.0 or base < 30.0:
        return None

    smooth = np.convolve(np.pad(p80, 2, mode="edge"), np.ones(5, dtype=np.float32) / 5.0, mode="valid")
    diff = np.zeros(width, dtype=np.float32)
    diff[3:-3] = smooth[6:] - smooth[:-6]

    g_lo = max(16, int(round(expected_gap_px * 0.65)))
    g_hi = min(int(round(width * 0.12)), int(round(expected_gap_px * 1.45)))

    is_clear = (p80 >= base - max(6.0, base * 0.04)) & (spread <= max(12.0, base * 0.07))
    # Bridge single-column dust specks inside clear base.
    if width >= 3:
        is_clear[1:-1] |= is_clear[:-2] & is_clear[2:]
    edges = np.flatnonzero(np.diff(np.concatenate(([0], is_clear[lo:hi].astype(np.int8), [0]))))
    runs = [(lo + int(a), lo + int(b)) for a, b in zip(edges[::2], edges[1::2])]

    candidates: list[tuple[float, int, int]] = []
    for a, b in runs:
        if g_lo <= b - a <= g_hi:
            al, ar = max(4, a - 5), min(width - 4, a + 6)
            bl, br = max(4, b - 5), min(width - 4, b + 6)
            le = al + int(np.argmax(diff[al:ar]))
            re = bl + int(np.argmax(-diff[bl:br]))
            if g_lo <= (re - le) <= g_hi:
                contrast = float(diff[le] + (-diff[re]))
                if contrast >= max(6.0, base * 0.04):
                    candidates.append((contrast, le, re))
    if candidates:
        contrast, le, re = max(candidates, key=lambda c: c[0])
        return GapReading(
            left=float(le),
            right=float(re),
            center=0.5 * (le + re),
            width=float(re - le),
            contrast=contrast,
            base=base,
            mode="both",
        )

    # An inter-frame LED data imprint (e.g. Nikon F6) anchors the gap more reliably than a single border.
    imprint_reading = find_f6_imprint_in_band(preview_bgr, lo, hi, expected_gap_px=expected_gap_px)
    if imprint_reading is not None:
        return imprint_reading

    best: tuple[float, float, float, str] | None = None
    min_step = max(8.0, base * 0.05)
    for a, b in runs:
        if b - a < g_lo:
            continue
        al, ar = max(4, a - 5), min(width - 4, a + 6)
        le = al + int(np.argmax(diff[al:ar]))
        ls = float(diff[le])
        bl, br = max(4, b - 5), min(width - 4, b + 6)
        re = bl + int(np.argmax(-diff[bl:br]))
        rs = float(-diff[re])
        if ls >= min_step and (best is None or ls > best[0]):
            best = (ls, float(le), float(le) + expected_gap_px, "left_only")
        if rs >= min_step and (best is None or rs > best[0]):
            best = (rs, float(re) - expected_gap_px, float(re), "right_only")
    if best is not None:
        contrast, le_f, re_f, mode = best
        return GapReading(
            left=le_f,
            right=re_f,
            center=0.5 * (le_f + re_f),
            width=re_f - le_f,
            contrast=contrast,
            base=base,
            mode=mode,
        )
    return None


def measure_shift_2d(
    before_bgr: np.ndarray,
    after_bgr: np.ndarray,
    approx_lag: int,
    *,
    window: int = 45,
) -> tuple[int, float]:
    """Normalized 2-D horizontal gradient cross-correlation around `approx_lag`.

    Positive lag means `after_bgr` sits right of `before_bgr`; returns `(best_lag, correlation)`.
    """
    if before_bgr.shape != after_bgr.shape or before_bgr.ndim != 3:
        return approx_lag, 0.0
    height, width = before_bgr.shape[:2]
    y0, y1 = int(height * 0.15), int(height * 0.85)
    g0 = np.nan_to_num(_peaking_masked_gray(before_bgr)[y0:y1, :], nan=0.0)
    g1 = np.nan_to_num(_peaking_masked_gray(after_bgr)[y0:y1, :], nan=0.0)
    d0 = np.diff(g0, axis=1)
    d1 = np.diff(g1, axis=1)
    cols = d0.shape[1]
    best_lag, best_r = approx_lag, -1.0
    for lag in range(approx_lag - window, approx_lag + window + 1):
        if abs(lag) >= cols - 64:
            continue
        a, b = (d0[:, : cols - lag], d1[:, lag:]) if lag >= 0 else (d0[:, -lag:], d1[:, : cols + lag])
        den = float(np.sqrt((a * a).sum() * (b * b).sum()))
        if den <= 1e-9:
            continue
        r = float((a * b).sum()) / den
        if r > best_r:
            best_r, best_lag = r, lag
    return best_lag, max(0.0, best_r)


def measure_centered_margins(preview_bgr: np.ndarray, max_margin_ratio: float = 0.06) -> tuple[int, int] | None:
    """Width in pixels of thin clear-base borders visible at the left and right edges of a tight frame.

    Returns None when the view is clipped, dark, or either edge does not drop from clear base into picture.
    """
    if not isinstance(preview_bgr, np.ndarray) or preview_bgr.ndim != 3 or preview_bgr.shape[2] != 3:
        return None
    width = preview_bgr.shape[1]
    p50, p80, _ = _gap_profiles(preview_bgr)
    base = float(np.percentile(p80, 99))
    if not math.isfinite(base) or base >= 250.0 or base < 30.0:
        return None
    limit = max(8, int(round(width * max_margin_ratio)))
    drop = max(8.0, base * 0.05)
    # Require clear base right at both outer edges before walking inward to the picture.
    if float(p80[:3].max()) < base - drop or float(p80[-3:].max()) < base - drop:
        return None
    left = next((i for i in range(limit) if p50[i] < base - drop), None)
    right = next((i for i in range(limit) if p50[width - 1 - i] < base - drop), None)
    if left is None or right is None or left == 0 or right == 0:
        return None
    return left, right


def measure_single_edge_offset(
    preview_bgr: np.ndarray,
    expected_frame_px: float,
    *,
    max_margin_ratio: float = 0.14,
) -> float | None:
    """Horizontal shift in pixels (`+` = move film left) for a slightly off-center tight frame.

    Closes the dead zone where one clear-base margin is clipped off-screen and the opposite
    margin is too narrow for `find_gap_in_band`.
    """
    if not isinstance(preview_bgr, np.ndarray) or preview_bgr.ndim != 3 or preview_bgr.shape[2] != 3:
        return None
    width = preview_bgr.shape[1]
    if width < MIN_SIDE or expected_frame_px <= 0.0 or expected_frame_px >= width:
        return None
    p50, p80, spread = _gap_profiles(preview_bgr)
    base = float(np.percentile(p80, 99))
    if not math.isfinite(base) or base >= 250.0 or base < 30.0:
        return None
    drop = max(8.0, base * 0.05)
    flat_cap = max(14.0, base * 0.08)
    left_clear = float(p80[:3].max()) >= base - drop and float(spread[:3].min()) <= flat_cap
    right_clear = float(p80[-3:].max()) >= base - drop and float(spread[-3:].min()) <= flat_cap
    if left_clear == right_clear:
        return None
    limit = max(12, int(round(width * max_margin_ratio)))
    target_margin = 0.5 * (width - expected_frame_px)
    if left_clear:
        edge = next((i for i in range(1, limit) if p50[i] < base - drop), None)
        if edge is None:
            return None
        return float(edge) - target_margin
    edge = next((i for i in range(1, limit) if p50[width - 1 - i] < base - drop), None)
    if edge is None:
        return None
    return -(float(edge) - target_margin)


def measure_preview_tilt_deg(
    gray: np.ndarray,
    *,
    view_turns: int = 0,
    view_mirror: bool = False,
) -> float | None:
    """Signed tilt of the film's horizontal edge in degrees (display orientation), or None when unreadable."""
    if not isinstance(gray, np.ndarray) or gray.ndim != 2:
        return None
    h, w = gray.shape
    if min(h, w) < 64:
        return None
    lum = np.ascontiguousarray(gray, dtype=np.float32)
    if float(lum.max()) > 1.5:
        lum = lum * (1.0 / 255.0)
    # Orient to match what the operator sees on screen so the sign matches physical leveling.
    turns = view_turns % 4
    if turns:
        lum = np.ascontiguousarray(np.rot90(lum, k=-turns))
    if view_mirror:
        lum = np.ascontiguousarray(lum[:, ::-1])
    oh, ow = lum.shape
    readings: list[float] = []
    top = negpy_core.top_edge_slope(lum, (0, oh, 0, ow))
    if top is not None and math.isfinite(top) and abs(top) <= 5.0:
        readings.append(float(top))
    bottom = negpy_core.top_edge_slope(np.ascontiguousarray(lum[::-1, :]), (0, oh, 0, ow))
    if bottom is not None and math.isfinite(bottom) and abs(bottom) <= 5.0:
        readings.append(-float(bottom))
    if not readings:
        return None
    return float(sum(readings) / len(readings))


def find_clear_base_roi(preview_bgr: np.ndarray) -> tuple[float, float, float, float] | None:
    """Propose a normalized `(x, y, w, h)` patch on clean clear film base, avoiding inter-frame data print."""
    if not isinstance(preview_bgr, np.ndarray) or preview_bgr.ndim != 3 or preview_bgr.shape[2] != 3:
        return None
    height, width = preview_bgr.shape[:2]
    if min(height, width) < MIN_SIDE:
        return None
    gap_px = 48.0 * width / 1024.0
    reading = find_gap_in_band(preview_bgr, int(width * 0.03), int(width * 0.97), expected_gap_px=gap_px)
    if reading is None:
        return (0.45, 0.45, 0.10, 0.10) if is_clear_film(preview_bgr) else None
    x0 = max(0, int(round(reading.left)) + 4)
    x1 = min(width, int(round(reading.right)) - 4)
    if x1 - x0 < 6:
        cx = max(0.02, min(0.98, reading.center / width))
        return (max(0.0, cx - 0.008), 0.18, 0.016, 0.08)
    gray = _peaking_masked_gray(preview_bgr)
    win_h = max(12, int(round(height * 0.08)))
    y_start = int(height * 0.14)
    y_end = int(height * 0.86) - win_h
    if y_end <= y_start:
        return None
    # Pick the vertical slice inside the gap that stays brightest and flattest (skips F6 data print).
    best_score = -1e9
    best_y = y_start
    step = max(4, win_h // 3)
    for y in range(y_start, y_end + 1, step):
        patch = gray[y : y + win_h, x0:x1]
        finite = patch[np.isfinite(patch)]
        if finite.size < 20:
            continue
        lo, med, hi = np.percentile(finite, (10, 50, 90))
        score = float(med) - 2.0 * float(hi - lo)
        if score > best_score:
            best_score = score
            best_y = y
    if best_score < 20.0:
        return None
    pw = min(0.03, max(0.008, (x1 - x0) * 0.6 / width))
    cx = 0.5 * (x0 + x1) / width
    ph = win_h / height
    return (
        max(0.0, min(1.0 - pw, cx - pw / 2.0)),
        max(0.0, min(1.0 - ph, best_y / height)),
        pw,
        ph,
    )
