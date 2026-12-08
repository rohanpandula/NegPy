"""Synthetic-preview tests for the frame alignment measurement (no hardware, no files)."""

import numpy as np

from negpy.services.capture.align import (
    AlignmentMeasurement,
    correction_steps,
    is_clear_film,
    measure_frame_shift,
)

H = 480
W = 640


def make_frame(left: int | None = None, right: int | None = None, *, background: int = 20, frame: int = 220) -> np.ndarray:
    """Dark gate with a bright rectangle spanning the central rows; columns clip like a preview."""
    image = np.full((H, W, 3), background, np.uint8)
    left = 64 if left is None else left
    right = left + 512 if right is None else right
    y0, y1 = int(H * 0.2), int(H * 0.8)
    image[y0:y1, max(0, left) : min(W, right)] = frame
    return image


def test_frame_shifted_right_reports_positive_error():
    measurement = measure_frame_shift(make_frame(left=94, right=606), target_margin=0.1)
    assert isinstance(measurement, AlignmentMeasurement)
    assert measurement.edge_x is not None
    assert measurement.error_mm > 0.5
    assert measurement.confidence > 0.3


def test_frame_shifted_left_reports_negative_error():
    measurement = measure_frame_shift(make_frame(left=34, right=546), target_margin=0.1)
    assert measurement.edge_x is not None
    assert measurement.error_mm < -0.5
    assert measurement.confidence > 0.3


def test_centred_frame_is_within_the_deadband():
    measurement = measure_frame_shift(make_frame(), target_margin=0.1)
    assert abs(measurement.error_mm) < 0.12
    assert measurement.confidence > 0.5


def test_left_clipped_frame_still_measures_but_with_lower_confidence():
    clipped = make_frame(left=-100, right=576)
    measurement = measure_frame_shift(clipped, target_margin=0.1)
    assert measurement.edge_x is not None
    assert measurement.edge_x > W * 0.7
    assert abs(measurement.error_mm) < 0.12
    assert measurement.confidence > 0.1

    both = measure_frame_shift(make_frame(), target_margin=0.1)
    assert measurement.confidence < both.confidence - 0.1

    shifted = measure_frame_shift(make_frame(left=-80, right=596), target_margin=0.1)
    assert shifted.error_mm > 0.5


def test_both_edges_are_used_and_their_midpoint_reported():
    measurement = measure_frame_shift(make_frame(left=100, right=484), target_margin=0.1)
    assert measurement.edge_x is not None
    assert abs(measurement.edge_x - 100) <= 2
    # Centre 292 against target 320: the whole frame sits left.
    assert measurement.error_mm < -0.5
    assert measurement.confidence > 0.5


def test_noise_only_frame_has_low_confidence():
    rng = np.random.default_rng(7)
    noise = np.clip(rng.normal(128, 18, (H, W, 3)), 0, 255).astype(np.uint8)
    measurement = measure_frame_shift(noise)
    assert measurement.confidence < 0.35


def test_featureless_grey_has_zero_confidence():
    grey = np.full((H, W, 3), 128, np.uint8)
    measurement = measure_frame_shift(grey)
    assert measurement.confidence == 0.0
    assert measurement.error_mm == 0.0
    assert measurement.edge_x is None


def test_invalid_and_tiny_frames_have_zero_confidence():
    assert measure_frame_shift(None).confidence == 0.0  # type: ignore[arg-type]
    assert measure_frame_shift(np.zeros((H, W), np.uint8)).confidence == 0.0
    assert measure_frame_shift(np.zeros((H, W, 3), np.float32)).confidence == 0.0
    assert measure_frame_shift(np.zeros((10, 10, 3), np.uint8)).confidence == 0.0


def test_low_contrast_edge_is_less_confident_than_high_contrast():
    low = measure_frame_shift(make_frame(background=90, frame=110))
    high = measure_frame_shift(make_frame(background=20, frame=240))
    assert low.edge_x is not None and high.edge_x is not None
    assert 0.0 < low.confidence <= high.confidence


def test_correction_steps_are_positive_for_a_positive_error():
    steps = correction_steps(1.0)
    assert 1 <= len(steps) <= 2
    assert all(step > 0 for step in steps)
    assert abs(sum(steps) - 1.0) < 1e-9
    assert abs(steps[1]) < abs(steps[0])


def test_correction_steps_are_negative_for_a_negative_error():
    steps = correction_steps(-0.8)
    assert len(steps) == 2
    assert all(step < 0 for step in steps)


def test_correction_steps_respect_the_deadband():
    assert correction_steps(0.0) == []
    assert correction_steps(0.12) == []
    assert correction_steps(0.13) != []


def test_correction_steps_clamp_total_and_keep_two_steps_at_most():
    steps = correction_steps(9.0)
    assert len(steps) == 2
    assert abs(sum(steps)) <= 2.5 + 1e-9
    assert abs(sum(steps)) > 2.49


def test_target_column_follows_the_margin():
    measurement = measure_frame_shift(make_frame(), target_margin=0.1)
    assert measurement.target_x == round(W * 0.1)


def _dock_preview(name):
    from pathlib import Path
    import cv2

    return cv2.imread(str(Path(__file__).parent / "fixtures" / "crop" / name))


def test_real_negative_alignment_uses_picture_edges_not_holder():
    measurement = measure_frame_shift(_dock_preview("dock-bright-frame.png"))
    # Inner picture edges are x=61 and x=596; the holder edge is x=38.
    assert measurement.edge_x is not None
    assert 58 <= measurement.edge_x <= 65
    assert 0.25 < measurement.error_mm < 0.75
    assert measurement.confidence > 0.5


def test_clipped_negative_aligns_from_the_remaining_picture_edge():
    measurement = measure_frame_shift(_dock_preview("dock-clipped-frame.jpg"))
    # The picture continues beyond the left side; its right edge is x=529.
    assert measurement.edge_x is not None and 525 <= measurement.edge_x <= 533
    assert measurement.error_mm < -2.5
    assert measurement.confidence > 0.35


def test_blank_tail_does_not_align_to_the_fixed_holder():
    measurement = measure_frame_shift(_dock_preview("dock-blank-tail.jpg"))
    assert measurement.confidence == 0.0
    assert measurement.edge_x is None


def test_clear_film_is_distinct_from_pictures_dark_preview_and_clipping():
    assert is_clear_film(_dock_preview("dock-blank-tail.jpg"))
    assert is_clear_film(_dock_preview("dock-cut-tail.jpg"))
    for name in ("dock-bright-frame.png", "dock-clipped-frame.jpg", "dock-clipped-bottom.jpg"):
        assert not is_clear_film(_dock_preview(name))
    assert not is_clear_film(np.zeros((480, 640, 3), np.uint8))
    assert not is_clear_film(np.full((480, 640, 3), 255, np.uint8))
    assert not is_clear_film(None)


def _fading_right_border(left, right, end_level):
    profile = np.full(W, 20, np.float32)
    profile[20:612] = 220
    profile[left:right] = np.linspace(150, end_level, right - left)
    return np.broadcast_to(profile[None, :, None], (H, W, 3)).astype(np.uint8).copy()


def test_reference_tracks_the_same_border_when_its_partner_disappears():
    first = measure_frame_shift(_fading_right_border(44, 588, 217))
    moved = _fading_right_border(33, 577, 220)
    independent = measure_frame_shift(moved)
    assert abs((independent.error_mm - first.error_mm) / 0.8) < 0.2
    tracked = measure_frame_shift(moved, reference=first)
    assert tracked.right_x is None
    assert tracked.left_x == first.left_x - 11
    assert tracked.polarity == first.polarity
    assert abs(tracked.error_mm - first.error_mm + 11 * 36 / W) < 1e-9
    assert tracked.confidence >= 0.35


def test_a_single_border_does_not_establish_a_paired_reference():
    first = measure_frame_shift(make_frame(left=-100, right=576))
    assert first.left_x is None
    invalid = measure_frame_shift(make_frame(left=-111, right=565), reference=first)
    assert invalid.confidence == 0 and invalid.edge_x is None


def test_reference_does_not_rebind_to_an_unrelated_or_resized_picture():
    first = measure_frame_shift(_fading_right_border(44, 588, 217))
    for picture in (np.zeros((H, W, 3), np.uint8), make_frame()[::2, ::2]):
        measured = measure_frame_shift(picture, reference=first)
        assert measured.confidence == 0 and measured.edge_x is None


def test_a_thin_negative_that_fades_into_the_gap_is_placed_by_the_neighbours_border():
    profile = np.full(W, 170, np.float32)  # a picture as clear as the film base
    gap = round(W * (1 - 2 * 0.055) * 2 / 36)
    border = round(W * (1 - 0.055))
    profile[border : border + gap] = 172
    profile[border + gap :] = 136  # the next picture
    picture = np.broadcast_to(profile[None, :, None], (H, W, 3)).astype(np.uint8).copy()
    measured = measure_frame_shift(picture)
    assert measured.confidence >= 0.35
    assert abs(measured.error_mm) < 0.15


def test_measure_single_edge_offset_closes_slightly_off_center_dead_zone():
    from negpy.services.capture.align import measure_single_edge_offset

    # 1024 px wide view, 1006 px frame (9 px centered margin on each side).
    # Shifted 15 px right: 24 px clear base on left, picture clipped at right edge.
    right_shifted = np.full((680, 1024, 3), 120, np.uint8)
    right_shifted[:, :24] = 202
    offset = measure_single_edge_offset(right_shifted, expected_frame_px=1006.0)
    assert offset is not None
    assert abs(offset - 15.0) <= 2.0

    # Shifted 18 px left: 27 px clear base on right, picture clipped at left edge.
    left_shifted = np.full((680, 1024, 3), 120, np.uint8)
    left_shifted[:, 1024 - 27 :] = 202
    offset_l = measure_single_edge_offset(left_shifted, expected_frame_px=1006.0)
    assert offset_l is not None
    assert abs(offset_l - (-18.0)) <= 2.0

    # Both edges clear -> returns None (measure_centered_margins handles it).
    both_clear = np.full((680, 1024, 3), 120, np.uint8)
    both_clear[:, :9] = 202
    both_clear[:, -9:] = 202
    assert measure_single_edge_offset(both_clear, expected_frame_px=1006.0) is None


def test_is_clear_film_respects_measured_base_reference_and_dense_tip():
    from negpy.services.capture.align import is_dense_film

    pale_picture = np.full((480, 640, 3), 140, np.uint8)
    clear_base = np.full((480, 640, 3), 205, np.uint8)
    dense_tip = np.full((480, 640, 3), 18, np.uint8)
    assert is_clear_film(pale_picture)
    assert not is_clear_film(pale_picture, base_ref=205.0)
    assert is_clear_film(clear_base, base_ref=205.0)
    assert is_dense_film(dense_tip)
    assert not is_dense_film(clear_base)


def test_find_gap_in_band_ignores_data_print_and_blue_peaking():
    from negpy.services.capture.align import find_gap_in_band

    view = np.full((680, 1024, 3), 130, np.uint8)
    view[:, 106:154] = 202  # 48 px clear-base gap
    view[200:380, 120:140] = 25  # Nikon F6 inter-frame data print
    # Blue focus-peaking overlay painted along a picture edge (BGR: B=255, G=0, R=0)
    view[100:550, 220:225] = (255, 0, 0)
    reading = find_gap_in_band(view, 40, 340, expected_gap_px=48.0)
    assert reading is not None
    assert reading.mode == "both"
    assert abs(reading.center - 130.0) <= 2.0
    assert abs(reading.width - 48.0) <= 3.0


def test_find_gap_in_band_falls_back_on_pale_neighbor_and_rejects_clipping():
    from negpy.services.capture.align import find_gap_in_band

    view = np.full((680, 1024, 3), 202, np.uint8)
    view[:, :110] = 135  # previous frame dark; next frame pale at base level
    reading = find_gap_in_band(view, 40, 340, expected_gap_px=48.0)
    assert reading is not None
    assert reading.mode == "left_only"
    assert abs(reading.left - 110.0) <= 2.0
    assert abs(reading.center - 134.0) <= 2.0

    clipped = np.full((680, 1024, 3), 253, np.uint8)
    clipped[:, :110] = 180
    assert find_gap_in_band(clipped, 40, 340, expected_gap_px=48.0) is None


def test_measure_shift_2d_tracks_horizontal_shift_despite_blue_peaking():
    from negpy.services.capture.align import measure_shift_2d

    rng = np.random.default_rng(7)
    strip = rng.integers(40, 190, (680, 1200, 1), dtype=np.uint8)
    strip = np.repeat(strip, 3, axis=2)
    before = strip[:, :1024].copy()
    after = strip[:, 140 : 140 + 1024].copy()
    after[120:520, 400:406] = (255, 0, 0)  # blue focus peaking
    lag, corr = measure_shift_2d(before, after, -135, window=25)
    assert lag == -140
    assert corr > 0.9


def test_measure_centered_margins_reads_thin_clear_base_edges():
    from negpy.services.capture.align import measure_centered_margins

    view = np.full((680, 1024, 3), 130, np.uint8)
    view[:, :9] = 200
    view[:, 1016:] = 200
    assert measure_centered_margins(view) == (9, 8)
    assert measure_centered_margins(np.full((680, 1024, 3), 253, np.uint8)) is None


def test_find_gap_in_band_handles_heavy_f6_data_print_and_clear_leader_before_frame_1():
    from negpy.services.capture.align import find_gap_in_band

    # Heavy Nikon F6 inter-frame data print covering 50% of the gap height.
    view = np.full((680, 1024, 3), 120, np.uint8)
    view[:, 110:158] = 204
    view[120:460, 118:150] = 20  # 50% of frame height dark text in the gap
    reading = find_gap_in_band(view, 40, 340, expected_gap_px=48.0)
    assert reading is not None
    assert reading.mode == "both"
    assert abs(reading.center - 134.0) <= 2.0

    # Frame 1 sitting right of 220 px of clear film leader (no left neighbor frame).
    leader_view = np.full((680, 1024, 3), 125, np.uint8)
    leader_view[:, :220] = 202
    leader = find_gap_in_band(leader_view, 40, 960, expected_gap_px=48.0)
    assert leader is not None
    assert leader.mode == "right_only"
    assert abs(leader.right - 220.0) <= 2.0
    assert abs(leader.center - (220.0 - 24.0)) <= 2.0


def test_measure_preview_tilt_deg_reports_signed_angle_and_respects_mirror():
    import math

    from negpy.services.capture.align import measure_preview_tilt_deg

    h, w = 480, 640
    yy, xx = np.mgrid[0:h, 0:w]
    slope = math.tan(math.radians(0.6))
    gray = np.full((h, w), 190, dtype=np.uint8)
    gray[yy < (16 + slope * (xx - w / 2))] = 10
    gray[yy > (h - 16 + slope * (xx - w / 2))] = 10

    angle = measure_preview_tilt_deg(gray)
    assert angle is not None
    assert abs(angle - 0.6) <= 0.1
    mirrored = measure_preview_tilt_deg(gray, view_mirror=True)
    assert mirrored is not None
    assert abs(mirrored - (-0.6)) <= 0.1


def test_find_clear_base_roi_picks_clean_leader_or_unprinted_gap_slice():
    from negpy.services.capture.align import find_clear_base_roi

    # Clear leader -> center patch.
    leader = np.full((680, 1024, 3), 200, np.uint8)
    roi = find_clear_base_roi(leader)
    assert roi == (0.45, 0.45, 0.10, 0.10)

    # Gap at x=120..168 with Nikon F6 data print occupying rows 220..520.
    view = np.full((680, 1024, 3), 115, np.uint8)
    view[:, 120:168] = 205
    view[220:520, 126:162] = 20  # dark printed characters
    gap_roi = find_clear_base_roi(view)
    assert gap_roi is not None
    gx, gy, gw, gh = gap_roi
    # Must land horizontally inside the gap (120..168 / 1024 = 0.117..0.164)
    assert 0.115 <= gx + gw / 2 <= 0.166
    # Must land vertically in the clean upper or lower unprinted slice (not inside rows 220..520)
    y_mid = (gy + gh / 2) * 680
    assert y_mid < 220 or y_mid > 520


def test_find_f6_imprint_in_band_anchors_gap_even_between_two_pale_blank_frames():
    from negpy.services.capture.align import find_f6_imprint_in_band, find_gap_in_band

    # Two completely pale/blank frames at clear-base brightness (zero picture border!),
    # with only a Nikon F6 vertical inter-frame LED imprint at x=120..136.
    view = np.full((680, 1024, 3), 228, np.uint8)
    view[120:155, 120:136] = 175  # shutter digits near top
    view[320:360, 120:136] = 175  # aperture/EV near middle
    view[510:545, 120:136] = 175  # focal length near bottom

    imp = find_f6_imprint_in_band(view, 40, 340, expected_gap_px=48.0)
    assert imp is not None
    assert imp.mode == "imprint"
    assert abs(imp.right - (128.0 + 1024 * 0.0165)) <= 2.0

    # find_gap_in_band automatically falls back to find_f6_imprint_in_band!
    gap = find_gap_in_band(view, 40, 340, expected_gap_px=48.0)
    assert gap is not None
    assert gap.mode == "imprint"
