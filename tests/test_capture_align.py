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
