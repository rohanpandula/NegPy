"""The focus score of a preview, and a roll's verdict on which of its frames are clearly softer than the rest."""

import math
import statistics
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from ast_imports import imports
from negpy.services.rendering import sharpness
from negpy.services.rendering.sharpness import MIN_ROLL_FRAMES, SOFT_RATIO, sharpness_score, soft_frames

ROOT = Path(__file__).resolve().parents[1]


def scene(seed: int = 0, shape: tuple = (600, 800)) -> np.ndarray:
    """A linear RGB frame with the look of a scan: structure at every scale, hard edges and a little grain."""
    rng = np.random.default_rng(seed)
    h, w = shape
    luma = np.zeros(shape, np.float32)
    for sigma in (1.0, 2.0, 4.0, 8.0, 16.0, 32.0):
        luma += cv2.GaussianBlur(rng.standard_normal(shape).astype(np.float32), (0, 0), sigma) * sigma**0.5
    luma = (luma - luma.min()) / (luma.max() - luma.min())
    for _ in range(25):  # edges: rectangles of another tone
        y, x = rng.integers(0, h - 80), rng.integers(0, w - 80)
        luma[y : y + rng.integers(20, 80), x : x + rng.integers(20, 80)] *= rng.uniform(0.3, 1.5)
    luma += rng.normal(0, 0.004, shape).astype(np.float32)  # grain
    rgb = np.stack([luma * 0.9, luma, luma * 1.1], axis=2)
    return np.clip(rgb * 0.8 + 0.03, 0.0, 1.0).astype(np.float32)


def blur(image: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), sigma)


def test_a_blurred_frame_scores_lower_the_more_it_is_blurred():
    sharp = scene()
    scores = [sharpness_score(sharp)] + [sharpness_score(blur(sharp, s)) for s in (0.5, 0.75, 1.0, 1.5, 2.5)]

    assert all(a > b for a, b in zip(scores, scores[1:])), scores
    assert scores[3] < 0.6 * scores[0], "a blur of one pixel takes the score to about half"
    assert scores[2] < SOFT_RATIO * scores[0], "and three quarters of a pixel falls under the soft line of a roll of like frames"


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_blur_lowers_the_score_of_any_scene(seed):
    sharp = scene(seed)

    assert sharpness_score(blur(sharp, 1.0)) < 0.6 * sharpness_score(sharp)


def test_exposure_and_contrast_do_not_move_the_score():
    sharp = scene()
    base = sharpness_score(sharp)

    for gain in (0.25, 0.5, 1.2):
        assert sharpness_score(sharp * gain) == pytest.approx(base, rel=0.01), gain
    assert sharpness_score(sharp * 0.5 + 0.05) == pytest.approx(base, rel=0.15), "a flatter, lifted frame"


def test_a_frame_with_less_scene_detail_still_scores_by_its_focus():
    """The plain Laplacian variance falls a hundredfold from a busy scene to a bland one. The ratio does not."""
    busy, bland = scene(1), scene(2) * 0.15 + 0.4
    assert float(np.var(cv2.Laplacian(busy[..., 1], cv2.CV_32F))) > 20 * float(np.var(cv2.Laplacian(bland[..., 1], cv2.CV_32F)))

    assert sharpness_score(bland) == pytest.approx(sharpness_score(busy), rel=0.35)


def test_the_crop_picks_the_part_that_is_read():
    sharp = scene()
    mixed = sharp.copy()
    mixed[:, 400:] = blur(sharp, 2.0)[:, 400:]  # the left half is sharp, the right half soft

    left, right = (0.0, 0.0, 0.5, 1.0), (0.5, 0.0, 1.0, 1.0)

    assert sharpness_score(mixed, left) > 1.8 * sharpness_score(mixed, right)
    assert sharpness_score(mixed, left) == pytest.approx(sharpness_score(sharp, left), rel=0.1)


def test_only_the_middle_of_the_picture_is_read():
    sharp = scene()
    framed = blur(sharp, 3.0)
    framed[150:450, 200:600] = sharp[150:450, 200:600]  # sharp in the middle 50%, soft in the border

    assert sharpness_score(framed) == pytest.approx(sharpness_score(sharp), rel=0.1)


def test_the_best_tiles_carry_the_score_so_background_blur_does_not():
    """A subject in focus against a background out of focus is not a soft frame."""
    sharp = scene()
    portrait = blur(sharp, 4.0)
    portrait[150:450, 250:550] = sharp[150:450, 250:550]

    assert sharpness_score(portrait) > 0.8 * sharpness_score(sharp)
    assert sharpness_score(portrait) > 3 * sharpness_score(blur(sharp, 4.0))


def test_dust_does_not_lift_a_soft_frame_over_a_roll_of_sharp_ones():
    sharp = scene()
    soft = blur(sharp, 1.5)
    rng = np.random.default_rng(9)
    for _ in range(40):
        y, x = rng.integers(2, 598), rng.integers(2, 798)
        soft[y - 1 : y + 2, x - 1 : x + 2] *= 0.7

    assert sharpness_score(soft) < SOFT_RATIO * sharpness_score(sharp)


def test_nothing_to_judge_is_nan_not_a_score():
    rng = np.random.default_rng(0)
    flat = np.full((600, 800, 3), 0.4, np.float32) + rng.normal(0, 2e-4, (600, 800, 3)).astype(np.float32)

    assert math.isnan(sharpness_score(flat)), "grain alone reads as detail at a ratio of 4, and must not stand for a sharp frame"
    assert math.isnan(sharpness_score(np.zeros((600, 800, 3), np.float32)))
    assert math.isnan(sharpness_score(np.full((600, 800, 3), 0.4, np.float32)))
    assert math.isnan(sharpness_score(scene(shape=(100, 120)))), "too small to hold two tiles each way"


def test_a_plane_and_a_four_channel_buffer_are_read_like_the_rgb_one():
    sharp = scene()

    assert math.isfinite(sharpness_score(sharp[..., 1]))
    assert math.isfinite(sharpness_score(np.concatenate([sharp, sharp[..., :1]], axis=2)))


def test_a_buffer_past_1600_px_is_read_at_1600():
    small = scene(shape=(600, 800))
    big = np.repeat(np.repeat(small, 4, axis=0), 4, axis=1)  # 2400 x 3200: averaged back down by 2, it is 1200 x 1600

    assert sharpness_score(big) == pytest.approx(sharpness_score(np.repeat(np.repeat(small, 2, axis=0), 2, axis=1)), rel=0.05)


def test_a_crop_outside_the_picture_is_clamped_not_an_error():
    sharp = scene()

    assert math.isfinite(sharpness_score(sharp, (-0.2, -0.1, 1.3, 1.2)))
    assert math.isnan(sharpness_score(sharp, (0.5, 0.5, 0.5, 0.5)))


# --- the roll's verdict --------------------------------------------------------------------------------------------

# The scores of ten frames of PoolDayROll2 (frames 3, 14, ... 102 of 115), read off their real 1600 px previews. Frames 80,
# 91 and 102 are visibly soft at four times zoom; the others are crisp down to the grain.
POOL_DAY = {3: 0.260, 14: 0.241, 25: 0.293, 36: 0.441, 47: 0.359, 58: 0.306, 69: 0.465, 80: 0.107, 91: 0.137, 102: 0.122}


def test_the_soft_frames_of_a_real_roll_are_the_ones_found():
    assert soft_frames(POOL_DAY) == {80, 91, 102}


def test_marks_appear_as_the_real_roll_is_scored_in_the_order_it_was_shot():
    seen, flagged = {}, []
    for frame, score in POOL_DAY.items():
        seen[frame] = score
        flagged.append(soft_frames(seen))

    assert flagged[:4] == [set()] * 4, "nothing while the roll is still saying what sharp is"
    assert all(marks <= {80, 91, 102} for marks in flagged), "no sharp frame is marked on the way"
    assert flagged[7] == {80}, "the first soft frame is marked as soon as it is scored"
    assert flagged[-1] == {80, 91, 102}


def test_a_spread_around_the_median_could_not_have_found_them():
    """Three soft frames of ten swell the median absolute deviation until median - 4 MADs is below zero, so no frame could
    ever fall under it. That is why the line is a share of the median."""
    scores = list(POOL_DAY.values())
    median = statistics.median(scores)
    mad = statistics.median(abs(s - median) for s in scores)

    assert median - 4 * mad < 0
    assert min(s for f, s in POOL_DAY.items() if f not in (80, 91, 102)) > SOFT_RATIO * median


def test_a_roll_says_nothing_until_four_frames_have_a_score():
    assert MIN_ROLL_FRAMES == 4
    assert soft_frames({1: 0.30, 2: 0.31, 3: 0.05}) == set()
    assert soft_frames({1: 0.30, 2: 0.31, 3: 0.30, 4: 0.05}) == {4}


def test_a_frame_is_soft_only_under_seventy_per_cent_of_the_median():
    assert soft_frames({1: 1.0, 2: 1.0, 3: 1.0, 4: 0.69}) == {4}
    assert soft_frames({1: 1.0, 2: 1.0, 3: 1.0, 4: 0.70}) == set()


def test_a_frame_with_nothing_to_judge_is_neither_counted_nor_flagged():
    scores = {1: 0.30, 2: 0.30, 3: 0.30, 4: math.nan, 5: None}

    assert soft_frames(scores) == set(), "three scores are not a roll"
    assert soft_frames({**scores, 6: 0.30, 7: 0.1}) == {7}
    assert 4 not in soft_frames({**scores, 6: 0.30, 7: 0.1}) and 5 not in soft_frames({**scores, 6: 0.30, 7: 0.1})


def test_a_roll_of_alike_frames_flags_none():
    assert soft_frames({i: 0.30 + 0.01 * (i % 3) for i in range(12)}) == set()


def test_a_roll_that_is_mostly_soft_is_judged_against_itself():
    """No frame is softer than the rest when the rest is soft. The line is the roll's own, not a fixed score."""
    assert soft_frames({i: 0.10 + 0.005 * i for i in range(8)}) == set()


def test_frames_can_be_named_by_anything_hashable():
    assert soft_frames({"a": 1.0, ("b", 1): 1.0, 3: 1.0, "d": 0.2}) == {"d"}


# --- layering ------------------------------------------------------------------------------------------------------


def test_the_module_imports_no_qt_or_desktop_code():
    names = imports(ROOT / "negpy" / "services" / "rendering" / "sharpness.py", inside_functions=True)

    assert not [n for n in names if n.startswith(("PyQt6", "negpy.desktop"))]


def test_importing_it_loads_no_qt_or_desktop_module():
    code = (
        "import sys, negpy.services.rendering.sharpness; "
        "print(sorted(m for m in sys.modules if m.startswith('PyQt6') or m.startswith('negpy.desktop')))"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)

    assert result.stdout.strip() == "[]", "the headless engine can call it without Qt"


def test_the_files_that_use_it_import_it_inside_their_functions():
    for path in ("desktop/controller.py", "desktop/workers/render.py", "desktop/session.py", "services/rendering/preview_manager.py"):
        loads = imports(ROOT / "negpy" / path, inside_functions=False)
        assert not [n for n in loads if n.startswith("negpy.services.rendering.sharpness")], path


def test_the_score_version_is_stored_beside_the_scores():
    assert isinstance(sharpness.SCORE_VERSION, int) and sharpness.SCORE_VERSION >= 1


def test_a_roll_can_set_its_own_soft_ratio():
    # The redesign's Soft Below roll setting arrives as this ratio.
    scores = {1: 1.0, 2: 1.0, 3: 1.0, 4: 0.8}
    assert soft_frames(scores) == set()
    assert soft_frames(scores, ratio=0.85) == {4}
