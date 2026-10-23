"""A capture roll's frames share a crop size and position. Once enough measured crops agree, the roll places the
frames that do not, and it learns only from crops that something measured."""

from dataclasses import replace

import pytest

from negpy.domain.models import WorkspaceConfig
from negpy.features.geometry.logic import (
    autocrop_detection_key,
    map_rect_between_orientations,
    place_on_roll,
    roll_crop,
    roll_crop_for,
    target_aspect,
)

W, H, CX, CY = 0.84, 0.75, 0.50, 0.46


def rect(w=W, h=H, cx=CX, cy=CY):
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def shaped(w):
    """A rect of width w and the roll's shape."""
    return rect(w, H * w / W)


def size(r):
    return r[2] - r[0], r[3] - r[1]


def centre(r):
    return (r[0] + r[2]) / 2, (r[1] + r[3]) / 2


def agreeing(n=4):
    """n crops a few thousandths apart, as a Dock roll gives."""
    return [rect(W + 0.002 * (i % 3 - 1), H + 0.002 * (i % 3 - 1), CX + 0.001 * (i % 2), CY - 0.001 * (i % 2)) for i in range(n)]


def tight():
    roll = roll_crop(agreeing())
    assert roll is not None
    return roll


def frame(number, r, roll="R", **fields) -> WorkspaceConfig:
    """A captured frame whose auto crop was measured under its own settings."""
    base = WorkspaceConfig()
    geometry = replace(base.geometry, crop_from_auto=True, crop_rect=r, **fields)
    geometry = replace(geometry, crop_detect_key=autocrop_detection_key(geometry))
    return replace(base, geometry=geometry, metadata=replace(base.metadata, capture_roll=roll, capture_frame=number))


def drawn(number, r, roll="R", **fields) -> WorkspaceConfig:
    """A frame whose crop was drawn by hand."""
    config = frame(number, r, roll, **fields)
    return replace(config, geometry=replace(config.geometry, crop_from_auto=False, crop_detect_key=""))


def roll_frames():
    return [frame(n, r) for n, r in enumerate(agreeing(4), 1)]


# --- The roll's crop ------------------------------------------------------------------------------------------------


def test_a_roll_is_tight_once_four_measured_crops_agree():
    assert roll_crop(agreeing(3)) is None

    roll = roll_crop(agreeing(4))

    assert roll is not None
    assert (roll.width, roll.height) == pytest.approx((W, H), abs=0.002)
    assert (roll.center_x, roll.center_y) == pytest.approx((CX, CY), abs=0.002)


def test_the_median_outvotes_the_frames_that_are_wrong():
    roll = roll_crop([*agreeing(4), rect(0.99, 0.88), rect(0.38, H, 0.19)])

    assert roll is not None and roll.width == pytest.approx(W, abs=0.002)


@pytest.mark.parametrize("off", [dict(w=0.7), dict(h=0.65), dict(cx=0.4), dict(cy=0.36)], ids=["width", "height", "centre-x", "centre-y"])
def test_a_roll_that_spreads_wider_than_the_dock_holds_is_loose_in_any_dimension(off):
    assert roll_crop([*agreeing(4), *(rect(**off) for _ in range(4))]) is None


def test_the_tolerance_is_a_floor_until_four_mads_is_wider():
    assert tight().tol == (0.012, 0.012, 0.012, 0.012)

    wide = roll_crop([rect(cx=CX + d) for d in (-0.008, -0.004, 0.0, 0.004, 0.008, 0.0)])  # MAD 0.004

    assert wide is not None and wide.tol[2] == pytest.approx(0.016) and wide.tol[3] == 0.012


def test_the_size_tolerance_stays_at_the_floor_however_the_roll_spreads():
    # Crop All Frames trims each frame's border on its own, and on a real roll that spread the widths to a MAD of 0.005,
    # which let frames 2% off stand. The gate does not change size between frames, so they take the roll's.
    noisy = roll_crop([rect(w=W + d) for d in (-0.01, -0.005, 0.0, 0.005, 0.01, 0.0)])  # width MAD 0.005

    assert noisy is not None and noisy.tol[:2] == (0.012, 0.012)
    placed = place_on_roll(rect(w=W - 0.018), False, noisy)
    assert placed.from_roll and not placed.flagged
    assert placed.rect[2] - placed.rect[0] == pytest.approx(noisy.width)


# --- Placing a frame -------------------------------------------------------------------------------------------------


def test_a_confident_frame_near_the_rolls_size_takes_it_exactly_and_keeps_its_place():
    roll = tight()
    own = rect(W + 0.01, H - 0.01, 0.55, 0.40)  # within 0.012 in size, far off in centre

    placed = place_on_roll(own, False, roll)

    assert size(placed.rect) == pytest.approx((roll.width, roll.height))
    assert centre(placed.rect) == pytest.approx((0.55, 0.40))
    assert not placed.from_roll and not placed.flagged
    same = rect(roll.width + 0.001, roll.height)
    assert place_on_roll(same, False, roll).rect == same  # the same crop: no resize, so no second render


def test_a_wrong_size_frame_takes_the_roll_size_around_its_own_centre_unflagged():
    roll = tight()

    placed = place_on_roll(rect(0.99, 0.88, 0.505, 0.452), False, roll)  # rebate taken in, centre within tolerance

    assert placed.from_roll and not placed.flagged
    assert size(placed.rect) == pytest.approx((roll.width, roll.height))
    assert centre(placed.rect) == pytest.approx((0.505, 0.452))


def test_a_frame_far_from_the_roll_is_placed_by_it_and_flagged():
    roll = tight()

    placed = place_on_roll(rect(0.38, H, 0.19, CY), False, roll)  # half a frame

    assert placed.from_roll and placed.flagged
    assert size(placed.rect) == pytest.approx((roll.width, roll.height))
    assert centre(placed.rect) == pytest.approx((roll.center_x, CY))


def test_each_axis_keeps_its_own_centre_while_within_tolerance():
    roll = tight()

    placed = place_on_roll(rect(0.99, 0.88, 0.505, 0.30), False, roll)

    assert placed.flagged and centre(placed.rect) == pytest.approx((0.505, roll.center_y))


def test_a_weak_frame_is_placed_at_the_rolls_size_and_flagged_only_for_a_centre_it_lacked():
    roll = tight()

    own = place_on_roll(rect(W, H, CX + 0.005, CY), True, roll)
    lost = place_on_roll(rect(W, H, CX, 0.55), True, roll)

    assert own.from_roll and not own.flagged and centre(own.rect) == pytest.approx((CX + 0.005, CY))
    assert lost.from_roll and lost.flagged and centre(lost.rect) == pytest.approx((CX, roll.center_y))


def test_a_frame_with_no_rect_takes_the_roll_crop_flagged():
    roll = tight()

    placed = place_on_roll(None, False, roll)

    assert placed.from_roll and placed.flagged
    assert size(placed.rect) == pytest.approx((roll.width, roll.height))
    assert centre(placed.rect) == pytest.approx((roll.center_x, roll.center_y))


def test_a_placed_rect_is_shifted_into_the_frame_never_shrunk():
    edge = roll_crop([rect(0.2, 0.3, 0.895, 0.15)] * 4)  # rests on the right and top edges
    assert edge is not None

    placed = place_on_roll(rect(0.18, 0.27, 0.905, 0.135), False, edge).rect  # its centre is 0.01 further out

    assert size(placed) == pytest.approx((0.2, 0.3))
    assert placed[2] == pytest.approx(1.0) and placed[1] == pytest.approx(0.0)


# --- What the roll learns from ---------------------------------------------------------------------------------------


def test_a_capture_frame_reads_its_roll_from_the_frames_crop_donor_would_accept():
    me = frame(5, None)

    assert roll_crop_for(me, roll_frames()) is not None
    assert roll_crop_for(me, roll_frames()[:3]) is None
    assert roll_crop_for(replace(me, metadata=replace(me.metadata, capture_roll="")), roll_frames()) is None


STRAYS = {
    "ratio": lambda: frame(4, rect(), autocrop_ratio="4:3"),
    "trim": lambda: frame(4, rect(), autocrop_rebate_trim=0.5),
    "roll": lambda: frame(4, rect(), roll="Other"),
    "flagged": lambda: frame(4, rect(), crop_uncertain=True),
    "stale-key": lambda: (lambda f: replace(f, geometry=replace(f.geometry, crop_detect_key="stale")))(frame(4, rect())),
    "armed": lambda: frame(4, None),
    "unnumbered": lambda: replace(frame(4, rect()), metadata=replace(WorkspaceConfig().metadata, capture_roll="R")),
}


@pytest.mark.parametrize("stray", STRAYS)
def test_a_frame_of_another_setup_or_roll_or_a_flagged_or_stale_one_is_no_sample(stray):
    me = frame(9, None)

    assert roll_crop_for(me, [*roll_frames()[:3], STRAYS[stray]()]) is None


@pytest.mark.parametrize(
    "turned",
    [dict(rotation=2), dict(flip_horizontal=True), dict(flip_vertical=True), dict(rotation=1)],
    ids=["half-turn", "flip-h", "flip-v", "quarter-turn"],
)
def test_a_turned_or_mirrored_frame_is_the_same_film(turned):
    # 35 mm film has one frame size: a frame shown another way round carries its crop into this frame's orientation.
    there = (turned.get("rotation", 0), turned.get("flip_horizontal", False), turned.get("flip_vertical", False))
    moved = map_rect_between_orientations(rect(), (0, False, False), there)

    roll = roll_crop_for(frame(9, None), [*roll_frames()[:3], frame(4, moved, **turned)])

    assert roll is not None
    assert (roll.width, roll.height, roll.center_x, roll.center_y) == pytest.approx((W, H, CX, CY), abs=0.002)


def test_a_rect_carried_between_orientations_lands_on_the_same_film():
    r = (0.1, 0.2, 0.5, 0.6)

    assert map_rect_between_orientations(r, (0, False, False), (2, False, False)) == pytest.approx((0.5, 0.4, 0.9, 0.8))
    assert map_rect_between_orientations(r, (0, False, False), (2, True, True)) == pytest.approx(r)  # a half turn is both mirrors
    for there in [(1, False, False), (3, True, False), (2, False, True)]:
        back = map_rect_between_orientations(map_rect_between_orientations(r, (0, False, False), there), there, (0, False, False))
        assert back == pytest.approx(r)


def test_the_roll_does_not_learn_from_crops_it_placed_itself():
    me = frame(9, None)
    placed = [replace(f, geometry=replace(f.geometry, crop_from_roll=True)) for f in roll_frames()]

    assert roll_crop_for(me, [*roll_frames()[:3], *placed]) is None
    assert roll_crop_for(me, [*roll_frames(), *placed]) is not None


# --- Hand-drawn crops teach the roll ---------------------------------------------------------------------------------------


def test_a_hand_drawn_crop_of_the_rolls_shape_sets_the_target_size():
    autos = agreeing(4)
    owner = shaped(0.80)  # 5% smaller than the detector's

    roll = roll_crop(autos, [owner])

    assert roll is not None
    assert (roll.width, roll.height) == pytest.approx(size(owner))
    assert place_on_roll(autos[0], False, roll).from_roll  # the detector's crop is now off the owner's size


def test_the_median_of_several_hand_drawn_crops_is_the_target():
    roll = roll_crop(agreeing(4), [shaped(0.80), shaped(0.82), shaped(0.78)])

    assert roll is not None and roll.width == pytest.approx(0.80)


@pytest.mark.parametrize(
    "artistic",
    [rect(0.60, 0.60), rect(W, 0.30), shaped(0.70), shaped(0.99)],
    ids=["square", "panorama", "much-smaller", "much-larger"],
)
def test_an_artistic_crop_does_not_teach_the_roll(artistic):
    assert roll_crop(agreeing(4), [artistic]) == roll_crop(agreeing(4))


def test_a_hand_drawn_crop_is_held_to_the_auto_size_only_once_there_are_two_auto_samples():
    smaller = shaped(0.70)  # the right shape, 17% smaller

    one_auto = roll_crop([rect()], [smaller] * 3)
    two_autos = roll_crop([rect(), rect()], [smaller] * 3)

    assert one_auto is not None and one_auto.width == pytest.approx(0.70)
    assert two_autos is None  # the drawn crops do not count, which leaves two samples


def test_hand_drawn_crops_do_not_hide_a_spread_in_the_others():
    autos = [rect(cx=CX + d) for d in (-0.03, 0.03, -0.03, 0.03)]

    assert roll_crop(autos, [rect(), rect()]) is None


def test_with_no_auto_sample_a_hand_drawn_crop_is_judged_by_the_target_shape():
    crops = [rect()] * 4

    assert roll_crop([], crops, aspect=W / H) is not None
    assert roll_crop([], crops, aspect=W / H * 1.1) is None
    assert roll_crop([], crops) is None


def test_a_roll_reads_the_hand_drawn_crops_of_its_own_film_in_any_orientation():
    me = frame(9, None)
    owner = shaped(0.80)

    assert roll_crop_for(me, [*roll_frames(), drawn(5, owner)]).width == pytest.approx(0.80)
    assert roll_crop_for(me, [*roll_frames(), drawn(6, owner, rotation=2)]).width == pytest.approx(0.80)
    assert roll_crop_for(me, [*roll_frames(), drawn(7, owner, roll="Other")]).width == pytest.approx(W, abs=0.002)


def test_target_aspect_is_the_crop_shape_in_normalized_units():
    assert target_aspect("3:2", (4000, 3000)) == pytest.approx(1.125)
    assert target_aspect("3:2", (3000, 4000)) == pytest.approx(1 / 1.125)
    assert target_aspect("Free", (4000, 3000)) is None
    assert target_aspect("Original", (4000, 3000)) is None
