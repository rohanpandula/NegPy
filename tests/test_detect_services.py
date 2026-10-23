"""CAP-03: the clipping service reports a share at the minimum threshold when a caller asks, and keeps its strict default."""

import ast
import logging
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from negpy.services.capture import clipping
from negpy.services.capture.clipping import CLIP_FRACTION, clipped_channels

WHITE = 65535
RGGB = np.array([[0, 1], [3, 2]], dtype=np.uint8)  # LibRaw's codes for "RGBG": 0 red, 1 and 3 green, 2 blue
ROOT = Path(__file__).resolve().parents[1]
INVALID = [-0.0001, 1.0001, math.nan, math.inf, -math.inf, True, False, "0.1", None, [0.1]]


class Raw:
    """What `rawpy.imread` hands back for one file, with the mosaic built by the test."""

    color_desc = b"RGBG"
    raw_pattern = RGGB
    white_level = WHITE
    sizes = types.SimpleNamespace(top_margin=0, left_margin=0)

    def __init__(self, image):
        self.raw_image_visible = image

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def serve(monkeypatch, images):
    """Serve `images`, a dict of file name to mosaic, in place of rawpy."""

    def imread(path):
        found = images[Path(path).name]
        if isinstance(found, BaseException):
            raise found
        return Raw(found)

    monkeypatch.setitem(sys.modules, "rawpy", types.SimpleNamespace(imread=imread))


def red_mosaic(clipped_sites):
    """A 400 by 400 mosaic whose region holds 10000 red photosites, `clipped_sites` of them at the white level."""
    raw = np.full((400, 400), 1000, dtype=np.uint16)
    for i in range(clipped_sites):
        raw[100 + 2 * i, 100] = WHITE  # an even row and column: a red photosite inside the region
    return raw


def test_the_default_hides_a_share_of_exactly_the_fraction_and_lists_one_above_it(monkeypatch):
    serve(monkeypatch, {"Roll_Frame001_R.raf": red_mosaic(10), "Roll_Frame002_R.raf": red_mosaic(11)})
    assert clipped_channels(["Roll_Frame001_R.raf"]) == {}
    assert clipped_channels(["Roll_Frame002_R.raf"]) == {"R": pytest.approx(0.0011)}


def test_a_minimum_of_zero_lists_a_share_of_exactly_the_fraction(monkeypatch):
    serve(monkeypatch, {"Roll_Frame001_R.raf": red_mosaic(10)})
    found = clipped_channels(["Roll_Frame001_R.raf"], min_fraction=0.0)
    assert found == {"R": CLIP_FRACTION}


def test_a_minimum_of_zero_still_hides_a_colour_with_no_clipped_photosite(monkeypatch):
    serve(monkeypatch, {"Roll_Frame001_R.raf": red_mosaic(0), "Roll_Frame001_G.raf": red_mosaic(1)})
    found = clipped_channels(["Roll_Frame001_R.raf", "Roll_Frame001_G.raf"], min_fraction=0.0)
    assert found == {}


def test_one_clipped_photosite_is_enough_at_a_minimum_of_zero(monkeypatch):
    serve(monkeypatch, {"Roll_Frame001_R.raf": red_mosaic(1)})
    assert clipped_channels(["Roll_Frame001_R.raf"], min_fraction=0.0) == {"R": pytest.approx(0.0001)}


def test_a_share_is_listed_when_it_is_above_the_minimum_and_hidden_when_it_is_not(monkeypatch):
    for share, minimum, listed in [
        (0.002, 0.001, True),
        (0.001, 0.001, False),
        (0.001, 0.0009999, True),
        (0.0009999, 0.001, False),
        (0.5, 0.5, False),
        (0.5000001, 0.5, True),
        (1.0, 1, False),
        (1.0, 0.9999, True),
    ]:
        monkeypatch.setattr(clipping, "_file_share", lambda path, letter, share=share: share)
        assert (clipped_channels(["Roll_Frame001_G.raf"], min_fraction=minimum) != {}) is listed, (share, minimum)


def test_the_minimum_applies_to_each_colour_alone(monkeypatch):
    shares = {"R": 0.0009, "G": 0.001, "B": 0.003}
    monkeypatch.setattr(clipping, "_file_share", lambda path, letter: shares[letter])
    paths = ["Roll_Frame001_R.raf", "Roll_Frame001_G.raf", "Roll_Frame001_B.raf"]
    assert clipped_channels(paths) == {"B": 0.003}
    assert clipped_channels(paths, min_fraction=0.0) == shares
    assert clipped_channels(paths, min_fraction=0.001) == {"B": 0.003}
    assert clipped_channels(paths, min_fraction=0.0009) == {"G": 0.001, "B": 0.003}


@pytest.mark.parametrize("minimum", INVALID, ids=repr)
def test_a_minimum_that_is_not_a_number_from_zero_to_one_is_refused_before_any_file_is_read(monkeypatch, minimum):
    monkeypatch.setattr(clipping, "_file_share", lambda path, letter: pytest.fail("a file was read"))
    with pytest.raises(ValueError, match="min_fraction"):
        clipped_channels(["Roll_Frame001_R.raf"], min_fraction=minimum)


@pytest.mark.parametrize("minimum", [0, 0.0, 1, 1.0, 0.5, CLIP_FRACTION])
def test_the_ends_of_the_range_are_accepted(monkeypatch, minimum):
    monkeypatch.setattr(clipping, "_file_share", lambda path, letter: 0.25)
    assert isinstance(clipped_channels(["Roll_Frame001_R.raf"], min_fraction=minimum), dict)


def test_the_minimum_can_only_be_given_by_name():
    with pytest.raises(TypeError):
        clipped_channels(["Roll_Frame001_R.raf"], 0.0)  # ty: ignore[too-many-positional-arguments]


def test_a_file_that_cannot_be_read_leaves_the_other_colours_checked_at_a_minimum_of_zero(monkeypatch, caplog):
    serve(monkeypatch, {"Roll_Frame001_G.raf": OSError("truncated file"), "Roll_Frame001_R.raf": red_mosaic(10)})
    with caplog.at_level(logging.WARNING):
        found = clipped_channels(["Roll_Frame001_G.raf", "Roll_Frame001_R.raf"], min_fraction=0.0)
    assert found == {"R": CLIP_FRACTION} and "truncated file" in caplog.text


def test_a_name_without_an_exposure_letter_is_still_skipped_at_a_minimum_of_zero(monkeypatch):
    seen = []
    monkeypatch.setattr(clipping, "_file_share", lambda path, letter: seen.append(path) or 1.0)
    assert clipped_channels(["r1_Frame001_T001_S01.raf", "Roll_Frame001_IR.raf"], min_fraction=0.0) == {}
    assert seen == []


# --- the letters of the caller ------------------------------------------------------------------------------------------------------


def test_letters_name_the_exposure_of_files_whose_names_carry_none(monkeypatch):
    seen = []
    monkeypatch.setattr(clipping, "_file_share", lambda path, letter: seen.append((path, letter)) or 0.5)
    names = ["r1_Frame001_T001_S01.raf", "r1_Frame001_T001_S02.raf", "r1_Frame001_T001_S03.raf"]
    assert clipped_channels(names, letters=["R", "G", "B"]) == {"R": 0.5, "G": 0.5, "B": 0.5}
    assert seen == [(names[0], "R"), (names[1], "G"), (names[2], "B")]


def test_a_letter_replaces_the_one_in_the_name_and_none_skips_the_file(monkeypatch):
    seen = []
    monkeypatch.setattr(clipping, "_file_share", lambda path, letter: seen.append((path, letter)) or 0.5)
    found = clipped_channels(["Roll_Frame001_R.raf", "Roll_Frame001_G.raf", "Roll_Frame001_B.raf"], letters=["b", None, "R"])
    assert found == {"B": 0.5, "R": 0.5}
    assert seen == [("Roll_Frame001_R.raf", "B"), ("Roll_Frame001_B.raf", "R")]


def test_letters_need_one_for_each_path(monkeypatch):
    monkeypatch.setattr(clipping, "_file_share", lambda path, letter: pytest.fail("a file was read"))
    with pytest.raises(ValueError):
        clipped_channels(["a_R.raf", "b_G.raf"], letters=["R"])
    with pytest.raises(ValueError):
        clipped_channels(["a_R.raf"], letters=["R", "G"])


def test_a_generator_of_paths_is_read_once(monkeypatch):
    monkeypatch.setattr(clipping, "_file_share", lambda path, letter: 0.5)
    assert clipped_channels((name for name in ["a_R.raf", "b_G.raf"])) == {"R": 0.5, "G": 0.5}
    assert clipped_channels((name for name in ["a.raf", "b.raf"]), letters=(one for one in "RG")) == {"R": 0.5, "G": 0.5}


# --- the caller that exists --------------------------------------------------------------------------------------------------------


def test_the_capture_worker_still_calls_the_function_with_the_paths_only():
    tree = ast.parse((ROOT / "negpy" / "desktop" / "workers" / "capture_worker.py").read_text(encoding="utf-8"))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "clipped_channels"]
    assert len(calls) == 1
    assert [ast.unparse(arg) for arg in calls[0].args] == ["paths"] and calls[0].keywords == []
