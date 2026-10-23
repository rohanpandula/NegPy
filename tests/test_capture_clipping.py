"""The per-colour clipping check reads each exposure's own colour off the raw photosites."""

import ast
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from negpy.services.capture import clipping
from negpy.services.capture.clipping import CLIP_FRACTION, CLIP_LEVEL, clip_share, clipped_channels, exposure_letter

WHITE = 65535
RGGB = np.array([[0, 1], [3, 2]], dtype=np.uint8)  # LibRaw's codes for "RGBG": 0 red, 1 and 3 green, 2 blue
RED, GREEN, BLUE = {0}, {1, 3}, {2}


def mosaic(height=64, width=80, level=1000):
    return np.full((height, width), level, dtype=np.uint16)


def photosites(raw, wanted, origin=(0, 0)):
    """A boolean mask of the photosites of the `wanted` colours."""
    rows, columns = np.indices(raw.shape)
    return np.isin(RGGB[(rows + origin[0]) % 2, (columns + origin[1]) % 2], list(wanted))


def test_clipped_red_photosites_flag_red_and_nothing_else():
    raw = mosaic()
    raw[photosites(raw, RED)] = WHITE  # every red photosite sits at the top, the other colours stay low

    assert clip_share(raw, RGGB, RED, WHITE) == 1.0
    assert clip_share(raw, RGGB, GREEN, WHITE) == 0.0
    assert clip_share(raw, RGGB, BLUE, WHITE) == 0.0


def test_both_green_photosites_of_the_tile_count_as_green():
    raw = mosaic()
    raw[photosites(raw, GREEN)] = WHITE

    assert clip_share(raw, RGGB, GREEN, WHITE) == 1.0
    assert clip_share(raw, RGGB, RED, WHITE) == 0.0


def test_the_bright_surround_is_not_counted():
    raw = mosaic()
    raw[:16, :] = raw[48:, :] = WHITE  # the film holder above and below the picture
    raw[:, :20] = raw[:, 60:] = WHITE  # and to its sides

    assert all(clip_share(raw, RGGB, colour, WHITE) == 0.0 for colour in (RED, GREEN, BLUE))


def test_a_bright_middle_is_counted():
    raw = mosaic()
    raw[20:44, 30:50] = WHITE

    assert clip_share(raw, RGGB, RED, WHITE) > 0.1


@pytest.mark.parametrize(
    ("value", "clipped"),
    [(WHITE, True), (int(np.ceil(CLIP_LEVEL * WHITE)), True), (int(np.ceil(CLIP_LEVEL * WHITE)) - 1, False)],
)
def test_the_level_is_98_percent_of_the_white_level(value, clipped):
    raw = mosaic()
    raw[photosites(raw, RED)] = value

    assert (clip_share(raw, RGGB, RED, WHITE) > 0) is clipped


def test_a_margin_shifts_which_photosites_are_which_colour():
    raw = mosaic()
    raw[photosites(raw, BLUE, origin=(1, 0))] = WHITE  # the blue sites of a mosaic whose visible area starts one row down

    assert clip_share(raw, RGGB, BLUE, WHITE, origin=(1, 0)) == 1.0
    assert clip_share(raw, RGGB, BLUE, WHITE, origin=(0, 0)) == 0.0  # without the margin they would be read as green


def test_a_colour_the_sensor_does_not_have_reads_as_clean():
    assert clip_share(mosaic(), RGGB, set(), WHITE) == 0.0


class _Raw:
    """What `rawpy.imread` hands back, with the mosaic built by the test."""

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


def fake_rawpy(monkeypatch, images):
    """Serve `images`, a dict of file name to mosaic, in place of rawpy."""
    monkeypatch.setitem(sys.modules, "rawpy", types.SimpleNamespace(imread=lambda path: _Raw(images[Path(path).name])))


def frame_files(**mosaics):
    return {f"Roll_Frame012_{letter}.raf": image for letter, image in mosaics.items()}


def test_each_exposure_is_judged_on_its_own_colour(monkeypatch):
    red = mosaic()
    red[photosites(red, RED)] = WHITE  # the red exposure clips in red
    green = mosaic()  # the green exposure is clean
    blue = mosaic()
    blue[photosites(blue, GREEN)] = WHITE  # the blue exposure lights green photosites to the top, which says nothing about blue
    images = frame_files(R=red, G=green, B=blue)
    fake_rawpy(monkeypatch, images)

    found = clipped_channels(images)

    assert found == {"R": 1.0}


@pytest.mark.parametrize(("clipped_sites", "flagged"), [(0, False), (10, False), (11, True)])
def test_a_colour_clips_only_above_a_tenth_of_a_percent_of_the_region(monkeypatch, clipped_sites, flagged):
    raw = mosaic(400, 400)  # the region is 200 x 200, with 100 x 100 = 10000 red photosites
    for i in range(clipped_sites):
        raw[100 + 2 * i, 100] = WHITE  # even row, even column: a red photosite, well inside the region
    images = frame_files(R=raw)
    fake_rawpy(monkeypatch, images)

    assert (clipped_channels(images) != {}) is flagged


def test_a_share_exactly_at_the_fraction_is_not_flagged(monkeypatch):
    monkeypatch.setattr(clipping, "_file_share", lambda path, letter: CLIP_FRACTION)
    assert clipped_channels(["Roll_Frame001_R.raf"]) == {}
    monkeypatch.setattr(clipping, "_file_share", lambda path, letter: CLIP_FRACTION * 1.01)
    assert list(clipped_channels(["Roll_Frame001_R.raf"])) == ["R"]


def test_files_that_are_not_an_exposure_of_the_frame_are_skipped(monkeypatch):
    seen = []
    monkeypatch.setattr(clipping, "_file_share", lambda path, letter: seen.append(path) or 1.0)

    clipped_channels(["Roll_Frame001_IR.raf", "Roll_Frame001.raf", "notes.txt", "Roll_Frame001_G.RAF"])

    assert seen == ["Roll_Frame001_G.RAF"]


def test_a_file_that_cannot_be_read_leaves_the_other_colours_checked(monkeypatch, caplog):
    def share(path, letter):
        if letter == "G":
            raise OSError("truncated file")
        return 0.5

    monkeypatch.setattr(clipping, "_file_share", share)

    found = clipped_channels(["Roll_Frame001_R.raf", "Roll_Frame001_G.raf", "Roll_Frame001_B.raf"])

    assert sorted(found) == ["B", "R"]
    assert "truncated file" in caplog.text


@pytest.mark.parametrize(
    ("name", "letter"),
    [
        ("Roll_Frame012_R.raf", "R"),
        ("/a/b/Roll_Frame012_g.RAF", "G"),
        ("C:\\x\\Roll_Frame012_B.arw", "B"),
        ("Roll_Frame012_IR.raf", None),
        ("Roll_Frame012.raf", None),
    ],
)
def test_the_exposure_comes_from_the_file_name(name, letter):
    assert exposure_letter(name) == letter


def test_the_module_imports_no_qt_or_desktop_code():
    tree = ast.parse(Path(clipping.__file__).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "a relative import hides what the module reaches"
            imported.add(node.module or "")
    banned = {
        name
        for name in imported
        if name.split(".")[0] in {"PyQt5", "PyQt6", "PySide2", "PySide6", "qtpy"} or name.startswith("negpy.desktop")
    }
    assert not banned, banned


def test_the_module_runs_where_qt_cannot_be_imported():
    """What a headless engine does: import the function with every Qt binding blocked, and use it."""
    root = Path(clipping.__file__).resolve().parents[3]
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(root)!r})\n"
        "for name in ('PyQt5', 'PyQt6', 'PySide2', 'PySide6'):\n"
        "    sys.modules[name] = None\n"
        "import numpy as np\n"
        "from negpy.services.capture.clipping import clip_share\n"
        "raw = np.full((64, 80), 65535, dtype=np.uint16)\n"
        "assert clip_share(raw, np.array([[0, 1], [3, 2]], dtype=np.uint8), {0}, 65535) == 1.0\n"
        "assert not [m for m in sys.modules if m.startswith('negpy.desktop')]\n"
    )
    result = subprocess.run([sys.executable, "-I", "-c", code], cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
