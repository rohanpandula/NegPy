"""Keep and Size on the Scan tab: the menus, what they offer, and the settings they keep."""

import os
from unittest.mock import MagicMock

import pytest

from negpy.desktop.view.sidebar.scanlight import ScanlightSidebar
from negpy.infrastructure.capture.settings import KeepMode
from tests.conftest import FakeRepo

GFX = 11648 * 8736  # a 102 MP body

# --- the menus on the Scan tab ----------------------------------------------------------------------------------------


def _sidebar(repo=None):
    ctrl = MagicMock()
    ctrl.session.repo = repo if repo is not None else FakeRepo()
    w = ScanlightSidebar(ctrl)
    w._exposure_chosen = True  # these tests are not about metering
    return w


def _pick(combo, data):
    combo.setCurrentIndex(combo.findData(data))
    combo.activated.emit(combo.currentIndex())


def test_the_menus_list_the_agreed_choices():
    w = _sidebar()
    assert [w.keep_combo.itemText(i) for i in range(w.keep_combo.count())] == [
        "RAW files",
        "TIFF negative",
        "TIFF negative + JPEG",
        "JPEG only",
    ]
    assert [w.size_combo.itemText(i) for i in range(w.size_combo.count())] == ["Full", "50 MP", "25 MP", "12 MP"]
    assert w.keep_combo.currentData() == "raw"


def test_size_is_disabled_while_keep_is_raw_files():
    w = _sidebar()
    assert w.keep_combo.isEnabled() and not w.size_combo.isEnabled()
    _pick(w.keep_combo, "tiff")
    assert w.size_combo.isEnabled()
    _pick(w.keep_combo, "raw")
    assert not w.size_combo.isEnabled()


def test_size_offers_only_sizes_below_the_camera_and_follows_what_a_frame_tells():
    w = _sidebar()
    w._on_keep_source(12_000_000)
    assert [w.size_combo.itemText(i) for i in range(w.size_combo.count())] == ["Full"]
    w._on_keep_source(GFX)
    assert w.size_combo.count() == 4
    w._on_keep_source(45_000_000)
    assert [w.size_combo.itemData(i) for i in range(w.size_combo.count())] == [0, 25, 12]


def test_a_saved_size_the_camera_cannot_reach_goes_back_to_full():
    w = _sidebar()
    _pick(w.keep_combo, "tiff")
    _pick(w.size_combo, 50)
    assert w._settings.size_mp == 50
    w._on_keep_source(24_000_000)
    assert w._settings.size_mp == 0 and w.size_combo.currentData() == 0
    w.controller.set_keep.assert_called_with("tiff", 0)


def test_jpeg_only_shows_a_warning_and_the_other_choices_do_not():
    w = _sidebar()
    assert w.keep_hint.isHidden()
    _pick(w.keep_combo, "jpeg")
    assert not w.keep_hint.isHidden() and "cannot be edited again" in w.keep_hint.text()
    _pick(w.keep_combo, "tiff_jpeg")
    assert w.keep_hint.isHidden()


def test_a_scan_that_is_not_a_trichrome_triplet_greys_both_menus_and_says_why():
    w = _sidebar()
    _pick(w.keep_combo, "tiff")
    w._set_rgb_mode(False)
    assert not w.keep_combo.isEnabled() and not w.size_combo.isEnabled()
    assert "Trichrome" in w.keep_hint.text() and not w.keep_hint.isHidden()


def test_the_choices_persist_and_reach_the_controller():
    repo = FakeRepo()
    w = _sidebar(repo)
    _pick(w.keep_combo, "tiff_jpeg")
    _pick(w.size_combo, 25)
    w.controller.set_keep.assert_called_with("tiff_jpeg", 25)

    again = _sidebar(repo)
    assert again._settings.keep is KeepMode.TIFF_JPEG and again._settings.size_mp == 25
    assert again.keep_combo.currentData() == "tiff_jpeg" and again.size_combo.currentData() == 25
    again.controller.set_keep.assert_called_with("tiff_jpeg", 25)


@pytest.mark.parametrize(("keep", "second"), [("jpeg", 2), ("raw", 1)])
def test_jpeg_only_goes_on_numbering_frames_after_the_folder_loses_them(tmp_path, keep, second):
    """The folder counts the frames, and JPEG only trashes the RAW files it counts by."""
    w = _sidebar()
    w.output.folder_edit.setText(str(tmp_path))
    _pick(w.keep_combo, keep)
    w._start_capture(retake=False)
    first = w.controller.start_capture.call_args[0][0]
    assert first.frame_number == 1
    w._on_finished([os.path.join(first.output_folder, f"{first.roll_name}_Frame001_{c}.ARW") for c in "RGB"])

    w._start_capture(retake=False)

    assert w.controller.start_capture.call_args[0][0].frame_number == second


def test_the_queue_count_shows_while_frames_wait_and_hides_when_done():
    w = _sidebar()
    assert w.keep_queue_label.isHidden()
    w._on_keep_pending(3)
    assert not w.keep_queue_label.isHidden() and "3" in w.keep_queue_label.text()
    w._on_keep_pending(0)
    assert w.keep_queue_label.isHidden()
