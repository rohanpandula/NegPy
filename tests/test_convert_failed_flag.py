"""A frame that Keep could not convert carries a flag like a weak crop or a soft frame: a mark on its thumbnail, a note in the Frame
tab with the reason, Try Again and Dismiss, and a place in Needs You beside the clip flag. A later success clears it."""

import gc
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from PyQt6.QtCore import QRect, QSize, Qt
from PyQt6.QtGui import QColor, QIcon, QImage, QPainter, QPixmap
from PyQt6.QtWidgets import QStyleOptionViewItem, QVBoxLayout, QWidget

from conftest import FakeController
from negpy.desktop.controller import AppController
from negpy.desktop.session import DesktopSessionManager, flagged_count, needs_a_look
from negpy.desktop.view.sidebar.files import FileBrowser, _ThumbnailDelegate
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.frame_flags import FrameFlagNote
from negpy.desktop.workers.frame_merge import FrameMergeResult
from negpy.domain.models import WorkspaceConfig
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.services.rendering.preview_manager import PreviewManager
from negpy.services.rendering.sharpness import SCORE_VERSION

AMBER = QColor(THEME.warn_amber)
NAMES = [f"Roll_Frame{i:03d}_R.raf" for i in range(1, 7)]


def clipped_edit(letters: str) -> WorkspaceConfig:
    base = WorkspaceConfig()
    return replace(base, metadata=replace(base.metadata, capture_clipped=letters))


@pytest.fixture
def repo(tmp_path):
    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    return repo


@pytest.fixture
def session(tmp_path, repo):
    manager = DesktopSessionManager(repo)
    manager.state.uploaded_files = [{"name": n, "path": str(tmp_path / n), "hash": f"h{i}"} for i, n in enumerate(NAMES, 1)]
    manager.asset_model.refresh()
    return manager


def shown(session) -> list[str]:
    """The names the strip lists, in its order."""
    model = session.asset_model
    return [session.state.uploaded_files[model.display_to_actual(row)]["name"] for row in range(model.rowCount())]


# --- what is stored -----------------------------------------------------------------------------------------------


def test_a_failure_is_stored_with_its_reason_until_it_is_cleared_and_a_second_one_replaces_it(repo):
    repo.save_convert_failure("h2", "export folder is read-only")
    repo.save_convert_failure("h3", "disk full")
    repo.save_convert_failure("h2", "no space left")

    assert repo.convert_failures(["h1", "h2", "h3"]) == {"h2": "no space left", "h3": "disk full"}

    repo.clear_convert_failure("h2")
    repo.clear_convert_failure("never failed")
    assert repo.convert_failures(["h1", "h2", "h3"]) == {"h3": "disk full"} and repo.convert_failures([]) == {}


def test_a_failure_is_not_an_edit(repo):
    repo.save_convert_failure("h2", "disk full")

    assert repo.load_file_settings("h2") is None and repo.saved_hashes(["h2"]) == set(), "a frame never edited can hold it"


# --- the strip ----------------------------------------------------------------------------------------------------


def test_each_asset_follows_the_failure_stored_for_it(session, repo):
    files = session.state.uploaded_files
    repo.save_convert_failure("h3", "export folder is read-only")
    heard = []
    session.frame_flags_changed.connect(lambda: heard.append(1))

    session.files_changed.emit()  # a roll opens

    assert files[2]["convert_failed"] == "export folder is read-only" and not files[0].get("convert_failed")
    assert len(heard) == 1 and flagged_count(files) == 1

    repo.clear_convert_failure("h3")  # Dismiss, or a later success
    session.sync_frame_flags(["h3"])
    assert files[2]["convert_failed"] is False and len(heard) == 2 and flagged_count(files) == 0
    session.sync_frame_flags()
    assert len(heard) == 2, "nothing moved"


def test_a_new_failure_of_the_same_frame_changes_the_reason_the_note_reads(session, repo):
    files = session.state.uploaded_files
    repo.save_convert_failure("h2", "disk full")
    session.sync_frame_flags()

    repo.save_convert_failure("h2", "export folder is read-only")
    session.sync_frame_flags(["h2"])

    assert files[1]["convert_failed"] == "export folder is read-only"


def test_a_frame_clipped_and_soft_and_failed_carries_each_flag_on_one_asset(session, repo):
    files = session.state.uploaded_files
    repo.save_file_settings("h2", clipped_edit("G"))
    repo.save_convert_failure("h2", "disk full")
    repo.save_sharpness("h2", 0.1, SCORE_VERSION)
    repo.set_soft(["h2"], {"h2"})

    session.sync_frame_flags()

    assert (files[1]["clipped"], files[1]["convert_failed"], files[1]["soft"]) == ("G", "disk full", True)
    assert needs_a_look(files[1]) and not needs_a_look(files[0])


# --- the thumbnail ------------------------------------------------------------------------------------------------


def _paint(delegate, file_info, width=126) -> QImage:
    thumb = QPixmap(width - 6, 40)
    thumb.fill(QColor(120, 120, 120))
    index = MagicMock()
    index.data.side_effect = lambda role: file_info if role == Qt.ItemDataRole.UserRole else QIcon(thumb)
    option = QStyleOptionViewItem()
    option.rect = QRect(0, 0, width, 46)
    target = QPixmap(width, 46)
    target.fill(QColor(0, 0, 0))
    painter = QPainter(target)
    delegate.paint(painter, option, index)
    painter.end()
    return target.toImage()


def _amber_in(image: QImage, x0: int, x1: int, y0: int, y1: int) -> bool:
    return any(image.pixelColor(x, y) == AMBER for x in range(x0, x1) for y in range(y0, y1))


def test_a_failed_conversion_takes_the_next_free_slot_from_the_top_right_corner(qapp):
    delegate = _ThumbnailDelegate(state=SimpleNamespace(is_dirty=False, current_file_path=None, stale_thumbnails=set()))
    right = delegate._fit_rect(QRect(0, 0, 126, 46), QSize(120, 40).scaled(QSize(126, 46), Qt.AspectRatioMode.KeepAspectRatio)).right()

    def slot(image: QImage, i: int) -> bool:
        return _amber_in(image, right - 20 - 21 * i, right - 6 - 21 * i, 0, 20)

    alone = _paint(delegate, {"path": "/a.raf", "hash": "h1", "convert_failed": "disk full"})
    after_clip = _paint(delegate, {"path": "/b.raf", "hash": "h2", "clipped": "R", "convert_failed": "disk full"})
    all_four = _paint(
        delegate, {"path": "/c.raf", "hash": "h3", "crop_uncertain": True, "soft": True, "clipped": "RB", "convert_failed": "disk full"}
    )
    clean = _paint(delegate, {"path": "/d.raf", "hash": "h4", "convert_failed": False})

    assert slot(alone, 0) and not slot(alone, 1), "alone, it takes the corner"
    assert slot(after_clip, 0) and slot(after_clip, 1) and not slot(after_clip, 2)
    assert all(slot(all_four, i) for i in range(4)) and not slot(all_four, 4)
    assert not slot(clean, 0)


# --- the Frame tab ------------------------------------------------------------------------------------------------


def _note(files, selected):
    controller = FakeController()
    controller.state.uploaded_files, controller.state.selected_file_idx = files, selected
    holder = QWidget()  # a widget with no parent that is shown opens as a window
    QVBoxLayout(holder).addWidget(note := FrameFlagNote(controller))
    note.sync()
    return note, controller, holder


def test_the_note_gives_the_reason_a_conversion_failed_with_two_actions(qapp):
    note, _, _ = _note([{"hash": "b", "convert_failed": "export folder is read-only"}], 0)

    assert not note.isHidden() and not note.failed_row.isHidden()
    assert note.failed_hint.text() == "Conversion failed: export folder is read-only. The RAW files stay."
    assert note.try_again_btn.text().strip().endswith("Try Again") and note.dismiss_btn.text().strip().endswith("Dismiss")


def test_each_flag_shows_its_own_row_and_the_note_hides_with_none(qapp):
    note, controller, _ = _note(
        [{"hash": "a"}, {"hash": "b", "clipped": "R"}, {"hash": "c", "soft": True, "convert_failed": "disk full"}], 0
    )
    rows = (note.soft_row, note.clipped_row, note.failed_row)
    assert note.isHidden()

    controller.state.selected_file_idx = 1
    note.sync()
    assert [row.isHidden() for row in rows] == [True, False, True] and not note.isHidden()

    controller.state.selected_file_idx = 2
    note.sync()
    assert [row.isHidden() for row in rows] == [False, True, False]

    controller.state.selected_file_idx = -1
    note.sync()
    assert note.isHidden()


def test_try_again_and_dismiss_ask_the_controller(qapp):
    note, controller, _ = _note([{"hash": "b", "convert_failed": "disk full"}], 0)

    note.try_again_btn.click()
    controller.retry_conversion.assert_called_once()
    controller.dismiss_conversion.assert_not_called()
    note.dismiss_btn.click()
    controller.dismiss_conversion.assert_called_once()


# --- the controller, the strip and Needs You ----------------------------------------------------------------------


@pytest.fixture
def app(qapp, tmp_path, repo, session):
    """A real controller, Film Strip and Frame-tab note over a real session of six frames that carry no flag yet."""
    with (
        patch("negpy.desktop.controller.RenderWorker") as render_worker,
        patch("negpy.desktop.controller.PreviewManager") as preview_manager,
    ):
        render_worker.return_value = MagicMock()
        preview_manager.side_effect = lambda: MagicMock(spec=PreviewManager)
        controller = AppController(session)
    controller.request_render = MagicMock()
    controller.set_status = MagicMock()
    browser = FileBrowser(controller)
    browser.resize(900, 400)
    browser.show()
    holder = QWidget()
    QVBoxLayout(holder).addWidget(note := FrameFlagNote(controller))
    qapp.processEvents()

    def clip(n: int, letters: str) -> None:
        repo.save_file_settings(f"h{n}", clipped_edit(letters), file_path=str(tmp_path / NAMES[n - 1]))
        session.sync_frame_flags([f"h{n}"])

    def fail(n: int, reason: str = "disk full") -> None:
        repo.save_convert_failure(f"h{n}", reason)
        session.sync_frame_flags([f"h{n}"])

    yield SimpleNamespace(
        controller=controller, session=session, browser=browser, note=note, state=session.state, repo=repo, clip=clip, fail=fail
    )

    for thread in (
        controller.render_thread,
        controller.export_thread,
        controller.thumb_thread,
        controller.norm_thread,
        controller.discovery_thread,
        controller.preview_load_thread,
        controller.prefetch_load_thread,
        controller.scan_thread,
    ):
        if thread is not None and thread.isRunning():
            thread.quit()
            thread.wait()
    del controller, browser, note, holder
    gc.collect()


def test_both_flags_join_needs_you_and_its_count_with_no_other_change(app):
    app.clip(2, "RB")
    app.fail(4)
    app.repo.save_sharpness("h5", 0.1, SCORE_VERSION)
    app.repo.set_soft(["h5"], {"h5"})
    app.session.sync_frame_flags()
    browser, model = app.browser, app.session.asset_model

    assert browser.review_btn.text() == "3 frames need a look"
    model.set_sheet_filter("needs_you")
    assert shown(app.session) == [NAMES[1], NAMES[3], NAMES[4]]
    model.set_sheet_filter("all")
    app.session.select_file(0)
    seen = []
    for _ in range(3):
        app.session.step_flagged(1)
        seen.append(app.state.selected_file_idx)
    assert seen == [1, 3, 4]


def test_the_count_follows_a_clip_and_a_failure_the_moment_each_is_cleared(app):
    app.clip(2, "R")
    app.fail(3)
    app.session.select_file(0)
    assert app.browser.review_btn.text() == "2 frames need a look"

    app.repo.dismiss_clipping("h2")
    app.session.sync_frame_flags(["h2"])
    assert app.browser.review_btn.text() == "1 frame needs a look"

    app.repo.clear_convert_failure("h3")
    app.session.sync_frame_flags(["h3"])
    assert app.browser.review_btn.isHidden()


def test_dismissing_a_failed_conversion_clears_it_for_good_and_opens_the_next_frame_that_needs_a_look(app, repo):
    app.fail(2, "export folder is read-only")
    app.clip(4, "G")
    app.session.select_file(1)
    assert app.note.failed_hint.text() == "Conversion failed: export folder is read-only. The RAW files stay."

    app.controller.dismiss_conversion()

    assert app.state.uploaded_files[1]["convert_failed"] is False and repo.convert_failures(["h2"]) == {}
    assert app.state.selected_file_idx == 3 and app.browser.review_btn.text() == "1 frame needs a look"
    app.session.files_changed.emit()  # the next read of the database
    assert not app.state.uploaded_files[1].get("convert_failed")


def test_a_frame_that_still_carries_a_clip_stays_open_after_its_failure_is_dismissed(app):
    app.fail(3)
    app.clip(3, "R")
    app.fail(5)
    app.session.select_file(2)

    app.controller.dismiss_conversion()

    assert app.state.selected_file_idx == 2 and app.note.failed_row.isHidden() and not app.note.clipped_row.isHidden()
    assert app.browser.review_btn.text() == "2 frames need a look"


def test_with_no_frame_open_dismiss_does_nothing(app):
    app.fail(2)
    app.state.current_file_hash = None

    app.controller.dismiss_conversion()

    assert app.state.uploaded_files[1]["convert_failed"] == "disk full"


def test_the_note_follows_a_flag_that_moves_with_no_edit_while_its_frame_is_open(app):
    app.session.select_file(2)
    assert app.note.isHidden()

    app.fail(3, "disk full")  # Keep reports while the frame is open
    assert not app.note.isHidden() and app.note.failed_hint.text() == "Conversion failed: disk full. The RAW files stay."

    app.repo.clear_convert_failure("h3")  # the retry worked
    app.session.sync_frame_flags(["h3"])
    assert app.note.isHidden()


# --- what Keep reports --------------------------------------------------------------------------------------------


def _keep_result(asset, **kw) -> FrameMergeResult:
    return FrameMergeResult(asset, "", kind="rgb", **kw)


def test_a_conversion_that_failed_flags_its_frame_with_the_reason_and_a_later_success_clears_it(app):
    controller = app.controller
    controller._keep_mode = "tiff_jpeg"
    controller._active_batch = "autocrop"  # a swap waits for the Film Strip to be free, so this test stops short of it
    asset = app.state.uploaded_files[1]

    controller._on_keep_finished([_keep_result(dict(asset), error="export folder is read-only")], False)

    assert asset["convert_failed"] == "export folder is read-only" and needs_a_look(asset)
    assert app.browser.review_btn.text() == "1 frame needs a look"

    controller._on_keep_finished([_keep_result(dict(asset), error="disk full.\n")], False)
    assert asset["convert_failed"] == "disk full", "a second failure replaces the reason, and the note adds its own full stop"

    done = FrameMergeResult(dict(asset), "/x/Roll_Frame002_R_RGB.tif", kind="rgb", new_hash="t2")
    controller._on_keep_finished([done], False)
    assert asset["convert_failed"] is False and not needs_a_look(asset) and app.repo.convert_failures(["h2"]) == {}
    assert app.browser.review_btn.isHidden()
