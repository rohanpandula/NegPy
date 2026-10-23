"""A frame whose exposures clipped at capture carries a flag like a weak crop or a soft frame: a mark on its thumbnail, a note in the
Frame tab with the colors and Looks Right, and a place in Needs You. Looks Right passes it for good and the edit keeps the colors."""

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
from negpy.desktop.view.widgets.frame_flags import FrameFlagNote, clipped_note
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


def test_the_colors_a_frame_clipped_are_read_from_its_saved_edit_and_a_clean_frame_reads_none(repo):
    repo.save_file_settings("h2", clipped_edit("RB"))
    repo.save_file_settings("h3", clipped_edit("G"))
    repo.save_file_settings("h4", clipped_edit(""))
    every = ["h1", "h2", "h3", "h4", "h5"]  # h1 was never saved

    assert repo.clipped_letters(every) == {"h2": "RB", "h3": "G"}
    assert repo.clipped_letters(["h3"]) == {"h3": "G"} and repo.clipped_letters([]) == {}


def test_passing_the_clipping_drops_the_flag_and_keeps_the_colors_in_the_edit(repo):
    repo.save_file_settings("h2", clipped_edit("RB"))

    repo.dismiss_clipping("h2")
    repo.dismiss_clipping("h2")  # a second click is no harm

    assert repo.clipped_letters(["h2"]) == {}
    assert repo.load_file_settings("h2").metadata.capture_clipped == "RB"


def test_passing_the_clipping_is_not_an_edit(repo):
    repo.dismiss_clipping("h2")

    assert repo.load_file_settings("h2") is None and repo.saved_hashes(["h2"]) == set(), "a frame never edited can hold it"


def test_a_frame_that_became_a_tiff_stays_passed_only_if_it_was(repo):
    repo.save_file_settings("tiff1", clipped_edit("R"))
    repo.save_file_settings("tiff2", clipped_edit("R"))
    repo.dismiss_clipping("raw1")

    repo.carry_clip_dismissal("raw1", "tiff1")
    repo.carry_clip_dismissal("raw2", "tiff2")

    assert repo.clipped_letters(["tiff1", "tiff2"]) == {"tiff2": "R"}


# --- the strip ----------------------------------------------------------------------------------------------------


def test_each_asset_follows_the_colors_stored_for_it(session, repo):
    files = session.state.uploaded_files
    repo.save_file_settings("h2", clipped_edit("RB"))
    heard = []
    session.frame_flags_changed.connect(lambda: heard.append(1))

    session.files_changed.emit()  # a roll opens

    assert files[1]["clipped"] == "RB" and not files[0].get("clipped")
    assert len(heard) == 1 and flagged_count(files) == 1

    repo.dismiss_clipping("h2")  # Looks Right
    session.sync_frame_flags(["h2"])
    assert files[1]["clipped"] is False and len(heard) == 2 and flagged_count(files) == 0
    session.sync_frame_flags()
    assert len(heard) == 2, "nothing moved"


def test_a_clip_and_a_soft_frame_ride_one_asset(session, repo):
    files = session.state.uploaded_files
    repo.save_file_settings("h2", clipped_edit("G"))
    repo.save_sharpness("h2", 0.1, SCORE_VERSION)
    repo.set_soft(["h2"], {"h2"})

    session.sync_frame_flags()

    assert (files[1]["clipped"], files[1]["soft"]) == ("G", True)
    assert needs_a_look(files[1]) and not needs_a_look(files[0])


def test_a_clip_that_changes_changes_what_the_note_reads(session, repo):
    files = session.state.uploaded_files
    repo.save_file_settings("h2", clipped_edit("R"))
    session.sync_frame_flags()

    repo.save_file_settings("h2", clipped_edit("RB"))
    session.sync_frame_flags(["h2"])

    assert files[1]["clipped"] == "RB"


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


def test_a_clip_takes_the_next_free_slot_from_the_top_right_corner(qapp):
    delegate = _ThumbnailDelegate(state=SimpleNamespace(is_dirty=False, current_file_path=None, stale_thumbnails=set()))
    right = delegate._fit_rect(QRect(0, 0, 126, 46), QSize(120, 40).scaled(QSize(126, 46), Qt.AspectRatioMode.KeepAspectRatio)).right()

    def slot(image: QImage, i: int) -> bool:
        return _amber_in(image, right - 20 - 21 * i, right - 6 - 21 * i, 0, 20)

    alone = _paint(delegate, {"path": "/a.raf", "hash": "h1", "clipped": "R"})
    after_soft = _paint(delegate, {"path": "/b.raf", "hash": "h2", "soft": True, "clipped": "R"})
    after_both = _paint(delegate, {"path": "/c.raf", "hash": "h3", "crop_uncertain": True, "soft": True, "clipped": "RB"})
    clean = _paint(delegate, {"path": "/d.raf", "hash": "h4", "clipped": False})

    assert slot(alone, 0) and not slot(alone, 1), "alone, a clip takes the corner"
    assert slot(after_soft, 0) and slot(after_soft, 1), "the clip sits next to the soft mark, not on it"
    assert all(slot(after_both, i) for i in range(3)) and not slot(after_both, 3)
    assert not slot(clean, 0)


# --- the Frame tab ------------------------------------------------------------------------------------------------


def _note(files, selected):
    controller = FakeController()
    controller.state.uploaded_files, controller.state.selected_file_idx = files, selected
    holder = QWidget()  # a widget with no parent that is shown opens as a window
    QVBoxLayout(holder).addWidget(note := FrameFlagNote(controller))
    note.sync()
    return note, controller, holder


@pytest.mark.parametrize(
    ("letters", "words"),
    [
        ("R", "Clipped: red."),
        ("G", "Clipped: green."),
        ("RB", "Clipped: red, blue."),
        ("GB", "Clipped: green, blue."),
        ("RGB", "Clipped: red, green, blue."),
    ],
)
def test_the_note_names_the_colors_that_clipped_in_the_order_red_green_blue(qapp, letters, words):
    assert clipped_note(letters) == words
    note, _, _ = _note([{"hash": "a"}, {"hash": "b", "clipped": letters}], 1)

    assert not note.isHidden() and not note.clipped_row.isHidden() and note.clipped_hint.text() == words
    assert note.looks_right_btn.text().strip().endswith("Looks Right")


def test_the_clip_row_shows_with_the_clip_alone_and_the_note_hides_with_no_flag(qapp):
    note, controller, _ = _note([{"hash": "a"}, {"hash": "b", "clipped": "R"}, {"hash": "c", "soft": True}], 0)
    assert note.isHidden()

    controller.state.selected_file_idx = 1
    note.sync()
    assert not note.isHidden() and not note.clipped_row.isHidden() and note.soft_row.isHidden()

    controller.state.selected_file_idx = 2
    note.sync()
    assert not note.soft_row.isHidden() and note.clipped_row.isHidden()

    controller.state.selected_file_idx = -1
    note.sync()
    assert note.isHidden()


def test_looks_right_asks_the_controller(qapp):
    note, controller, _ = _note([{"hash": "b", "clipped": "R"}], 0)

    note.looks_right_btn.click()

    controller.clipping_looks_right.assert_called_once()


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
        """Store the colors that clipped on frame *n* the way a capture does, and let the strip read them."""
        repo.save_file_settings(f"h{n}", clipped_edit(letters), file_path=str(tmp_path / NAMES[n - 1]))
        session.sync_frame_flags([f"h{n}"])

    def soften(n: int) -> None:
        repo.save_sharpness(f"h{n}", 0.1, SCORE_VERSION)
        repo.set_soft([f"h{n}"], {f"h{n}"})
        session.sync_frame_flags([f"h{n}"])

    yield SimpleNamespace(
        controller=controller, session=session, browser=browser, note=note, state=session.state, repo=repo, clip=clip, soften=soften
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


def test_a_clipped_frame_joins_needs_you_and_its_count_with_no_other_change(app):
    app.clip(2, "RB")
    app.soften(5)
    browser, model = app.browser, app.session.asset_model

    assert browser.review_btn.text() == "2 frames need a look"
    model.set_sheet_filter("needs_you")
    assert shown(app.session) == [NAMES[1], NAMES[4]]
    model.set_sheet_filter("all")
    app.session.select_file(0)
    seen = []
    for _ in range(2):
        app.session.step_flagged(1)
        seen.append(app.state.selected_file_idx)
    assert seen == [1, 4]


def test_the_count_follows_a_clip_the_moment_it_is_cleared(app):
    app.clip(2, "R")
    app.clip(3, "G")
    app.session.select_file(0)
    assert app.browser.review_btn.text() == "2 frames need a look"

    app.repo.dismiss_clipping("h2")
    app.session.sync_frame_flags(["h2"])
    assert app.browser.review_btn.text() == "1 frame needs a look"

    app.repo.dismiss_clipping("h3")
    app.session.sync_frame_flags(["h3"])
    assert app.browser.review_btn.isHidden()


def test_looks_right_clears_the_clip_for_good_keeps_the_colors_and_opens_the_next_frame_that_needs_a_look(app, repo, tmp_path):
    app.clip(2, "RB")
    app.clip(5, "B")
    app.session.select_file(1)
    assert app.state.config.metadata.capture_clipped == "RB"
    assert not app.note.isHidden() and app.note.clipped_hint.text() == "Clipped: red, blue."

    app.controller.clipping_looks_right()

    assert app.state.uploaded_files[1]["clipped"] is False
    assert app.state.selected_file_idx == 4 and app.browser.review_btn.text() == "1 frame needs a look"
    assert repo.load_file_settings("h2").metadata.capture_clipped == "RB", "which colors clipped is not lost"

    reopened = DesktopSessionManager(repo)  # the next launch reads the same database
    reopened.state.uploaded_files = [{"name": n, "path": str(tmp_path / n), "hash": f"h{i}"} for i, n in enumerate(NAMES, 1)]
    reopened.sync_frame_flags()
    assert [f.get("clipped") for f in reopened.state.uploaded_files] == [None, None, None, None, "B", None], (
        "only the frame passed is clear"
    )


def test_looks_right_leaves_the_pixels_alone_so_nothing_renders(app):
    app.clip(2, "R")
    app.session.select_file(1)
    app.controller.request_render.reset_mock()

    app.controller.clipping_looks_right()

    app.controller.request_render.assert_not_called()


def test_the_last_flag_cleared_says_nothing_needs_you(app):
    app.clip(2, "R")
    app.session.select_file(1)

    app.controller.clipping_looks_right()

    assert app.state.selected_file_idx == 1 and app.browser.review_btn.isHidden()
    app.controller.set_status.assert_called_once_with("Nothing needs you.", 2500)


def test_a_frame_that_still_carries_another_flag_stays_open(app):
    app.clip(3, "R")
    app.soften(3)
    app.clip(5, "B")
    app.session.select_file(2)

    app.controller.clipping_looks_right()

    assert app.state.selected_file_idx == 2 and app.note.clipped_row.isHidden() and not app.note.soft_row.isHidden()
    assert app.browser.review_btn.text() == "2 frames need a look"


def test_with_no_frame_open_looks_right_does_nothing(app):
    app.clip(2, "R")
    app.state.current_file_hash = None

    app.controller.clipping_looks_right()

    assert app.state.uploaded_files[1]["clipped"] == "R"


# --- a clip arrives for a frame in the library --------------------------------------------------------------------


def test_a_clip_found_for_a_frame_that_is_not_open_reaches_its_thumbnail(app, tmp_path):
    heard = []
    app.session.frame_flags_changed.connect(lambda: heard.append(1))
    app.session.select_file(0)

    app.controller._record_capture_clipping(str(tmp_path / "Roll_Frame003_G.raf"), "GB")  # the green exposure reports

    assert app.state.uploaded_files[2]["clipped"] == "GB" and heard
    assert app.browser.review_btn.text() == "1 frame needs a look"


def test_a_clip_found_for_the_open_frame_shows_its_note_with_no_edit_of_the_users(app, tmp_path):
    app.session.select_file(2)
    assert app.note.isHidden()

    app.controller._record_capture_clipping(str(tmp_path / "Roll_Frame003_R.raf"), "R")

    assert app.state.uploaded_files[2]["clipped"] == "R"
    assert not app.note.isHidden() and app.note.clipped_hint.text() == "Clipped: red."
