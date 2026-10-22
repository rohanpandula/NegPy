"""A flagged crop shows an amber badge on the strip and light table thumbnail, and a hint with Looks Right
in the Crop section. The badge follows the flag saved in each frame's edit."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import QRect, QSize, Qt
from PyQt6.QtGui import QColor, QIcon, QImage, QPainter, QPixmap
from PyQt6.QtWidgets import QStyleOptionViewItem

from negpy.desktop.session import AppState, DesktopSessionManager
from negpy.desktop.view.sidebar.autocrop import AutocropSidebar
from negpy.desktop.view.sidebar.files import _ThumbnailDelegate
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.marks import draw_crop_badge
from negpy.domain.models import WorkspaceConfig
from negpy.infrastructure.storage.repository import StorageRepository

AMBER = QColor(THEME.warn_amber)


def _flagged(config: WorkspaceConfig, source=None) -> WorkspaceConfig:
    return replace(config, geometry=replace(config.geometry, crop_uncertain=True, crop_source_frame=source))


def _colors(image: QImage, x0: int, x1: int, y0: int, y1: int) -> list[QColor]:
    return [image.pixelColor(x, y) for x in range(x0, x1) for y in range(y0, y1)]


def test_the_crop_badge_is_amber_on_a_neutral_chip_at_the_top_right(qapp):
    image = QImage(60, 40, QImage.Format.Format_RGB32)
    image.fill(QColor(128, 128, 128))
    painter = QPainter(image)
    draw_crop_badge(painter, QRect(0, 0, 60, 40))
    painter.end()

    assert AMBER in _colors(image, 30, 60, 0, 24)
    assert AMBER not in _colors(image, 0, 60, 24, 40), "the bottom right belongs to the triage badge"


def _paint(delegate: _ThumbnailDelegate, file_info: dict) -> QImage:
    thumb = QPixmap(60, 40)
    thumb.fill(QColor(120, 120, 120))
    index = MagicMock()
    index.data.side_effect = lambda role: file_info if role == Qt.ItemDataRole.UserRole else QIcon(thumb)
    option = QStyleOptionViewItem()
    option.rect = QRect(0, 0, 66, 46)
    target = QPixmap(66, 46)
    target.fill(QColor(0, 0, 0))
    painter = QPainter(target)
    delegate.paint(painter, option, index)
    painter.end()
    return target.toImage()


def test_the_strip_marks_only_a_flagged_frame(qapp):
    state = SimpleNamespace(is_dirty=False, current_file_path=None, stale_thumbnails=set())
    delegate = _ThumbnailDelegate(state=state)
    area = QRect(0, 0, 66, 46)
    picture = delegate._fit_rect(area, QSize(60, 40).scaled(area.size(), Qt.AspectRatioMode.KeepAspectRatio))

    flagged = _paint(delegate, {"path": "/a.nef", "hash": "h1", "crop_uncertain": True})
    clean = _paint(delegate, {"path": "/b.nef", "hash": "h2"})

    corner = (picture.right() - 20, picture.right(), picture.top(), picture.top() + 20)
    assert AMBER in _colors(flagged, *corner)
    assert AMBER not in _colors(clean, *corner)


def _sidebar():
    controller = MagicMock()
    controller.state = AppState()
    return AutocropSidebar(controller), controller


def test_the_hint_names_the_frame_the_crop_came_from(qapp):
    sidebar, controller = _sidebar()
    controller.state.config = _flagged(controller.state.config, source=3)

    sidebar.sync_ui()

    assert not sidebar.crop_hint.isHidden() and not sidebar.looks_right_btn.isHidden()
    assert sidebar.crop_hint.text() == "Edges unclear here, so this crop came from frame 3. Check it."


def test_the_hint_says_loose_when_no_frame_lent_the_crop(qapp):
    sidebar, controller = _sidebar()
    controller.state.config = _flagged(controller.state.config)

    sidebar.sync_ui()

    assert sidebar.crop_hint.text() == "Edges unclear here, so the crop is loose. Check it."


def test_the_hint_says_the_crop_follows_the_roll_when_the_roll_placed_it(qapp):
    sidebar, controller = _sidebar()
    flagged = _flagged(controller.state.config)
    controller.state.config = replace(flagged, geometry=replace(flagged.geometry, crop_from_roll=True))

    sidebar.sync_ui()

    assert not sidebar.crop_hint.isHidden()
    assert sidebar.crop_hint.text() == "This frame did not match the rest of the roll, so its crop follows the roll. Check it."


def test_a_crop_the_roll_placed_without_a_flag_shows_no_hint(qapp):
    sidebar, controller = _sidebar()
    config = controller.state.config
    controller.state.config = replace(config, geometry=replace(config.geometry, crop_from_roll=True))

    sidebar.sync_ui()

    assert sidebar.crop_hint.isHidden() and sidebar.looks_right_btn.isHidden()


def test_the_hint_and_looks_right_show_only_on_a_flagged_crop(qapp):
    sidebar, controller = _sidebar()
    assert sidebar.crop_hint.isHidden() and sidebar.looks_right_btn.isHidden()

    controller.state.config = _flagged(controller.state.config)
    sidebar.sync_ui()
    assert not sidebar.looks_right_btn.isHidden()

    controller.state.config = WorkspaceConfig()
    sidebar.sync_ui()
    assert sidebar.crop_hint.isHidden() and sidebar.looks_right_btn.isHidden()


def test_looks_right_asks_the_controller_to_clear_the_flag(qapp):
    sidebar, controller = _sidebar()

    sidebar.looks_right_btn.click()

    controller.crop_looks_right.assert_called_once()


@pytest.fixture
def session(tmp_path):
    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    manager = DesktopSessionManager(repo)
    manager.state.uploaded_files = [{"name": f"{h}.tif", "path": str(tmp_path / f"{h}.tif"), "hash": h} for h in ("h1", "h2", "h3")]
    return manager


def test_the_repo_names_the_frames_whose_saved_edit_is_flagged(session):
    repo = session.repo
    repo.save_file_settings("h1", _flagged(WorkspaceConfig(), source=2))
    repo.save_file_settings("h2", WorkspaceConfig())

    assert repo.crop_uncertain_hashes(["h1", "h2", "h3"]) == {"h1"}
    assert repo.crop_uncertain_hashes([]) == set()


def test_each_asset_follows_the_flag_saved_in_its_edit(session):
    files = session.state.uploaded_files
    session.repo.save_file_settings("h2", _flagged(WorkspaceConfig()))

    session.files_changed.emit()  # a roll opens
    assert [bool(f.get("crop_uncertain")) for f in files] == [False, True, False]

    session.repo.save_file_settings("h2", WorkspaceConfig())
    session.frames_edited_offscreen.emit(["h2"])  # Crop All Frames saved it clear
    assert files[1]["crop_uncertain"] is False

    session.select_file(2)  # h3 opens
    session.update_config(_flagged(session.state.config), persist=True)  # the freeze flags it
    assert [bool(f.get("crop_uncertain")) for f in files] == [False, False, True]
