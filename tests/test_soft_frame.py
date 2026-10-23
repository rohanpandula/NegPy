"""A frame the roll finds soft is marked on its thumbnail and in the Frame tab, until the user says its focus is fine. The score
is stored once per frame beside its triage mark, and a roll's verdict is rewritten whenever a new score arrives."""

import gc
import math
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PyQt6.QtCore import QRect, QSize, Qt
from PyQt6.QtGui import QColor, QIcon, QImage, QPainter, QPixmap
from PyQt6.QtWidgets import QStyleOptionViewItem, QVBoxLayout, QWidget

from conftest import FakeController
from negpy.desktop.controller import AppController
from negpy.desktop.session import AppState, DesktopSessionManager
from negpy.desktop.view.sidebar.files import _ThumbnailDelegate
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.frame_flags import FrameFlagNote
from negpy.desktop.view.widgets.marks import FRAME_BADGES, draw_soft_badge
from negpy.desktop.workers.render import PreviewLoadTask, PreviewLoadWorker
from negpy.domain.models import WorkspaceConfig
from negpy.features.geometry.logic import map_rect_between_orientations
from negpy.features.rgbscan.models import RgbScanConfig
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.services.rendering.preview_manager import PreviewManager
from negpy.services.rendering.sharpness import SCORE_VERSION

AMBER = QColor(THEME.warn_amber)
V = SCORE_VERSION


def roll_config(roll: str = "R", **geometry) -> WorkspaceConfig:
    base = WorkspaceConfig()
    return replace(base, geometry=replace(base.geometry, **geometry), metadata=replace(base.metadata, capture_roll=roll))


@pytest.fixture
def repo(tmp_path):
    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    return repo


# --- the stored score and verdict --------------------------------------------------------------------------------


def test_a_score_is_stored_once_per_version_of_the_measure(repo):
    assert not repo.has_sharpness("a", V)

    repo.save_sharpness("a", 0.31, V)

    assert repo.has_sharpness("a", V) and not repo.has_sharpness("a", V + 1)
    assert repo.load_sharpness(["a", "b"], V) == {"a": 0.31}, "an unmeasured frame is absent"
    assert repo.load_sharpness(["a"], V + 1) == {}, "a score of another version reads as missing"
    repo.save_sharpness("a", 0.4, V + 1)  # the measure moved: its score replaces the old one
    assert repo.load_sharpness(["a"], V + 1) == {"a": 0.4} and not repo.has_sharpness("a", V)


def test_a_picture_with_nothing_to_judge_is_measured_with_no_score(repo):
    repo.save_sharpness("a", math.nan, V)

    assert repo.has_sharpness("a", V), "so it is not measured again at every open"
    assert repo.load_sharpness(["a"], V) == {"a": None}


def test_a_frame_that_was_never_edited_can_hold_a_score_without_gaining_an_edit(repo):
    repo.save_sharpness("a", 0.3, V)

    assert repo.load_file_settings("a") is None and repo.saved_hashes(["a"]) == set()


def test_the_roll_verdict_marks_and_clears_and_reports_only_what_changed(repo):
    for h, score in zip("abcd", (0.3, 0.3, 0.3, 0.1)):
        repo.save_sharpness(h, score, V)

    assert repo.set_soft(list("abcd"), {"d"}) == ["d"]
    assert repo.soft_hashes(list("abcd")) == {"d"}
    assert repo.set_soft(list("abcd"), {"d"}) == [], "nothing moved, so nothing to repaint"
    assert repo.set_soft(list("abcd"), set()) == ["d"]
    assert repo.soft_hashes(list("abcd")) == set()


def test_a_verdict_leaves_the_frames_outside_its_roll_alone(repo):
    for h in "ab":
        repo.save_sharpness(h, 0.3, V)
    repo.set_soft(["a", "b"], {"a"})

    repo.set_soft(["b"], set())

    assert repo.soft_hashes(["a", "b"]) == {"a"}


def test_a_dismissal_outlasts_every_later_verdict_and_score(repo):
    repo.save_sharpness("a", 0.1, V)
    repo.set_soft(["a"], {"a"})
    repo.dismiss_soft("a")

    assert repo.soft_hashes(["a"]) == set()
    repo.set_soft(["a"], {"a"})
    repo.save_sharpness("a", 0.05, V)  # measured again
    repo.set_soft(["a"], {"a"})
    assert repo.soft_hashes(["a"]) == set(), "the user said the focus is fine"
    repo.dismiss_soft("never measured")  # no row, no harm


def test_a_capture_rolls_frames_are_found_by_the_name_in_their_saved_edits(repo):
    for h, roll in (("a", "Roll1"), ("b", "Roll1"), ("c", "Roll10"), ("d", 'Rôle "A"'), ("e", "")):
        repo.save_file_settings(h, roll_config(roll))
    every = list("abcdef")  # f was never saved

    assert repo.capture_roll_hashes(every, "Roll1") == {"a", "b"}, "not Roll10"
    assert repo.capture_roll_hashes(every, 'Rôle "A"') == {"d"}, "quotes and accents are written as the edit wrote them"
    assert repo.capture_roll_hashes(every, "") == set() and repo.capture_roll_hashes([], "Roll1") == set()


# --- the strip ---------------------------------------------------------------------------------------------------


@pytest.fixture
def session(tmp_path, repo):
    manager = DesktopSessionManager(repo)
    manager.state.uploaded_files = [{"name": f"{h}.tif", "path": str(tmp_path / f"{h}.tif"), "hash": h} for h in ("h1", "h2", "h3")]
    return manager


def test_each_asset_follows_the_verdict_stored_for_it(session):
    files, repo = session.state.uploaded_files, session.repo
    for h in ("h1", "h2", "h3"):
        repo.save_sharpness(h, 0.3, V)
    repo.set_soft(["h1", "h2", "h3"], {"h2"})

    session.files_changed.emit()  # a roll opens
    assert [bool(f.get("soft")) for f in files] == [False, True, False]

    repo.dismiss_soft("h2")
    session.sync_frame_flags(["h2"])  # Focus Is Fine
    assert files[1]["soft"] is False


def test_a_weak_crop_and_a_soft_frame_ride_one_asset_and_only_the_rows_that_moved_repaint(session):
    files, repo = session.state.uploaded_files, session.repo
    repo.save_file_settings("h2", replace(WorkspaceConfig(), geometry=replace(WorkspaceConfig().geometry, crop_uncertain=True)))
    repo.save_sharpness("h2", 0.1, V)
    repo.set_soft(["h2"], {"h2"})
    repainted = []
    session.asset_model.refresh_thumbnails = repainted.append

    session.sync_frame_flags()
    session.sync_frame_flags()

    assert (files[1]["crop_uncertain"], files[1]["soft"]) == (True, True)
    assert len(repainted) == 2 and len(repainted[0]) == 1 and repainted[1] == [], "the second pass found nothing to repaint"


def _paint(delegate, file_info) -> QImage:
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


def _amber_in(image: QImage, x0: int, x1: int, y0: int, y1: int) -> bool:
    return any(image.pixelColor(x, y) == AMBER for x in range(x0, x1) for y in range(y0, y1))


def test_the_strip_marks_a_soft_frame_in_the_top_right_corner_and_a_clean_one_not_at_all(qapp):
    state = SimpleNamespace(is_dirty=False, current_file_path=None, stale_thumbnails=set())
    delegate = _ThumbnailDelegate(state=state)
    area = QRect(0, 0, 66, 46)
    picture = delegate._fit_rect(area, QSize(60, 40).scaled(area.size(), Qt.AspectRatioMode.KeepAspectRatio))
    first = (picture.right() - 20, picture.right(), picture.top(), picture.top() + 20)
    second = (picture.right() - 42, picture.right() - 24, picture.top(), picture.top() + 20)

    soft = _paint(delegate, {"path": "/a.nef", "hash": "h1", "soft": True})
    clean = _paint(delegate, {"path": "/b.nef", "hash": "h2"})
    both = _paint(delegate, {"path": "/c.nef", "hash": "h3", "soft": True, "crop_uncertain": True})

    assert _amber_in(soft, *first) and not _amber_in(soft, *second), "alone, it takes the corner"
    assert not _amber_in(clean, *first)
    assert _amber_in(both, *first) and _amber_in(both, *second), "with a weak crop, the two sit side by side"


def test_the_soft_badge_is_amber_on_a_neutral_chip_and_the_strip_reads_each_flag_from_its_asset(qapp):
    image = QImage(60, 40, QImage.Format.Format_RGB32)
    image.fill(QColor(128, 128, 128))
    painter = QPainter(image)
    draw_soft_badge(painter, QRect(0, 0, 60, 40))
    painter.end()

    assert _amber_in(image, 30, 60, 0, 24)
    assert not _amber_in(image, 0, 60, 24, 40), "the bottom right belongs to the triage badge"
    assert [key for key, _ in FRAME_BADGES] == ["crop_uncertain", "soft", "clipped", "convert_failed"]


# --- the Frame tab -----------------------------------------------------------------------------------------------


def _note(files, selected):
    controller = FakeController()
    controller.state.uploaded_files, controller.state.selected_file_idx = files, selected
    holder = QWidget()  # a widget with no parent that is shown opens as a window
    QVBoxLayout(holder).addWidget(note := FrameFlagNote(controller))
    note.sync()
    return note, controller, holder


def test_the_note_says_so_in_plain_words_while_the_open_frame_is_soft(qapp):
    note, _, _ = _note([{"hash": "a"}, {"hash": "b", "soft": True}], 1)

    assert not note.isHidden() and note.soft_hint.text() == "Softer than the rest of the roll. Check focus."
    assert note.focus_is_fine_btn.text().strip().endswith("Focus Is Fine")


def test_the_note_is_hidden_on_a_frame_that_is_not_soft_and_with_no_frame_open(qapp):
    note, controller, _ = _note([{"hash": "a"}, {"hash": "b", "soft": True}], 0)
    assert note.isHidden()

    controller.state.selected_file_idx = 1
    note.sync()
    assert not note.isHidden()

    controller.state.selected_file_idx = -1
    note.sync()
    assert note.isHidden()


def test_focus_is_fine_asks_the_controller_to_clear_the_mark(qapp):
    note, controller, _ = _note([{"hash": "b", "soft": True}], 0)

    note.focus_is_fine_btn.click()

    controller.focus_is_fine.assert_called_once()


# --- the controller ----------------------------------------------------------------------------------------------


@pytest.fixture
def ctl(tmp_path, repo):
    """A controller over a real repo, with frames h1 to h4 of roll R loaded and h4 open."""
    session = MagicMock(spec=DesktopSessionManager)
    session.state = AppState()
    session.repo = repo
    session.asset_model = MagicMock()
    with (
        patch("negpy.desktop.controller.RenderWorker") as render_worker,
        patch("negpy.desktop.controller.PreviewManager") as preview_manager,
    ):
        render_worker.return_value = MagicMock()
        preview_manager.side_effect = lambda: MagicMock(spec=PreviewManager)
        controller = AppController(session)
    controller.request_render = MagicMock()
    controller.set_status = MagicMock()
    state = session.state
    state.uploaded_files = [{"name": f"{h}.tif", "path": f"/r/{h}.tif", "hash": h} for h in ("h1", "h2", "h3", "h4")]
    state.current_file_hash, state.current_file_path = "h4", "/r/h4.tif"
    state.config = roll_config("R")
    updated = MagicMock()
    controller.config_updated.connect(updated)

    def frames(scores: dict, roll: str = "R") -> None:
        for h, score in scores.items():
            if h != "h4":
                repo.save_file_settings(h, roll_config(roll), file_path=f"/r/{h}.tif")
            repo.save_sharpness(h, score, V)

    yield SimpleNamespace(controller=controller, session=session, state=state, repo=repo, frames=frames, updated=updated)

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
    del controller
    gc.collect()


HASHES = ["h1", "h2", "h3", "h4"]


def test_the_fourth_score_lets_the_roll_flag_its_softest_frame(ctl):
    ctl.frames({"h1": 0.30, "h2": 0.31, "h3": 0.29})

    ctl.controller._on_sharpness_measured("h4", 0.10)

    assert ctl.repo.soft_hashes(HASHES) == {"h4"}
    ctl.session.sync_frame_flags.assert_called_once_with(["h4"])
    ctl.updated.assert_called_once()  # the open frame was flagged, so its note is shown


def test_three_scores_are_not_a_roll_and_flag_nothing(ctl):
    ctl.frames({"h1": 0.30, "h2": 0.31})

    ctl.controller._on_sharpness_measured("h4", 0.01)

    assert ctl.repo.soft_hashes(HASHES) == set() and ctl.repo.has_sharpness("h4", V)
    ctl.session.sync_frame_flags.assert_not_called()


def test_a_frame_of_another_roll_is_not_compared(ctl):
    ctl.frames({"h1": 0.30, "h2": 0.31, "h3": 0.29})
    ctl.repo.save_file_settings("h3", roll_config("another roll"))

    ctl.controller._on_sharpness_measured("h4", 0.01)

    assert ctl.repo.soft_hashes(HASHES) == set(), "three frames of R"


def test_a_frame_with_no_capture_roll_is_scored_and_compared_with_nothing(ctl):
    ctl.state.config = roll_config("")
    ctl.frames({"h1": 0.30, "h2": 0.31, "h3": 0.29})

    ctl.controller._on_sharpness_measured("h4", 0.01)

    assert ctl.repo.has_sharpness("h4", V) and ctl.repo.soft_hashes(HASHES) == set()


def test_a_score_for_a_frame_that_is_not_open_reads_its_roll_from_its_saved_edit(ctl):
    ctl.frames({"h2": 0.30, "h3": 0.31, "h4": 0.29})
    ctl.repo.save_file_settings("h1", roll_config("R"))

    ctl.controller._on_sharpness_measured("h1", 0.08)  # a prefetch scored the neighbour

    assert ctl.repo.soft_hashes(HASHES) == {"h1"}
    ctl.session.sync_frame_flags.assert_called_once_with(["h1"])
    ctl.updated.assert_not_called()  # the open frame did not change


def test_a_sharper_measure_clears_the_mark_and_a_later_score_can_flag_an_earlier_frame(ctl):
    ctl.frames({"h1": 0.30, "h2": 0.31, "h3": 0.29})
    ctl.controller._on_sharpness_measured("h4", 0.10)
    assert ctl.repo.soft_hashes(HASHES) == {"h4"}

    ctl.controller._on_sharpness_measured("h4", 0.30)  # measured again, now in focus

    assert ctl.repo.soft_hashes(HASHES) == set()
    assert ctl.session.sync_frame_flags.call_args.args == (["h4"],)


def test_a_frame_scored_before_its_roll_was_known_joins_the_comparison_when_it_opens(ctl):
    ctl.state.config = roll_config("")  # the open frame has no capture roll yet
    ctl.frames({"h1": 0.30, "h2": 0.31, "h3": 0.29})
    ctl.controller._on_sharpness_measured("h4", 0.10)
    assert ctl.repo.soft_hashes(HASHES) == set()

    ctl.state.config = roll_config("R")  # a capture import names the roll
    ctl.controller._judge_roll("h4")

    assert ctl.repo.soft_hashes(HASHES) == {"h4"}


def test_opening_a_frame_judges_its_roll(ctl):
    ctl.controller._requested_file_path = "/r/h4.tif"
    ctl.controller._judge_roll = MagicMock()

    ctl.controller._on_preview_loaded("/r/h4.tif", object(), (10, 20), "", None, "")

    ctl.controller._judge_roll.assert_called_once_with("h4")


def test_focus_is_fine_removes_the_mark_for_good(ctl):
    ctl.frames({"h1": 0.30, "h2": 0.31, "h3": 0.29})
    ctl.controller._on_sharpness_measured("h4", 0.10)
    ctl.session.sync_frame_flags.reset_mock()
    ctl.updated.reset_mock()

    ctl.controller.focus_is_fine()

    assert ctl.repo.soft_hashes(HASHES) == set()
    ctl.session.sync_frame_flags.assert_called_once_with(["h4"])
    ctl.updated.assert_called_once()
    ctl.controller._on_sharpness_measured("h4", 0.09)
    assert ctl.repo.soft_hashes(HASHES) == set(), "no later score brings it back"


def test_focus_is_fine_with_no_frame_open_does_nothing(ctl):
    ctl.state.current_file_hash = None

    ctl.controller.focus_is_fine()

    ctl.session.sync_frame_flags.assert_not_called()


# --- what a load asks for ---------------------------------------------------------------------------------------


def test_a_load_asks_for_a_score_only_of_a_whole_frame_that_has_none(ctl):
    controller, config = ctl.controller, ctl.state.config

    assert controller._focus_fields("h4", config, None) == {"measure_sharpness": True, "sharpness_rect": None}
    assert controller._focus_fields(None, config, None) == {}, "no hash, nothing to file the score under"
    assert controller._focus_fields("h4", config, (1, 0.5, None, 0.0, "x")) == {}, "a half is not the whole picture"
    ctl.repo.save_sharpness("h4", 0.3, V)
    assert controller._focus_fields("h4", config, None) == {}, "measured once"
    ctl.repo.save_sharpness("h4", 0.3, V - 1 or 0)  # another version of the measure does not count
    assert controller._focus_fields("h5", None, None) == {"measure_sharpness": True, "sharpness_rect": None}, "never edited: no crop"


def test_a_composite_that_is_not_a_triplet_is_not_scored(ctl):
    config = ctl.state.config
    stitched = replace(config, stitch=replace(config.stitch, stitch_enabled=True, stitch_paths=("/b.tif",)))
    bracket = replace(config, hdr=replace(config.hdr, hdr_enabled=True, hdr_paths=("/b.dng",)))
    triplet = replace(config, rgbscan=RgbScanConfig(enabled=True, green_path="/g", blue_path="/b"))

    assert ctl.controller._focus_fields("x", stitched, None) == {} and ctl.controller._focus_fields("x", bracket, None) == {}
    assert ctl.controller._focus_fields("x", triplet, None)["measure_sharpness"] is True


def test_the_crop_is_turned_back_to_the_buffers_own_orientation(ctl):
    crop = (0.1, 0.2, 0.7, 0.9)
    for rotation, flip_h, flip_v in ((1, False, False), (2, True, False), (3, False, True)):
        config = roll_config("R", crop_rect=crop, rotation=rotation, flip_horizontal=flip_h, flip_vertical=flip_v)

        rect = ctl.controller._focus_fields("x", config, None)["sharpness_rect"]

        assert rect == map_rect_between_orientations(crop, (rotation, flip_h, flip_v), (0, False, False))
    assert ctl.controller._focus_fields("x", roll_config("R", crop_rect=crop), None)["sharpness_rect"] == crop


# --- the load worker ---------------------------------------------------------------------------------------------


def sharp_buffer() -> np.ndarray:
    rng = np.random.default_rng(0)
    img = np.clip(0.5 + rng.normal(0, 0.15, (480, 640, 3)), 0.02, 1).astype(np.float32)
    img[100:300, 200:400] *= 0.4
    return img


def worker_with(service) -> tuple[PreviewLoadWorker, list]:
    worker = PreviewLoadWorker(service)
    heard: list = []
    worker.sharpness_measured.connect(lambda file_hash, score: heard.append((file_hash, score)))
    return worker, heard


def foreground(**fields) -> PreviewLoadTask:
    return PreviewLoadTask(
        file_path="/r/a.raf", workspace_color_space="Adobe RGB", use_camera_wb=False, file_hash="ha", use_splash=False, **fields
    )


def test_a_foreground_load_scores_the_buffer_it_left_when_asked(qapp):
    buffer = sharp_buffer()
    service = MagicMock()
    service.load_linear_preview.return_value = (buffer, (480, 640), {})
    worker, heard = worker_with(service)

    worker.process(foreground(measure_sharpness=True))

    assert [h for h, _ in heard] == ["ha"] and math.isfinite(heard[0][1])


def test_a_foreground_load_that_was_not_asked_to_score_does_not(qapp):
    service = MagicMock()
    service.load_linear_preview.return_value = (sharp_buffer(), (480, 640), {})
    worker, heard = worker_with(service)

    worker.process(foreground())
    worker.process(foreground(measure_sharpness=True, full_resolution=True))  # an HQ buffer is not the preview the roll is read at

    assert heard == []


def test_a_triplet_is_scored_on_its_merged_buffer(qapp):
    merged = sharp_buffer()
    service = MagicMock()
    service.load_linear_preview_rgb.return_value = (merged, (480, 640), {})
    worker, heard = worker_with(service)

    worker.process(foreground(measure_sharpness=True, rgbscan=RgbScanConfig(enabled=True, green_path="/g", blue_path="/b")))

    assert [h for h, _ in heard] == ["ha"]


def test_the_crop_in_the_task_is_the_region_that_is_read(qapp):
    buffer = sharp_buffer()
    service = MagicMock()
    service.load_linear_preview.return_value = (buffer, (480, 640), {})
    worker, heard = worker_with(service)
    sharp_part, dull_part = (0.25, 0.1, 0.65, 0.9), (0.7, 0.0, 1.0, 1.0)

    worker.process(foreground(measure_sharpness=True, sharpness_rect=sharp_part))
    worker.process(foreground(measure_sharpness=True, sharpness_rect=dull_part))

    assert heard[0][1] != heard[1][1]


def test_a_neighbour_warmed_in_the_background_is_scored_off_the_cache(qapp):
    service = MagicMock()
    service.prefetch_linear_preview.return_value = True
    service.peek_linear_preview.return_value = (sharp_buffer(), (480, 640), {})
    worker, heard = worker_with(service)

    worker.process(foreground(measure_sharpness=True, for_cache_warm=True))

    assert [h for h, _ in heard] == ["ha"]
    service.peek_linear_preview.assert_called_once()


def test_a_neighbour_that_is_not_in_the_cache_is_not_scored(qapp):
    service = MagicMock()
    service.prefetch_linear_preview.return_value = False  # refused for memory
    service.peek_linear_preview.return_value = None
    worker, heard = worker_with(service)

    worker.process(foreground(measure_sharpness=True, for_cache_warm=True))

    assert heard == []


def test_a_failing_score_does_not_fail_the_load(qapp):
    service = MagicMock()
    service.load_linear_preview.return_value = ("not a buffer", (480, 640), {})
    worker, heard = worker_with(service)
    finished = []
    worker.finished.connect(lambda *args: finished.append(args))

    worker.process(foreground(measure_sharpness=True))

    assert len(finished) == 1 and heard == []
