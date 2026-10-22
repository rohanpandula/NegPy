"""A weak auto crop is flagged, and a captured frame borrows the crop of the nearest confident frame
of its roll. The flag clears when the crop changes, and never travels to another frame."""

import gc
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from negpy.desktop.controller import AppController, _autocrop_fingerprint
from negpy.desktop.session import AppState, DesktopSessionManager, ToolMode
from negpy.desktop.settings_catalog import CROP_FIELDS, GEOMETRY_FIELDS, all_rows, apply_selected_fields
from negpy.desktop.sticky import sticky_snapshot
from negpy.desktop.workers.render import BatchAutoCropResult
from negpy.domain.models import WorkspaceConfig
from negpy.features.geometry.logic import autocrop_detection_key, crop_donor
from negpy.features.geometry.models import CROP_UNFLAGGED, AutocropMode, with_auto_crop
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.services.rendering.image_processor import ArmedCrop
from negpy.services.rendering.preview_manager import PreviewManager

LOOSE = (0.01, 0.0, 1.0, 1.0)  # what the threshold fallback leaves: nearly the whole frame
RECT_1 = (0.12, 0.10, 0.88, 0.90)
RECT_2 = (0.13, 0.10, 0.89, 0.90)
FLAG = {"crop_uncertain", "crop_source_frame"}


def _frame(number, rect=None, roll="R", uncertain=False, **geometry) -> WorkspaceConfig:
    """A captured frame with Auto Crop on: armed when `rect` is None, else resolved under its own settings."""
    base = WorkspaceConfig()
    fields = {"crop_from_auto": True, "crop_rect": rect, "crop_uncertain": uncertain, **geometry}
    geo = replace(base.geometry, **fields)
    if rect is not None:
        geo = replace(geo, crop_detect_key=autocrop_detection_key(geo))
    return replace(base, geometry=geo, metadata=replace(base.metadata, capture_roll=roll, capture_frame=number))


def _flags(config: WorkspaceConfig) -> tuple:
    return config.geometry.crop_uncertain, config.geometry.crop_source_frame


@pytest.fixture
def ctl(tmp_path):
    """A controller over a real repo. Frames h1 to h3 are saved; h4 is open. update_config stores state.config
    and, when persisted, the open frame's edit, as the session does."""
    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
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

    def update_config(cfg, persist=False, **_kwargs):
        state.config = cfg
        if persist and state.current_file_hash:
            repo.save_file_settings(state.current_file_hash, cfg, file_path=f"/r/{state.current_file_hash}.tif")

    session.update_config.side_effect = update_config
    session.config_for_asset.side_effect = lambda asset: repo.load_file_settings(asset["hash"]) or WorkspaceConfig()
    state.uploaded_files = [{"name": f"{h}.tif", "path": f"/r/{h}.tif", "hash": h} for h in ("h1", "h2", "h3", "h4")]
    state.current_file_hash, state.current_file_path = "h4", "/r/h4.tif"
    state.config = _frame(4)

    def save(file_hash: str, config: WorkspaceConfig) -> None:
        repo.save_file_settings(file_hash, config, file_path=f"/r/{file_hash}.tif")

    yield SimpleNamespace(controller=controller, session=session, state=state, repo=repo, save=save)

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


def _freeze(ctl, rect, weak) -> None:
    key = autocrop_detection_key(ctl.state.config.geometry)
    ctl.controller._freeze_resolved_auto_crop({"autocrop_resolved": ArmedCrop(rect, key, None, False, weak)})


# --- Borrow, fallback and flag on the freeze path ------------------------------------------


def test_a_weak_crop_borrows_the_rect_of_the_nearest_earlier_confident_frame(ctl):
    ctl.save("h1", _frame(1, RECT_1))
    ctl.save("h2", _frame(2, RECT_2))
    ctl.save("h3", _frame(3, RECT_1, uncertain=True))  # flagged: not confident

    with patch("negpy.desktop.controller.QTimer.singleShot") as later:
        _freeze(ctl, LOOSE, weak=True)

    geometry = ctl.state.config.geometry
    assert geometry.crop_rect == RECT_2
    assert _flags(ctl.state.config) == (True, 2)
    assert geometry.crop_detect_key == autocrop_detection_key(geometry)
    assert ctl.repo.load_file_settings("h4").geometry == geometry
    # The borrowed rect is not what the render painted: it renders again, after that render's thumbnail pass.
    delay, render_again = later.call_args.args
    assert delay == 0
    render_again()
    ctl.controller.request_render.assert_called_once_with()
    assert ctl.controller._thumb_config is None


def test_with_no_confident_frame_yet_the_loose_crop_stays_and_is_flagged(ctl):
    with patch("negpy.desktop.controller.QTimer.singleShot") as later:
        _freeze(ctl, LOOSE, weak=True)

    assert ctl.state.config.geometry.crop_rect == LOOSE
    assert _flags(ctl.state.config) == (True, None)
    assert ctl.repo.load_file_settings("h4").geometry.crop_uncertain is True
    later.assert_not_called()  # what was painted is what was stored


@pytest.mark.parametrize(
    "donor",
    [
        _frame(1, RECT_1, autocrop_ratio="4:3"),
        _frame(1, RECT_1, rotation=1),
        _frame(1, RECT_1, flip_horizontal=True),
        _frame(1, RECT_1, flip_vertical=True),
        _frame(1, RECT_1, autocrop_mode=AutocropMode.FILM),
        _frame(1, RECT_1, autocrop_rebate_trim=0.5),
        _frame(1, RECT_1, roll="Other"),
        _frame(1, RECT_1, uncertain=True),
        _frame(1, None),  # armed, not yet resolved
        _frame(1, RECT_1, crop_from_auto=False),  # drawn by hand
        replace(_frame(1, RECT_1), geometry=replace(_frame(1, RECT_1).geometry, crop_detect_key="stale")),
    ],
    ids=["ratio", "rotation", "flip-h", "flip-v", "mode", "trim", "roll", "flagged", "armed", "manual", "stale-key"],
)
def test_a_frame_that_does_not_match_or_is_not_confident_lends_nothing(ctl, donor):
    ctl.save("h1", donor)

    _freeze(ctl, LOOSE, weak=True)

    assert ctl.state.config.geometry.crop_rect == LOOSE
    assert _flags(ctl.state.config) == (True, None)


def test_a_frame_outside_a_capture_roll_borrows_nothing(ctl):
    ctl.save("h1", _frame(1, RECT_1))
    ctl.state.config = _frame(4, roll="")

    _freeze(ctl, LOOSE, weak=True)

    assert ctl.state.config.geometry.crop_rect == LOOSE
    assert _flags(ctl.state.config) == (True, None)


def test_a_strong_crop_is_stored_as_found_and_clears_the_flag(ctl):
    ctl.save("h1", _frame(1, RECT_1))
    ctl.state.config = _frame(4, uncertain=True)

    with patch("negpy.desktop.controller.QTimer.singleShot") as later:
        _freeze(ctl, RECT_2, weak=False)

    assert ctl.state.config.geometry.crop_rect == RECT_2
    assert _flags(ctl.state.config) == (False, None)
    later.assert_not_called()


def test_the_nearest_earlier_frame_wins_then_the_nearest_later_one():
    one, two, three = _frame(1, RECT_1), _frame(2, RECT_2), _frame(3, RECT_1)

    assert crop_donor(_frame(4), [one, three, two]) is three
    assert crop_donor(_frame(3), [one, two]) is two
    assert crop_donor(_frame(1), [three, two]) is two  # none earlier: the nearest later
    assert crop_donor(_frame(None), [one, two]) is two  # an unnumbered frame is the newest
    assert crop_donor(_frame(4), []) is None


# --- The flag clears when the crop changes -------------------------------------------------


def _flagged(ctl, source=2) -> None:
    geometry = replace(ctl.state.config.geometry, crop_rect=RECT_2, crop_uncertain=True, crop_source_frame=source)
    ctl.state.config = replace(ctl.state.config, geometry=replace(geometry, crop_detect_key=autocrop_detection_key(geometry)))


def test_drawing_a_crop_clears_the_flag(ctl):
    _flagged(ctl)
    ctl.state.active_tool = ToolMode.CROP_MANUAL

    ctl.controller.handle_crop_rect_changed(0.2, 0.2, 0.8, 0.8, persist=True)

    assert ctl.state.config.geometry.crop_rect == (0.2, 0.2, 0.8, 0.8)
    assert _flags(ctl.state.config) == (False, None)
    assert _flags(ctl.repo.load_file_settings("h4")) == (False, None)


def test_moving_crop_offset_clears_the_flag_but_a_settled_value_does_not(ctl):
    _flagged(ctl)

    ctl.controller.set_crop_settings(autocrop_offset=0)  # the value it already has
    assert _flags(ctl.state.config) == (True, 2)

    ctl.controller.set_crop_settings(persist=False, autocrop_offset=6)  # a slider tick
    assert _flags(ctl.state.config) == (False, None)
    assert ctl.state.config.geometry.crop_rect == RECT_2  # the offset moves the crop; nothing re-detects


def test_a_detection_setting_leaves_the_verdict_to_the_re_detect(ctl):
    _flagged(ctl)

    ctl.controller.set_crop_settings(autocrop_mode=AutocropMode.FILM)

    assert _flags(ctl.state.config) == (True, 2)


def test_running_auto_crop_again_clears_the_flag_and_only_a_weak_result_sets_it_again(ctl):
    _flagged(ctl)

    ctl.controller.apply_auto_crop()

    assert ctl.state.config.geometry.crop_rect is None
    assert _flags(ctl.state.config) == (False, None)
    _freeze(ctl, RECT_1, weak=False)
    assert _flags(ctl.state.config) == (False, None)
    ctl.controller.apply_auto_crop()
    _freeze(ctl, LOOSE, weak=True)
    assert _flags(ctl.state.config) == (True, None)


def test_with_auto_crop_off_or_on_drops_the_flag():
    flagged = _frame(4, RECT_2, uncertain=True)

    for on in (True, False):
        assert _flags(with_auto_crop(flagged, on)) == (False, None)


def test_looks_right_clears_the_flag_without_a_render(ctl):
    _flagged(ctl)
    before = ctl.state.config

    ctl.controller.crop_looks_right()

    assert ctl.state.config.geometry == replace(before.geometry, **CROP_UNFLAGGED)
    assert _flags(ctl.repo.load_file_settings("h4")) == (False, None)
    assert ctl.session.update_config.call_args.kwargs["render"] is False
    ctl.controller.request_render.assert_not_called()


def test_looks_right_leaves_an_unflagged_frame_alone(ctl):
    ctl.controller.crop_looks_right()

    ctl.session.update_config.assert_not_called()


# --- Crop All Frames sets or clears the flag with each result ------------------------------


def _finish(ctl, **results) -> None:
    """Crop All Frames ends with one BatchAutoCropResult per frame: {hash: uncertain}."""
    controller = ctl.controller
    token = controller._begin_batch("autocrop", "Auto-cropping all frames", True)
    controller._autocrop_batch_token = token
    controller._autocrop_dispatched = len(results)
    controller._autocrop_preflight_skipped = 0
    controller._autocrop_started_auto = {}
    done = []
    for file_hash, uncertain in results.items():
        asset = next(a for a in ctl.state.uploaded_files if a["hash"] == file_hash)
        config = ctl.session.config_for_asset(asset)
        fingerprint = _autocrop_fingerprint(config, ctl.state.workspace_color_space)
        done.append(BatchAutoCropResult(asset, fingerprint, RECT_1, 0.0, 0.5, False, uncertain=uncertain))
    controller._on_batch_autocrop_finished(done)


def test_crop_all_frames_flags_a_template_placed_crop_and_clears_a_clear_one(ctl):
    ctl.save("h1", _frame(1, LOOSE, uncertain=True))
    ctl.save("h2", _frame(2, RECT_2))

    _finish(ctl, h1=False, h2=True)

    assert _flags(ctl.repo.load_file_settings("h1")) == (False, None)
    assert _flags(ctl.repo.load_file_settings("h2")) == (True, None)
    assert ctl.repo.load_file_settings("h2").geometry.crop_rect == RECT_1


# --- The flag stays on its frame -----------------------------------------------------------


def test_the_flag_is_in_no_copy_sync_or_sticky_list():
    flagged = _frame(4, RECT_2, uncertain=True)
    flagged = replace(flagged, geometry=replace(flagged.geometry, crop_source_frame=2))

    assert not FLAG & {f for row in all_rows() for f in row.fields}
    assert not FLAG & set(CROP_FIELDS) and not FLAG & set(GEOMETRY_FIELDS)
    assert not FLAG & set(sticky_snapshot(flagged))
    pasted = apply_selected_fields(flagged, _frame(5), all_rows())
    assert _flags(pasted) == (False, None)
