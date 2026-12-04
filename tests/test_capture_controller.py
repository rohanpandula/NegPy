"""Regression test for the capture→import seam (AppController._on_capture_finished).

A finished capture must set the `rgbscan_mode` global correctly — on for an R/G/B
triplet (so NegPy merges it), off for a single frame — and hand the paths to asset
discovery. This guards that seam against an upstream rename of `rgbscan_mode` /
`request_asset_discovery`: it fails in a fast unit test instead of only showing up
as a gray frame at a real hardware scan.

Calls the capture and load seams against a mock controller (no full AppController /
GPU needed), with an AppState standing in for session hydration.
"""

import os

import pytest
from dataclasses import replace
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock

from negpy.desktop.controller import AppController
from negpy.desktop.session import AppState
from negpy.features.process.models import ProcessMode
from negpy.infrastructure.display.color_spaces import WORKING_COLOR_SPACE


def _run(paths, **req_kw):
    """Invoke _on_capture_finished on a mock controller with a fake capture request."""
    fields = {"white_mode": False, "rgb_mode": True, "white_process_mode": "auto", **req_kw}
    req = SimpleNamespace(**fields)
    controller = MagicMock()
    controller.state = AppState()
    controller._pending_capture_imports = {}
    controller._follow_capture_selection = fields.pop("follow_capture", True)
    controller._last_capture_req = req
    controller._discover_scanned = MethodType(AppController._discover_scanned, controller)
    controller._save_rgb_scan_mode = MethodType(AppController._save_rgb_scan_mode, controller)
    controller._RGB_SCAN_MODE_BY_ROLL_KEY = AppController._RGB_SCAN_MODE_BY_ROLL_KEY
    AppController._on_capture_finished(controller, paths)
    return controller


def _hydrate_and_load(controller, path, process_mode):
    """Model the session selection step, then enter the controller's public load seam."""
    controller.state.config = replace(
        controller.state.config,
        process=replace(controller.state.config.process, process_mode=process_mode),
    )
    controller.state.hq_preview = False
    controller.state.workspace_color_space = WORKING_COLOR_SPACE
    controller.state.current_file_path = path
    controller._prefetch_gen = 0
    controller._file_hash_for_path.return_value = None

    AppController.load_file(controller, path)
    return controller.preview_load_requested.emit.call_args.args[0]


def test_rgb_triplet_enables_merge_and_discovers():
    c = _run(["r.ARW", "g.ARW", "b.ARW"], rgb_mode=True, white_mode=False)
    c.session.repo.save_global_setting.assert_any_call("rgbscan_mode", True)  # triplet → merge ON
    # The capture knows its own triplet, so discovery is handed it rather than asked to
    # re-derive it from the pixels -- which can only ever refuse a frame it should keep.
    c.request_asset_discovery.assert_called_once_with(["r.ARW", "g.ARW", "b.ARW"], restore_triplets={"r.ARW": ["g.ARW", "b.ARW"]})
    assert c._pending_scanned_file == "r.ARW"  # red is primary → auto-selected after discovery


def test_rgb_triplet_import_defaults_to_c41_without_autodetect():
    c = _run(["r.ARW", "g.ARW", "b.ARW"], rgb_mode=True, white_mode=False)

    task = _hydrate_and_load(c, "r.ARW", ProcessMode.E6)

    assert c.state.config.process.process_mode == ProcessMode.C41
    assert task.detect_mode is False


def test_single_capture_rgb_frame_is_an_ordinary_c41_raw():
    c = _run(["frame.ARW"], rgb_mode=True, white_mode=False, single_capture=True)
    c.session.repo.save_global_setting.assert_any_call("rgbscan_mode", False)  # one file → no merge
    c.request_asset_discovery.assert_called_once_with(["frame.ARW"], restore_triplets=None)

    task = _hydrate_and_load(c, "frame.ARW", ProcessMode.E6)

    assert c.state.config.process.process_mode == ProcessMode.C41
    assert task.detect_mode is False


def test_normal_single_scan_leaves_merge_off():
    c = _run(["frame.ARW"], rgb_mode=False)
    c.session.repo.save_global_setting.assert_any_call("rgbscan_mode", False)  # single RAW → no merge
    c.request_asset_discovery.assert_called_once_with(["frame.ARW"], restore_triplets=None)


def test_white_slide_leaves_merge_off():
    c = _run(["slide.ARW"], rgb_mode=True, white_mode=True, white_process_mode="auto")
    c.session.repo.save_global_setting.assert_any_call("rgbscan_mode", False)  # one white exposure → no merge
    c.request_asset_discovery.assert_called_once_with(["slide.ARW"], restore_triplets=None)


def test_explicit_e6_applies_to_import_after_hydration_without_detection():
    c = _run(["slide.ARW"], rgb_mode=True, white_mode=True, white_process_mode=ProcessMode.E6)

    # Capture completion must not mutate whichever asset happened to be open before import.
    assert c.state.config.process.process_mode == ProcessMode.C41

    task = _hydrate_and_load(c, "slide.ARW", ProcessMode.C41)

    assert c.state.config.process.process_mode == ProcessMode.E6
    assert task.detect_mode is False


def test_explicit_bw_applies_to_import_after_hydration_without_detection():
    c = _run(["mono.ARW"], rgb_mode=True, white_mode=True, white_process_mode=ProcessMode.BW)

    assert c.state.config.process.process_mode == ProcessMode.C41

    task = _hydrate_and_load(c, "mono.ARW", ProcessMode.E6)

    assert c.state.config.process.process_mode == ProcessMode.BW
    assert task.detect_mode is False


def test_a_capture_sets_the_frames_decode_for_its_light():
    # A camera under white light wants the as-shot white balance; narrowband light decodes Linear RAW.
    c = _run(["slide.ARW"], rgb_mode=True, white_mode=True, white_process_mode=ProcessMode.E6)
    _hydrate_and_load(c, "slide.ARW", ProcessMode.C41)
    assert c.state.config.process.linear_raw is False

    c = _run(["r.ARW", "g.ARW", "b.ARW"], rgb_mode=True, white_mode=False)
    _hydrate_and_load(c, "r.ARW", ProcessMode.C41)
    assert c.state.config.process.linear_raw is True


def test_a_capture_sets_the_frames_print_stock_by_the_setup_rule():
    # Narrowband light prints on Pakon, white light on neutral, only over a stock the Setup rule itself picks.
    c = _run(["r.ARW", "g.ARW", "b.ARW"], rgb_mode=True, white_mode=False)
    _hydrate_and_load(c, "r.ARW", ProcessMode.C41)
    assert c.state.config.exposure.paper_profile == "pakon"

    c = _run(["neg.ARW"], rgb_mode=True, white_mode=True, white_process_mode=ProcessMode.C41)
    c.state.config = replace(c.state.config, exposure=replace(c.state.config.exposure, paper_profile="pakon"))
    _hydrate_and_load(c, "neg.ARW", ProcessMode.C41)
    assert c.state.config.exposure.paper_profile == "neutral"

    c = _run(["r.ARW", "g.ARW", "b.ARW"], rgb_mode=True, white_mode=False)
    c.state.config = replace(c.state.config, exposure=replace(c.state.config.exposure, paper_profile="ilford_mg"))
    _hydrate_and_load(c, "r.ARW", ProcessMode.C41)
    assert c.state.config.exposure.paper_profile == "ilford_mg"  # a hand-picked stock stays

    c = _run(["slide.ARW"], rgb_mode=True, white_mode=True, white_process_mode=ProcessMode.E6)
    c.state.config = replace(c.state.config, exposure=replace(c.state.config.exposure, paper_profile="pakon"))
    _hydrate_and_load(c, "slide.ARW", ProcessMode.C41)
    assert c.state.config.exposure.paper_profile == "pakon"  # the rule covers color negatives only


def test_a_white_light_color_negative_imports_as_c41():
    c = _run(["neg.ARW"], rgb_mode=True, white_mode=True, white_process_mode=ProcessMode.C41)
    task = _hydrate_and_load(c, "neg.ARW", ProcessMode.E6)
    assert c.state.config.process.process_mode == ProcessMode.C41
    assert task.detect_mode is False


def test_automatic_white_import_requests_detection_without_forcing_mode():
    c = _run(["auto.ARW"], rgb_mode=True, white_mode=True, white_process_mode="auto")

    task = _hydrate_and_load(c, "auto.ARW", ProcessMode.E6)

    assert c.state.config.process.process_mode == ProcessMode.E6
    assert task.detect_mode is True


def test_failed_discovery_discards_capture_intent():
    c = _run(["missing.ARW"], rgb_mode=True, white_mode=True, white_process_mode=ProcessMode.E6)
    c._auto_open_after_discovery = False
    c._replace_after_discovery = False
    c._reselect_after_discovery = None
    c._active_discovery_keys = frozenset({os.path.normcase(os.path.abspath("missing.ARW"))})

    AppController._on_discovery_finished(c, [])

    assert c._pending_capture_imports == {}
    assert c._pending_scanned_file is None


def test_capture_intent_is_scoped_to_captured_primary_path():
    c = _run(["slide.ARW"], rgb_mode=True, white_mode=True, white_process_mode=ProcessMode.E6)

    unrelated_task = _hydrate_and_load(c, "other.ARW", ProcessMode.BW)

    assert c.state.config.process.process_mode == ProcessMode.BW
    assert unrelated_task.detect_mode is False
    assert len(c._pending_capture_imports) == 1

    captured_task = _hydrate_and_load(c, "slide.ARW", ProcessMode.C41)
    assert c.state.config.process.process_mode == ProcessMode.E6
    assert captured_task.detect_mode is False
    assert c._pending_capture_imports == {}


def test_empty_paths_is_a_noop():
    c = _run([])
    c.request_asset_discovery.assert_not_called()  # nothing captured → no discovery


def test_capture_stamps_roll_and_frame_on_import():
    c = _run(
        ["r.ARW", "g.ARW", "b.ARW"],
        rgb_mode=True,
        white_mode=False,
        roll_name="Summer24",
        frame_number=12,
    )
    pending = c._pending_capture_imports[os.path.normcase(os.path.abspath("r.ARW"))]
    assert pending.capture_roll == "Summer24"
    assert pending.capture_frame == 12

    _hydrate_and_load(c, "r.ARW", ProcessMode.E6)

    assert c.state.config.metadata.capture_roll == "Summer24"
    assert c.state.config.metadata.capture_frame == 12


def test_normal_scan_stamps_roll_without_process_override():
    c = _run(["frame.ARW"], rgb_mode=False, roll_name="Roll001", frame_number=3)
    pending = c._pending_capture_imports[os.path.normcase(os.path.abspath("frame.ARW"))]
    assert pending.process_mode is None
    assert pending.capture_roll == "Roll001"
    assert pending.capture_frame == 3

    _hydrate_and_load(c, "frame.ARW", ProcessMode.C41)

    assert c.state.config.process.process_mode == ProcessMode.C41
    assert c.state.config.metadata.capture_roll == "Roll001"
    assert c.state.config.metadata.capture_frame == 3


def test_single_capture_frame_outside_a_roll_takes_the_sensor_profile_itself(monkeypatch):
    import negpy.desktop.controller as controller_module

    unmix = [1.0, -0.1, 0.0, -0.1, 1.0, -0.3, 0.0, -0.3, 1.0]
    monkeypatch.setattr(controller_module.SensorProfiles, "get_matrix", staticmethod(lambda _name: unmix))
    c = _run(["frame.ARW"], rgb_mode=True, white_mode=False, single_capture=True, sensor_profile="Portra")

    _hydrate_and_load(c, "frame.ARW", ProcessMode.C41)

    process = c.state.config.process
    assert (process.sensor_profile, process.sensor_matrix, process.linear_raw) == ("Portra", tuple(unmix), True)


def test_an_infrared_shot_alone_keeps_the_rolls_modes_and_import_settings(tmp_path):
    path = str(tmp_path / "Roll001_Frame001_IR.ARW")

    controller = _run([path], channels=(), infrared=True, as_roll=False)

    controller.request_asset_discovery.assert_called_once_with([path], restore_triplets=None)
    assert not controller.session.repo.save_global_setting.called  # Trichrome Mode untouched
    assert controller._pending_capture_imports == {}


def test_a_re_shot_channel_re_enters_discovery_with_its_siblings_as_one_triplet(tmp_path):
    paths = [str(tmp_path / f"Roll001_Frame001_{letter}.ARW") for letter in ("R", "G", "B")]
    for p in paths:
        open(p, "wb").close()

    controller = _run([paths[1]], channels=("G",), as_roll=False)

    controller.request_asset_discovery.assert_called_once_with(paths, restore_triplets={paths[0]: paths[1:]})
    assert controller._pending_scanned_file == paths[0]


def test_an_infrared_exposure_rides_beside_the_triplet(tmp_path):
    paths = [str(tmp_path / f"Roll001_Frame001_{letter}.ARW") for letter in ("R", "G", "B", "IR")]

    controller = _run(paths, as_roll=False)

    controller.request_asset_discovery.assert_called_once_with(paths, restore_triplets={paths[0]: [paths[1], paths[2]]})
    assert controller._pending_scanned_file == paths[0]
    assert os.path.normcase(os.path.abspath(paths[0])) in controller._pending_capture_imports


def test_dock_stop_bypasses_the_worker_command_queue():
    controller = MagicMock()
    AppController.capture_transport(controller, "stop", "/dev/fake")
    controller.capture_worker.cancel.assert_called_once_with()
    controller.capture_worker.arm.assert_not_called()
    controller.capture_transport_requested.emit.assert_not_called()


def test_dock_capture_arms_its_own_35mm_crop_after_import():
    c = _run(["r.ARW", "g.ARW", "b.ARW"], crop_ratio="3:2")
    c.state.config = replace(
        c.state.config,
        geometry=replace(c.state.config.geometry, autocrop_ratio="4:3", crop_rect=(0.1, 0.1, 0.9, 0.9)),
    )
    _hydrate_and_load(c, "r.ARW", ProcessMode.C41)
    assert c.state.config.geometry.autocrop_ratio == "3:2"
    assert c.state.config.geometry.crop_from_auto
    assert c.state.config.geometry.crop_rect is None


def test_background_capture_keeps_current_selection_and_defers_own_crop():
    c = _run(["r.ARW", "g.ARW", "b.ARW"], follow_capture=False, crop_ratio="3:2")
    assert "_pending_scanned_file" not in c.__dict__
    assert c._pending_capture_imports
    c.apply_auto_crop.assert_not_called()
    c.request_asset_discovery.assert_called_once_with(["r.ARW", "g.ARW", "b.ARW"], restore_triplets={"r.ARW": ["g.ARW", "b.ARW"]})


def test_background_capture_seeds_own_crop_before_thumbnail_without_touching_edit():
    from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG

    c = _run(["r.ARW", "g.ARW", "b.ARW"], follow_capture=False, crop_ratio="3:2", roll_name="Roll", frame_number=7)
    active = c.state.config
    c.session.config_for_asset.return_value = DEFAULT_WORKSPACE_CONFIG
    asset = {"path": "r.ARW", "hash": "new-frame"}
    assert AppController._seed_capture_imports(c, [asset]) == ["new-frame"]
    saved = c.session.repo.save_file_settings.call_args.args[1]
    assert saved.geometry.crop_from_auto and saved.geometry.autocrop_ratio == "3:2"
    assert saved.process.process_mode == ProcessMode.C41
    assert saved.metadata.capture_roll == "Roll" and saved.metadata.capture_frame == 7
    assert c.state.config == active
    assert not c._pending_capture_imports


# ---- a clipped exposure is kept with the frame -------------------------------------------------


def _recording_controller(**state):
    controller = MagicMock()
    controller.state = AppState()
    controller._pending_capture_imports = {}
    controller.session.state.uploaded_files = []
    controller._record_capture_clipping = MethodType(AppController._record_capture_clipping, controller)
    for name, value in state.items():
        setattr(controller.state, name, value)
    return controller


def test_a_frame_still_waiting_for_import_carries_its_clipped_colours_into_its_first_settings():
    c = _run(["r.ARW", "g.ARW", "b.ARW"], rgb_mode=True, roll_name="Summer24", frame_number=12)
    c._record_capture_clipping = MethodType(AppController._record_capture_clipping, c)

    AppController._on_capture_clipping(c, ["r.ARW", "g.ARW", "b.ARW"], 12, {"B": 0.5, "R": 0.02})

    assert c._pending_capture_imports[os.path.normcase(os.path.abspath("r.ARW"))].clipped == "RB"
    c.capture_clipping.emit.assert_called_once_with(["r.ARW", "g.ARW", "b.ARW"], 12, {"B": 0.5, "R": 0.02})
    _hydrate_and_load(c, "r.ARW", ProcessMode.E6)
    assert c.state.config.metadata.capture_clipped == "RB"
    assert c.state.config.metadata.capture_frame == 12  # the roll and frame stamps are still there beside it


def test_a_frame_already_in_the_library_has_the_colours_saved_with_its_settings():
    from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG

    c = _recording_controller(current_file_hash="another-frame")
    c.session.state.uploaded_files = [{"path": os.path.abspath("Roll_Frame012_R.raf"), "hash": "h12"}]
    c.session.repo.load_file_settings.return_value = DEFAULT_WORKSPACE_CONFIG

    AppController._on_capture_clipping(c, ["Roll_Frame012_G.raf"], 12, {"G": 0.01})  # the green exposure reports; the frame is its red file

    hash_, saved = c.session.repo.save_file_settings.call_args.args
    assert hash_ == "h12" and saved.metadata.capture_clipped == "G"
    assert c.session.repo.save_file_settings.call_args.kwargs == {"file_path": os.path.abspath("Roll_Frame012_R.raf")}
    c.session.update_config.assert_not_called()


def test_the_open_frame_takes_the_colours_through_the_session_without_an_undo_step():
    c = _recording_controller(current_file_hash="h12", config=replace(AppState().config))
    c.session.state.uploaded_files = [{"path": os.path.abspath("Roll_Frame012_R.raf"), "hash": "h12"}]

    AppController._on_capture_clipping(c, ["Roll_Frame012_R.raf", "Roll_Frame012_G.raf"], 12, {"R": 0.3})

    updated = c.session.update_config.call_args.args[0]
    assert updated.metadata.capture_clipped == "R"
    assert c.session.update_config.call_args.kwargs == {"persist": True, "render": False, "record_history": False}
    c.session.repo.save_file_settings.assert_not_called()  # update_config saves it, so the open frame cannot overwrite it later


def test_a_frame_the_library_does_not_know_keeps_no_record():
    c = _recording_controller()

    AppController._on_capture_clipping(c, ["Roll_Frame012_R.raf"], 12, {"R": 0.3})

    c.capture_clipping.emit.assert_called_once()  # the panel still hears of it
    c.session.repo.save_file_settings.assert_not_called()
    c.session.update_config.assert_not_called()


def test_a_report_with_no_clipped_colour_records_nothing():
    c = _recording_controller()

    AppController._on_capture_clipping(c, ["Roll_Frame012_R.raf"], 12, {})

    c.session.repo.save_file_settings.assert_not_called()


@pytest.mark.parametrize(
    "req_kw,mode",
    [({"blend_capture": True}, "blend"), ({"single_capture": True}, "single"), ({}, None)],
)
def test_a_blend_or_single_capture_records_its_mode_for_the_film_strip(monkeypatch, req_kw, mode):
    import negpy.desktop.controller as controller_module

    recorded = []
    monkeypatch.setattr(controller_module, "record_capture_mode", lambda _repo, path, m: recorded.append((path, m)))
    paths = ["frame.ARW"] if mode else ["r.ARW", "g.ARW", "b.ARW"]
    _run(paths, rgb_mode=True, white_mode=False, **req_kw)
    assert recorded == ([("frame.ARW", mode)] if mode else [])
