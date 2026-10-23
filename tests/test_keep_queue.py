"""Keep and Size in the controller: what a capture queues, that the queue never holds up scanning, and how a frame is swapped in."""

import gc
import os
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import negpy.desktop.controller as controller_module
from negpy.desktop.controller import AppController
from negpy.desktop.session import AppState, DesktopSessionManager
from negpy.desktop.workers.capture_worker import CaptureRequest
from negpy.desktop.workers.frame_merge import FrameMergeResult
from negpy.services.export.scan_keep import source_stamps
from negpy.domain.models import ExportFormat, WorkspaceConfig
from negpy.features.geometry.logic import autocrop_detection_key, crop_donor, roll_crop_for
from negpy.features.process.models import ProcessMode
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.services.rendering.preview_manager import PreviewManager


class _Harness:
    """A real controller over a mocked session, with the discovery and Keep workers replaced by recorders."""

    def __init__(self, folder, monkeypatch):
        self.folder = folder
        self.session = MagicMock(spec=DesktopSessionManager)
        self.session.state = AppState()
        self.session.repo = MagicMock()
        self.session.asset_model = MagicMock()
        self.session.config_for_asset.return_value = self.session.state.config
        self.session.add_files.side_effect = lambda _paths, validated_info=None: self.state.uploaded_files.extend(validated_info or [])
        with (
            patch("negpy.desktop.controller.RenderWorker") as render_worker,
            patch("negpy.desktop.controller.PreviewManager") as preview_manager,
        ):
            render_worker.return_value = MagicMock()
            preview_manager.side_effect = lambda: MagicMock(spec=PreviewManager)
            self.controller = AppController(self.session)
        c = self.controller
        c.asset_discovery_requested.disconnect(c.discovery_worker.process)
        self.discoveries: list = []
        c.asset_discovery_requested.connect(self.discoveries.append)
        c.keep_requested.disconnect(c.keep_worker.run)
        self.tasks: list = []
        c.keep_requested.connect(self.tasks.extend)
        self.statuses: list = []
        c.status_message_requested.connect(lambda text, _ms, kind: self.statuses.append((text, kind)))
        c.generate_missing_thumbnails = MagicMock()
        c.refresh_thumbnails_for = MagicMock()
        self.trashed: list = []
        monkeypatch.setattr("negpy.desktop.controller.move_to_trash", lambda path: self.trashed.append(path) or "")
        monkeypatch.setattr(controller_module, "_KEEP_SETTLE_S", 0.0)
        self.frames = 0

    @property
    def state(self):
        return self.session.state

    def close(self):
        self.controller.keep_worker.cancel()
        for thread in (
            self.controller.render_thread,
            self.controller.export_thread,
            self.controller.thumb_thread,
            self.controller.norm_thread,
            self.controller.discovery_thread,
            self.controller.preview_load_thread,
            self.controller.prefetch_load_thread,
            self.controller.scan_thread,
        ):
            if thread is not None and thread.isRunning():
                thread.quit()
                thread.wait()
        del self.controller
        gc.collect()

    def capture(self, rgb=True):
        """A finished capture: three exposures on disk (or one), handed to the controller."""
        self.frames += 1
        letters = "RGB" if rgb else "R"
        paths = [str(self.folder / f"Roll001_Frame{self.frames:03d}_{c}.ARW") for c in letters]
        for path in paths:
            open(path, "wb").close()
        self.controller._last_capture_req = CaptureRequest(
            "Roll001", self.frames, str(self.folder), (116, 205, 70), crop_ratio="3:2", rgb_mode=rgb
        )
        self.controller._on_capture_finished(paths)
        return paths

    def asset(self, paths):
        red, green, blue = (paths + [None, None])[:3]
        asset = {"name": os.path.basename(red), "path": red, "hash": f"h{self.frames}"}
        return {**asset, "green_path": green, "blue_path": blue} if green else asset

    def import_frame(self, paths):
        """The discovery that follows the capture has finished: the frame is in the Film Strip."""
        asset = self.asset(paths)
        self.controller._on_discovery_finished([asset])
        return asset

    def scan(self):
        paths = self.capture()
        return paths, self.import_frame(paths)

    def result(self, asset, tiff=True, jpeg=True, **kw):
        sources = [asset["path"], asset["green_path"], asset["blue_path"]]
        out = str(self.folder / (os.path.splitext(os.path.basename(asset["path"]))[0] + "_RGB.tif")) if tiff else ""
        jpeg_path = str(self.folder / "export" / (os.path.basename(asset["path"]) + ".jpg")) if jpeg else ""
        for path in (out, jpeg_path):
            if path:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                open(path, "wb").close()
        return FrameMergeResult(
            asset,
            out,
            kind="rgb",
            new_hash="new" if tiff else "",
            jpeg_path=jpeg_path,
            pixels=100_000_000,
            stamps=source_stamps(sources),
            **kw,
        )


@pytest.fixture
def keep(tmp_path, monkeypatch):
    harness = _Harness(tmp_path, monkeypatch)
    yield harness
    harness.close()


# --- what a capture queues ---------------------------------------------------------------------------------------------


def test_raw_files_queues_nothing(keep):
    keep.controller.set_keep("raw", 0)
    keep.scan()
    assert keep.tasks == []
    assert keep.controller._keep_queue == [] and keep.controller._keep_expected == []


@pytest.mark.parametrize(
    ("mode", "tiff", "jpeg"),
    [("tiff", True, False), ("tiff_jpeg", True, True), ("jpeg", False, True)],
)
def test_each_keep_choice_queues_the_right_work(keep, mode, tiff, jpeg):
    keep.controller.set_keep(mode, 25)
    paths, asset = keep.scan()

    assert len(keep.tasks) == 1
    task = keep.tasks[0]
    assert task.asset["path"] == paths[0] and task.kind == "rgb" and task.megapixels == 25
    assert task.out_path.endswith("Roll001_Frame001_R_RGB.tif") is tiff
    assert (task.out_path == "") is (not tiff)
    assert (task.jpeg is not None) is jpeg
    if jpeg:
        assert task.jpeg.file_info["green_path"] == paths[1]
        assert task.jpeg.params.rgbscan.enabled, "the JPEG renders the triplet with its current edit"


def test_the_jpeg_follows_the_export_tabs_settings(keep):
    export = replace(keep.state.config.export, jpeg_quality=77, export_fmt=ExportFormat.TIFF)
    keep.state.config = replace(keep.state.config, export=export)
    keep.controller.set_keep("jpeg", 0)
    keep.scan()
    settings = keep.tasks[0].jpeg.export_settings
    assert settings.jpeg_quality == 77 and settings.output_mode == export.output_mode and settings.output_subfolder == "export"


def test_a_frame_is_queued_only_once_it_is_in_the_film_strip(keep):
    keep.controller.set_keep("tiff", 0)
    paths = keep.capture()
    assert keep.tasks == [], "the capture has finished but its import has not"
    assert keep.controller._keep_expected

    keep.import_frame(paths)
    assert len(keep.tasks) == 1 and keep.controller._keep_expected == []


def test_a_capture_the_import_left_out_is_let_go(keep):
    keep.controller.set_keep("tiff", 0)
    keep.capture()
    keep.controller._on_discovery_finished([])
    assert keep.tasks == [] and keep.controller._keep_expected == []


def test_a_capture_that_a_folder_import_left_out_is_let_go(keep):
    keep.controller.set_keep("tiff", 0)
    keep.capture()
    keep.controller._queue_kept_frames(frozenset({controller_module._capture_import_key(str(keep.folder))}))
    assert keep.tasks == [] and keep.controller._keep_expected == []


@pytest.mark.parametrize("mode", ["tiff", "jpeg"])
def test_a_scan_that_is_not_a_triplet_queues_nothing(keep, mode):
    keep.controller.set_keep(mode, 0)
    paths = keep.capture(rgb=False)
    keep.import_frame(paths)
    assert keep.tasks == [] and keep.controller._keep_expected == []


def test_a_jpeg_waits_for_the_captures_auto_crop_and_a_tiff_does_not(keep, monkeypatch):
    monkeypatch.setattr(controller_module, "_KEEP_SETTLE_S", 6.0)
    timers: list = []
    monkeypatch.setattr(controller_module, "QTimer", SimpleNamespace(singleShot=lambda ms, fn: timers.append((ms, fn))))

    keep.controller.set_keep("tiff", 0)
    keep.scan()
    assert len(keep.tasks) == 1, "no JPEG, no wait"

    keep.controller._keep_busy = False  # that frame is done
    keep.controller.set_keep("tiff_jpeg", 0)
    keep.scan()
    assert len(keep.tasks) == 1 and timers and timers[-1][0] >= 5000
    path, since = keep.controller._keep_queue[0]
    keep.controller._keep_queue[0] = (path, since - 10)
    keep.controller._pump_keep()
    assert len(keep.tasks) == 2


def test_a_frame_that_cannot_merge_keeps_its_exposures_and_says_why(keep):
    keep.controller.set_keep("tiff", 0)
    paths = keep.capture()
    os.remove(paths[2])
    keep.import_frame(paths)
    assert keep.tasks == []
    assert any("The RAW files stay." in text and kind == "warning" for text, kind in keep.statuses)

    keep.scan()
    assert len(keep.tasks) == 1, "the next frame is not held up"


def test_a_slide_is_left_alone_because_a_tiff_cannot_carry_its_camera_matrix(keep):
    slide = replace(keep.state.config, process=replace(keep.state.config.process, process_mode=ProcessMode.E6))
    keep.session.config_for_asset.return_value = slide
    keep.controller.set_keep("tiff", 0)
    keep.scan()
    assert keep.tasks == []


# --- the queue stays out of the way of scanning -----------------------------------------------------------------------


def test_the_queue_never_holds_the_batch_lane_or_the_next_captures_import(keep):
    keep.controller.set_keep("tiff", 0)
    first, _asset = keep.scan()
    assert keep.controller._keep_busy and len(keep.tasks) == 1

    second = keep.capture()  # shot while the first frame is still being merged
    assert keep.controller._active_batch == "discovery", "its import started at once"
    assert [task.paths for task in keep.discoveries][-1] == second
    assert not keep.controller._pending_asset_discoveries

    keep.import_frame(second)
    assert keep.controller._active_batch is None
    assert len(keep.tasks) == 1 and [path for path, _since in keep.controller._keep_queue] == [second[0]], "it waits its turn"
    for refused in ("Crop All Frames", "Export", "Scan"):
        assert keep.controller._batch_busy(refused) is False


def test_the_next_frame_starts_when_the_last_one_finishes(keep):
    keep.controller.set_keep("tiff", 0)
    _first, asset = keep.scan()
    keep.scan()
    keep.controller._apply_frame_merges = MagicMock()

    keep.controller._on_keep_finished([keep.result(asset, jpeg=False)], False)

    assert len(keep.tasks) == 2 and keep.tasks[1].asset["path"].endswith("Frame002_R.ARW")
    keep.controller._apply_frame_merges.assert_called_once()
    assert keep.controller._apply_frame_merges.call_args.args[1:] == (False, True)
    assert keep.controller._apply_frame_merges.call_args.kwargs == {"quiet": True}


def test_scan_time_frames_decode_in_turn_through_the_controllers_worker(keep):
    assert keep.controller.keep_worker._processor._decode_in_turn is True
    assert keep.controller.frame_merge_worker._processor._decode_in_turn is False


# --- the swap ----------------------------------------------------------------------------------------------------------


def test_the_swap_waits_until_no_batch_or_import_is_using_the_film_strip(keep):
    keep.controller.set_keep("tiff", 0)
    _paths, asset = keep.scan()
    keep.controller._apply_frame_merges = MagicMock()
    keep.controller._keep_ready.append(keep.result(asset, jpeg=False))

    for busy in ({"_active_batch": "autocrop"}, {"_pending_asset_discoveries": [object()]}):
        for name, value in busy.items():
            setattr(keep.controller, name, value)
        keep.controller._commit_kept()
        keep.controller._apply_frame_merges.assert_not_called()
        keep.controller._active_batch = None
        keep.controller._pending_asset_discoveries = []

    keep.controller._commit_kept()
    keep.controller._apply_frame_merges.assert_called_once()
    assert keep.controller._keep_ready == []


def test_ending_a_batch_brings_the_swap_back(keep, monkeypatch):
    timers: list = []
    monkeypatch.setattr(controller_module, "QTimer", SimpleNamespace(singleShot=lambda ms, fn: timers.append(fn)))
    keep.controller._active_batch = "autocrop"
    keep.controller._keep_ready.append(object())
    keep.controller._end_batch("autocrop")
    assert keep.controller._commit_kept in timers


def test_the_open_frame_stays_selected_with_the_same_selection():
    session = MagicMock()
    session.state.uploaded_files = [{"path": "/a", "hash": "a"}, {"path": "/r.ARW", "hash": "red"}, {"path": "/c", "hash": "c"}]
    session.state.selected_file_idx = 1
    session.state.selected_indices = [0, 1]
    session.repo.load_file_marks.return_value = {}
    session._carry_thumbnail = lambda old, new: None
    session._drop_thumbnail = lambda asset: None

    DesktopSessionManager.replace_assets(session, {1: {"path": "/r_RGB.tif", "hash": "new"}})

    assert [f["path"] for f in session.state.uploaded_files] == ["/a", "/r_RGB.tif", "/c"]
    session.select_file.assert_called_once_with(1, selection_override=[0, 1])


def _swap(tmp_path, results, state_config=None):
    """_apply_frame_merges as Keep runs it, over a real edit database."""
    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    ctrl = MagicMock()
    ctrl.session.repo = repo
    ctrl.state.uploaded_files = [r.asset for r in results]
    ctrl._apply_roll_forks = lambda assets: None
    ctrl.session.config_for_asset = lambda asset: WorkspaceConfig()
    ctrl._already_merged_to = lambda r: AppController._already_merged_to(ctrl, r)
    return ctrl, repo


def test_the_tiffs_edit_keeps_the_roll_fields_and_the_crop(keep, tmp_path, monkeypatch):
    geometry = replace(
        WorkspaceConfig().geometry,
        crop_rect=(0.1, 0.05, 0.9, 0.95),
        crop_from_auto=True,
        autocrop_ratio="3:2",
    )
    geometry = replace(geometry, crop_detect_key=autocrop_detection_key(geometry))
    edit = replace(
        WorkspaceConfig(),
        geometry=geometry,
        metadata=replace(WorkspaceConfig().metadata, capture_roll="Roll001", capture_frame=12),
    )
    _paths, asset = keep.scan()
    result = keep.result(asset, jpeg=False)
    ctrl, repo = _swap(tmp_path, [result])
    repo.save_file_settings(asset["hash"], edit, file_path=asset["path"])

    AppController._apply_frame_merges(ctrl, [result], False, True, quiet=True)

    tiff_edit = repo.load_file_settings("new")
    assert (tiff_edit.metadata.capture_roll, tiff_edit.metadata.capture_frame) == ("Roll001", 12)
    assert tiff_edit.geometry.crop_rect == geometry.crop_rect and tiff_edit.geometry.crop_from_auto
    assert tiff_edit.geometry.crop_detect_key == geometry.crop_detect_key
    assert ctrl.session.replace_assets.call_args.args[0][0]["path"] == result.out_path
    assert keep.trashed == _paths, "the three RAW files went to the Trash"


def test_a_capture_roll_is_still_cropped_as_one_roll_with_the_tiffs_edit(keep, tmp_path):
    """crop_donor and roll_crop_for read capture_roll, capture_frame and the crop of every frame in the strip."""

    def frame(number, rect):
        geometry = replace(WorkspaceConfig().geometry, crop_rect=rect, crop_from_auto=True, autocrop_ratio="3:2")
        geometry = replace(geometry, crop_detect_key=autocrop_detection_key(geometry))
        meta = replace(WorkspaceConfig().metadata, capture_roll="Roll001", capture_frame=number)
        return replace(WorkspaceConfig(), geometry=geometry, metadata=meta)

    before = [frame(n, (0.1 + 0.001 * n, 0.05, 0.9, 0.95)) for n in range(1, 6)]
    _paths, asset = keep.scan()
    result = keep.result(asset, jpeg=False)
    ctrl, repo = _swap(tmp_path, [result])
    repo.save_file_settings(asset["hash"], before[2], file_path=asset["path"])

    AppController._apply_frame_merges(ctrl, [result], False, True, quiet=True)

    after = [*before[:2], repo.load_file_settings("new"), *before[3:]]
    newcomer = frame(6, (0.1, 0.05, 0.9, 0.95))
    assert crop_donor(newcomer, after).metadata.capture_frame == crop_donor(newcomer, before).metadata.capture_frame == 5
    only_tiff = [f for f in after if f.metadata.capture_frame == 3]
    assert crop_donor(frame(4, (0.1, 0.05, 0.9, 0.95)), [*only_tiff]).metadata.capture_frame == 3
    learned = roll_crop_for(newcomer, before, 1.5)
    assert learned is not None and roll_crop_for(newcomer, after, 1.5) == learned


@pytest.mark.parametrize("passed", [True, False])
def test_the_swap_takes_a_passed_clipping_to_the_tiff_and_only_then(keep, tmp_path, passed):
    _paths, asset = keep.scan()
    result = keep.result(asset, jpeg=False)
    ctrl, repo = _swap(tmp_path, [result])
    clipped = replace(WorkspaceConfig(), metadata=replace(WorkspaceConfig().metadata, capture_clipped="R"))
    repo.save_file_settings(asset["hash"], clipped, file_path=asset["path"])
    if passed:
        repo.dismiss_clipping(asset["hash"])

    AppController._apply_frame_merges(ctrl, [result], False, True, quiet=True)

    assert repo.load_file_settings("new").metadata.capture_clipped == "R", "the edit carries the colours"
    assert repo.clipped_letters(["new"]) == ({} if passed else {"new": "R"})


# --- JPEG only ---------------------------------------------------------------------------------------------------------


def test_jpeg_only_trashes_the_exposures_and_the_frame_leaves_the_film_strip(keep):
    keep.controller.set_keep("jpeg", 0)
    paths, asset = keep.scan()
    keep.state.uploaded_files.insert(0, {"path": "/before.ARW", "hash": "before"})
    result = keep.result(asset, tiff=False)

    keep.controller._on_keep_finished([result], False)

    assert keep.trashed == paths
    keep.session.remove_files.assert_called_once_with([1])
    keep.session.replace_assets.assert_not_called()
    assert os.path.exists(result.jpeg_path), "the JPEG is what is left"


def test_jpeg_only_that_fails_keeps_the_exposures_in_the_strip(keep):
    keep.controller.set_keep("jpeg", 0)
    _paths, asset = keep.scan()
    keep.controller._on_keep_finished([FrameMergeResult(asset, "", kind="rgb", error="no space left")], False)
    assert keep.trashed == []
    keep.session.remove_files.assert_not_called()


# --- failures, choosing RAW files, quitting ---------------------------------------------------------------------------


def test_a_failed_frame_keeps_its_files_and_says_so_in_a_status_line(keep):
    keep.controller.set_keep("tiff_jpeg", 0)
    _paths, asset = keep.scan()
    keep.scan()
    keep.controller._apply_frame_merges = MagicMock()

    keep.controller._on_keep_finished([FrameMergeResult(asset, "", kind="rgb", error="export folder is read-only", pixels=1)], False)

    assert keep.trashed == []
    keep.controller._apply_frame_merges.assert_not_called()
    keep.session.replace_assets.assert_not_called()
    message, kind = keep.statuses[-1]
    assert kind == "warning" and "export folder is read-only" in message and "The RAW files stay." in message
    assert len(keep.tasks) == 2, "the failure does not stop the queue"


# --- a failure stays with its frame, and Try Again runs it once more ---------------------------------------------------


def test_a_failed_frame_is_flagged_with_its_reason_and_a_later_success_clears_the_flag(keep):
    keep.controller.set_keep("tiff_jpeg", 0)
    _paths, asset = keep.scan()
    repo = keep.session.repo

    keep.controller._on_keep_finished([FrameMergeResult(asset, "", kind="rgb", error="export folder is read-only.\n", pixels=1)], False)

    repo.save_convert_failure.assert_called_once_with(asset["hash"], "export folder is read-only")  # the note adds its own full stop
    keep.session.sync_frame_flags.assert_called_once_with([asset["hash"]])
    repo.clear_convert_failure.assert_not_called()

    keep.controller._apply_frame_merges = MagicMock()
    keep.controller._on_keep_finished([keep.result(asset)], False)
    repo.clear_convert_failure.assert_called_once_with(asset["hash"])
    assert keep.session.sync_frame_flags.call_args.args == ([asset["hash"]],)


@pytest.mark.parametrize("colon", [": ", "：", " : "])
def test_a_frame_that_cannot_merge_is_flagged_with_the_reason_and_not_the_name_the_refusal_opens_with(keep, colon):
    keep.controller.set_keep("tiff", 0)
    paths = keep.capture()
    name = os.path.basename(paths[0])
    keep.controller.frame_merge_plan = lambda indices: ([], [f"{name}{colon}a source file is missing"])  # as a translation words it

    keep.import_frame(paths)

    keep.session.repo.save_convert_failure.assert_called_once_with(keep.asset(paths)["hash"], "a source file is missing")
    assert keep.tasks == [] and "The RAW files stay." in keep.statuses[-1][0]


def test_try_again_puts_the_frame_back_in_the_queue_and_the_flag_stays_until_the_conversion_ends(keep):
    keep.controller.set_keep("tiff", 0)
    _paths, asset = keep.scan()
    keep.controller._on_keep_finished([FrameMergeResult(asset, "", kind="rgb", error="disk full")], False)
    assert len(keep.tasks) == 1 and not keep.controller._keep_busy
    keep.state.selected_file_idx = 0

    keep.controller.retry_conversion()

    assert len(keep.tasks) == 2 and keep.tasks[1].asset["path"] == asset["path"] and keep.controller._keep_busy
    assert keep.tasks[1].kind == "rgb" and keep.tasks[1].out_path.endswith("Roll001_Frame001_R_RGB.tif")
    keep.session.repo.clear_convert_failure.assert_not_called()
    assert keep.statuses[-1][0] == f"Converting {asset['name']} again."


def test_try_again_waits_its_turn_behind_the_frame_in_progress_and_a_second_click_adds_nothing(keep):
    keep.controller.set_keep("tiff", 0)
    _p1, first = keep.scan()
    keep.controller._on_keep_finished([FrameMergeResult(first, "", kind="rgb", error="disk full")], False)
    _p2, second = keep.scan()
    keep.state.selected_file_idx = 0

    keep.controller.retry_conversion()
    keep.controller.retry_conversion()

    assert len(keep.tasks) == 2 and [path for path, _since in keep.controller._keep_queue] == [first["path"]]
    keep.controller._apply_frame_merges = MagicMock()
    keep.controller._on_keep_finished([keep.result(second, jpeg=False)], False)
    assert len(keep.tasks) == 3 and keep.tasks[2].asset["path"] == first["path"]


def test_a_retried_jpeg_does_not_wait_for_the_captures_auto_crop(keep, monkeypatch):
    keep.controller.set_keep("tiff_jpeg", 0)
    _paths, asset = keep.scan()
    keep.controller._on_keep_finished([FrameMergeResult(asset, "", kind="rgb", error="disk full")], False)
    timers: list = []
    monkeypatch.setattr(controller_module, "_KEEP_SETTLE_S", 6.0)
    monkeypatch.setattr(controller_module, "QTimer", SimpleNamespace(singleShot=lambda ms, fn: timers.append(ms)))
    keep.state.selected_file_idx = 0

    keep.controller.retry_conversion()

    assert len(keep.tasks) == 2 and timers == []


def test_try_again_with_raw_files_chosen_converts_nothing_and_says_what_to_do(keep):
    keep.controller.set_keep("tiff", 0)
    _paths, asset = keep.scan()
    keep.controller._on_keep_finished([FrameMergeResult(asset, "", kind="rgb", error="disk full")], False)
    keep.controller.set_keep("raw", 0)
    keep.state.selected_file_idx = 0

    keep.controller.retry_conversion()

    assert len(keep.tasks) == 1 and keep.controller._keep_queue == []
    message, kind = keep.statuses[-1]
    assert message == "Keep is set to RAW files. Choose another Keep setting, then try again." and kind == "warning"


def test_try_again_with_no_frame_open_does_nothing(keep):
    keep.controller.set_keep("tiff", 0)
    keep.state.selected_file_idx = -1

    keep.controller.retry_conversion()

    assert keep.tasks == [] and keep.controller._keep_queue == [] and keep.statuses == []


def test_choosing_raw_files_drops_the_queue_stops_the_frame_and_removes_finished_outputs(keep):
    keep.controller.set_keep("tiff_jpeg", 0)
    _p1, first = keep.scan()
    keep.scan()
    _p3, third = keep.scan()
    ready = keep.result(third)
    keep.controller._keep_ready.append(ready)

    keep.controller.set_keep("raw", 0)

    assert keep.controller._keep_queue == [] and keep.controller._keep_ready == []
    assert keep.controller.keep_worker._cancel.is_set()
    assert not os.path.exists(ready.out_path) and not os.path.exists(ready.jpeg_path)
    assert keep.trashed == []

    late = keep.result(first)  # the frame in progress finished just as the choice changed
    keep.controller._on_keep_finished([late], False)
    assert not os.path.exists(late.out_path) and keep.controller._keep_ready == []
    keep.session.replace_assets.assert_not_called()


def test_a_frame_shot_again_while_it_waited_is_not_trashed_in_place_of_the_old_one(keep):
    keep.controller.set_keep("tiff", 0)
    _paths, asset = keep.scan()
    result = keep.result(asset, jpeg=False)
    with open(asset["green_path"], "ab") as retake:
        retake.write(b"a new shot")
    keep.controller._apply_frame_merges = MagicMock()
    keep.controller._keep_ready.append(result)

    keep.controller._commit_kept()

    keep.controller._apply_frame_merges.assert_not_called()
    assert keep.trashed == [] and not os.path.exists(result.out_path)
    assert "The RAW files stay." in keep.statuses[-1][0]


def test_nothing_runs_after_the_app_has_quit(keep):
    keep.controller.set_keep("tiff", 0)
    _paths, asset = keep.scan()
    keep.scan()
    keep.controller._cleaned_up = True
    result = keep.result(asset, jpeg=False)

    keep.controller._on_keep_finished([result], False)

    assert not os.path.exists(result.out_path), "a frame finished after quitting stays a plain triplet"
    assert len(keep.tasks) == 1
    keep.session.replace_assets.assert_not_called()
