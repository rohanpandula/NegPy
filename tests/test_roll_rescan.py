"""Rescan shoots a frame of the capture roll again: the Dock winds the strip back to it, or asks for its strip, and the
files change under the frame's edit."""

import sys
from dataclasses import replace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtWidgets import QApplication

from conftest import FakeRepo
from negpy.desktop.controller import AppController, _with_capture_import, _PendingCaptureImport
from negpy.desktop.session import DesktopSessionManager
from negpy.desktop.view.sidebar.files import FileBrowser
from negpy.desktop.workers.capture_worker import CaptureRequest
from negpy.domain.models import WorkspaceConfig
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.services.assets.sidecar import promote_sidecars
from negpy.services.capture.strips import StripLog, capture_frame
from tests.test_capture_dock import make_dock
from tests.test_capture_worker import _FilmDock, _rig, _roll
from tests.test_roll_insert import _sidebar
from tests.test_scanlight_sidebar import _connected_dock

if not QApplication.instance():
    _app = QApplication(sys.argv)


# ----- which frame a file is, and where it sits -----


@pytest.mark.parametrize(
    ("path", "frame"),
    [
        ("/scans/Pool/Pool_Frame004_R.raf", 4),
        ("/scans/Pool/Pool_Frame004_B.RAF", 4),
        ("/scans/Pool/pool_frame112.arw", 112),
        ("/scans/Pool/", None),
        ("/scans/Pool/Other_Frame004_R.raf", None),
        ("/scans/Elsewhere/Pool_Frame004_R.raf", None),
        ("/scans/Pool/Pool_Frame004_R_merged.tif", None),
        ("/scans/Pool/Pool_Frame004_R_merged.tiff", None),
        ("/scans/Pool/Pool_Frame004.jpg", None),
        ("/scans/Pool/notes.txt", None),
    ],
)
def test_a_camera_file_of_the_roll_in_its_folder_is_a_frame_of_it(path, frame):
    assert capture_frame(path, "/scans/Pool", "Pool") == frame


def test_a_folder_with_a_trailing_slash_is_the_same_folder():
    assert capture_frame("/scans/Pool/Pool_Frame004_R.raf", "/scans/Pool/", "Pool") == 4


def test_the_log_gives_each_frame_the_strip_it_was_shot_on_and_its_place_there():
    log = StripLog()
    log.shot(1, 1)
    log.shot(2, 2)
    log.inserted()
    log.shot(3, 2)  # the next strip's first picture sat past the leader

    assert log.where(2) == (1, 2)
    assert log.where(3) == (2, 2)
    assert log.where(9) is None
    assert log.strip == 2


def test_an_insert_that_follows_no_shot_keeps_the_strip():
    log = StripLog()

    log.inserted()
    log.shot(1, 1)
    log.inserted()
    log.inserted()  # the same strip again, pushed in a second time

    assert log.strip == 2


def test_an_insert_for_a_frame_puts_the_log_back_on_that_frames_strip():
    log = StripLog()
    log.shot(1, 1)
    log.inserted()
    log.shot(2, 1)
    log.inserted()

    log.inserted(frame=1)

    assert log.strip == 1
    log.inserted()  # strip 1 holds a frame, so what follows is the strip after the last one
    assert log.strip == 3


def test_the_log_reads_back_as_it_was_written_and_a_bad_log_reads_as_empty():
    log = StripLog()
    log.shot(7, 2)
    log.inserted()
    log.shot(8, 1)

    again = StripLog.from_json(log.to_json())

    assert (again.strip, again.slots) == (log.strip, log.slots)
    for junk in (None, {}, {"strip": "x"}, {"strip": 1, "slots": {"a": [1, 2]}}, {"strip": 1, "slots": {"1": [1]}}, [], "log"):
        assert StripLog.from_json(junk) == StripLog()


# ----- the Dock -----


def test_the_dock_goes_to_a_frame_by_the_distance_of_a_frame_it_is_given():
    dock, serial = make_dock()
    dock.insert()
    serial.commands.clear()

    dock.goto_frame(4, 37.5)
    dock.goto_frame(1, 37.5)
    dock.goto_frame(1, 37.5)

    assert [c for c in serial.commands if c.startswith("MOVEBL")] == ["MOVEBL 112.50 600", "MOVEBL -112.50 600"]
    assert dock.frame_position() == (0, 1)
    dock.close()


def test_the_dock_counts_again_from_its_own_insert_button():
    dock, serial = make_dock()
    dock.insert()
    dock.advance()
    dock.advance()
    assert dock.frame_position() == (2, 3)

    dock._initialized = True
    dock._dispatch("STATE link=1 st=IDLE busy=0")
    dock._dispatch("STATE link=1 st=INSERT busy=1")  # the next strip, pushed in with the Dock's button

    assert dock._frame_index == 0
    dock.close()


@pytest.mark.parametrize("distance", [0, -38.0, 3.9, 120.1, float("nan")])
def test_the_dock_refuses_a_frame_distance_it_cannot_use(distance):
    dock, serial = make_dock()
    dock.insert()
    serial.commands.clear()

    with pytest.raises(ValueError):
        dock.goto_frame(3, distance)

    assert not [c for c in serial.commands if c.startswith("MOVEBL")]
    assert dock.frame_position() == (0, 1)
    dock.close()


# ----- the worker -----


def _heard(worker):
    heard = type("Heard", (), {"events": [], "finished": [], "errors": [], "cancelled": [], "statuses": []})()
    worker.dock_event.connect(lambda kind, fields: heard.events.append((kind, fields)))
    worker.finished.connect(heard.finished.append)
    worker.error.connect(heard.errors.append)
    worker.status.connect(heard.statuses.append)
    worker.cancelled.connect(lambda: heard.cancelled.append(True))
    return heard


def _rescan(worker, frame, index, **fields):
    fields = {"is_retake": True, "autoroll": True, "wind_to": index, "clear_on_roll_end": False, **fields}
    worker.run_capture(CaptureRequest("Roll", frame, "", (116, 205, 70), **fields))


def _strip(monkeypatch, frames=7, **fields):
    light = _FilmDock(spacing=37.5)
    worker = _rig(monkeypatch, light)
    light.insert()
    heard = _heard(worker)
    _roll(worker, frames, **fields)
    return worker, light, heard


def test_each_frame_says_where_on_the_strip_it_was_shot(qapp, monkeypatch):
    worker, light, heard = _strip(monkeypatch, 4)
    _roll(worker, 1, first=2, is_retake=True)

    assert [fields for kind, fields in heard.events if kind == "frame_shot"] == [{"frame": n, "index": n} for n in range(1, 5)]


def test_a_rescan_winds_the_strip_back_by_the_learned_spacing_and_puts_it_back(qapp, monkeypatch):
    worker, light, heard = _strip(monkeypatch)
    assert light.frame_position() == (7, 8)  # the film has moved on to the frame after the seventh
    assert worker._spacing.frame_mm(38.0) == 37.5
    moved = len(light.moves)

    _rescan(worker, 4, 4)

    assert light.moves[moved:] == [-4 * 37.5, 4 * 37.5]
    assert light.frame_position() == (7, 8)
    assert light.position == pytest.approx(7 * 37.5)
    assert heard.finished[-1] == ["r", "g", "b"] and not heard.errors


def test_a_rescan_before_the_spacing_is_learned_winds_by_the_pitch(qapp, monkeypatch):
    worker, light, _heard_ = _strip(monkeypatch, 2)
    assert worker._spacing.samples == (37.5,) and worker._spacing.frame_mm(38.0) == 38.0
    moved = len(light.moves)

    _rescan(worker, 1, 1)  # the film stands at frame 3 of the Dock's count

    assert light.moves[moved:] == [-2 * 38.0, 2 * 38.0]


def test_a_rescan_goes_forward_to_a_frame_when_the_strip_was_put_back(qapp, monkeypatch):
    light = _FilmDock(spacing=37.5)
    worker = _rig(monkeypatch, light)
    light.insert()  # the strip is back: frame 1 of it in the gate
    heard = _heard(worker)

    _rescan(worker, 12, 4)

    assert light.moves == [3 * 38.0, -3 * 38.0]
    assert light.frame_position() == (0, 1)
    assert heard.finished == [["r", "g", "b"]] and not heard.errors


def test_a_rescan_leaves_the_frame_count_the_spacing_and_the_roll_end_as_they_were(qapp, monkeypatch):
    worker, light, heard = _strip(monkeypatch, 5, expected_frames=8)
    samples = worker._spacing.samples
    assert worker._strip_frames == 5

    _rescan(worker, 2, 2, expected_frames=8)

    assert worker._strip_frames == 5
    assert worker._spacing.samples == samples
    assert not worker._roll_ended.is_set()
    _roll(worker, 1, first=6, expected_frames=8)
    assert light.moves[-1] == 37.5  # the next frame moves on by the spacing the strip has
    assert len(worker._spacing.samples) == len(samples)  # its own reading starts a chain
    _roll(worker, 1, first=7, expected_frames=8)
    assert len(worker._spacing.samples) == len(samples) + 1
    _roll(worker, 1, first=8, expected_frames=8)
    assert worker._roll_ended.is_set() and worker._strip_frames == 0  # frame 8 was the last of the strip
    assert [kind for kind, _fields in heard.events].count("roll_end") == 1


def test_a_rescan_leaves_the_files_alone_when_no_film_is_in_the_gate(qapp, monkeypatch):
    worker, light, heard = _strip(monkeypatch, 4)
    moved = len(light.moves)
    light.film_present = lambda: False

    _rescan(worker, 2, 2)

    assert "The Dock reports no film in the gate. Insert the strip, then Rescan again." in heard.statuses
    assert heard.finished[-1] == [] and not heard.errors  # nothing shot, and the camera session stays
    assert light.moves[moved:] == []
    assert not worker._roll_ended.is_set()  # an empty gate is no roll end for a Rescan
    assert worker._rescan_home is None


def test_a_rescan_that_cannot_centre_the_frame_stops_and_puts_the_strip_back(qapp, monkeypatch):
    worker, light, heard = _strip(monkeypatch)
    moved = len(light.moves)
    finished = len(heard.finished)

    def lost(_light, _levels, **_) -> bool:
        worker._align_moved = True
        return False

    monkeypatch.setattr(worker, "_align_frame", lost)
    _rescan(worker, 4, 4, autoroll=False)

    assert "Frame 4 could not be centered. Its files stay. Check the framing, then Rescan again." in heard.statuses
    assert heard.finished[finished:] == [[]] and not heard.errors
    assert light.moves[moved:] == [-4 * 37.5, 4 * 37.5]
    assert light.frame_position() == (7, 8)


def test_a_strip_that_cannot_be_put_back_does_not_lose_the_new_files(qapp, monkeypatch):
    worker, light, heard = _strip(monkeypatch)
    goto = light.goto_frame
    light.goto_frame = lambda index, frame_mm: goto(index, frame_mm) if index == 4 else (_ for _ in ()).throw(RuntimeError("Dock jammed"))

    _rescan(worker, 4, 4)

    assert heard.finished[-1] == ["r", "g", "b"] and not heard.errors  # the frame is imported
    assert "Film advance failed: Dock jammed" in heard.statuses


def test_a_stop_during_a_rescan_leaves_the_strip_where_it_is(qapp, monkeypatch):
    worker, light, heard = _strip(monkeypatch)
    wound = []

    def goto(index, frame_mm):
        wound.append(index)
        worker.cancel()
        raise RuntimeError("Dock movement stopped")

    light.goto_frame = goto
    _rescan(worker, 4, 4)

    assert wound == [4]  # no second move to put it back
    assert heard.cancelled == [True] and not heard.errors
    assert worker._rescan_home is None


def test_a_rescan_without_auto_align_winds_and_shoots_where_it_lands(qapp, monkeypatch):
    worker, light, heard = _strip(monkeypatch)
    nudges = len(light.nudges)

    _rescan(worker, 3, 3, autoalign=False, autoroll=False)

    assert light.nudges[nudges:] == []
    assert light.frame_position() == (7, 8)
    assert heard.finished[-1] == ["r", "g", "b"]


# ----- the scan panel -----


def _shoot_a_strip(w, frames=3):
    """The frames of one strip, as the worker reports them."""
    w._on_dock_event("insert", {"st": "INSERT"})
    for frame in range(1, frames + 1):
        w._on_dock_event("frame_shot", {"frame": frame, "index": frame})


def _select(w, tmp_path, frame, roll="PoolDayROll2"):
    path = str(tmp_path / roll / f"{roll}_Frame{frame:03d}_R.raf")
    state = w.controller.session.state
    state.uploaded_files, state.selected_file_idx = [{"path": path}], 0


def _request(w):
    return w.controller.start_capture.call_args[0][0]


def test_rescan_with_the_strip_in_the_gate_shoots_the_frame_again_after_winding_to_it(tmp_path):
    w = _sidebar(tmp_path)
    _shoot_a_strip(w)
    _select(w, tmp_path, 2)

    w._on_rescan()

    request = _request(w)
    assert (request.roll_name, request.frame_number, request.output_folder) == ("PoolDayROll2", 2, str(tmp_path / "PoolDayROll2"))
    assert (request.is_retake, request.wind_to, request.channels, request.crop_ratio) == (True, 2, ("R", "G", "B"), "")


def test_rescan_shoots_all_three_exposures_whatever_live_view_has_checked(tmp_path):
    w = _sidebar(tmp_path)
    w.lv_window.channel_btns["G"].setChecked(False)
    w.lv_window.channel_btns["B"].setChecked(False)
    _shoot_a_strip(w)
    _select(w, tmp_path, 3)

    w._on_rescan()

    assert _request(w).channels == ("R", "G", "B")


@pytest.mark.parametrize("left", ["roll end", "eject"])
def test_rescan_with_the_strip_out_asks_for_it_and_waits_for_scan(tmp_path, left):
    w = _sidebar(tmp_path)
    _shoot_a_strip(w)
    if left == "roll end":
        w._on_dock_event("roll_end", {"frames": "3"})
    else:
        w._on_transport_done("eject")
    _select(w, tmp_path, 2)

    w._on_rescan()

    assert w.status_strip.message() == "Insert strip 1, then press Scan."
    w.controller.start_capture.assert_not_called()
    assert w._rescan_wait == 2


def test_the_scan_that_follows_the_strip_back_is_the_rescan_and_the_next_one_is_a_new_frame(tmp_path):
    w = _sidebar(tmp_path)
    _shoot_a_strip(w)
    w._on_dock_event("roll_end", {"frames": "3"})
    _select(w, tmp_path, 2)
    w._on_rescan()

    w._on_transport("insert")  # the strip goes back in: this is no new roll
    w._on_transport_done("insert")
    assert w.output.roll_edit.text() == "PoolDayROll2"
    w._start_capture(retake=False)

    request = _request(w)
    assert (request.frame_number, request.is_retake, request.wind_to) == (2, True, 2)
    assert w._rescan_wait is None
    w.set_scanning(False)
    w._on_finished([str(tmp_path / "PoolDayROll2" / "PoolDayROll2_Frame002_R.raf")])
    w._start_capture(retake=False)
    request = _request(w)
    assert (request.frame_number, request.is_retake, request.wind_to) == (4, False, 0)  # the roll goes on after frame 3


def test_rescan_asks_for_the_strip_a_frame_was_shot_on_when_another_is_in_the_gate(tmp_path):
    w = _sidebar(tmp_path)
    _shoot_a_strip(w)
    w._on_dock_event("insert", {"st": "INSERT"})  # the strip is swapped by hand: no roll end, no eject, so the roll goes on
    w._on_dock_event("frame_shot", {"frame": 4, "index": 2})
    _select(w, tmp_path, 2)

    w._on_rescan()

    assert w.output.roll_edit.text() == "PoolDayROll2"
    assert w.status_strip.message() == "Insert strip 1, then press Scan."
    w.controller.start_capture.assert_not_called()
    _select(w, tmp_path, 4)
    w._on_rescan()
    assert _request(w).wind_to == 2  # the strip in the gate holds frame 4


def test_a_roll_that_gets_its_name_back_goes_on_with_the_next_strip(tmp_path):
    w = _sidebar(tmp_path)
    _shoot_a_strip(w)
    w._on_dock_event("roll_end", {"frames": "3"})
    w._on_dock_event("insert", {"st": "INSERT"})  # starts PoolDayROll3
    assert w.output.roll_edit.text() == "PoolDayROll3"

    w.output.roll_edit.setText("PoolDayROll2")  # the owner meant the next strip of the same roll
    w._on_dock_event("frame_shot", {"frame": 4, "index": 1})

    assert w._strip_log().where(4) == (2, 1)
    assert w._strip_log().where(2) == (1, 2)


def test_stop_ends_the_wait_for_a_strip(tmp_path):
    w = _sidebar(tmp_path)
    _shoot_a_strip(w)
    w._on_dock_event("roll_end", {"frames": "3"})
    _select(w, tmp_path, 2)
    w._on_rescan()

    w._on_transport("stop")

    assert w._rescan_wait is None
    assert w.status_strip.message() == ""
    w._start_capture(retake=False)
    assert (_request(w).frame_number, _request(w).is_retake) == (4, False)


def test_rescan_of_a_frame_with_no_known_place_says_so(tmp_path):
    w = _sidebar(tmp_path)
    _select(w, tmp_path, 2)

    w._on_rescan()

    assert w.status_strip.message().endswith(" does not know where frame 2 sits on its strip.")  # the app name leads
    w.controller.start_capture.assert_not_called()
    assert w._rescan_wait is None


def test_rescan_waits_while_a_capture_runs(tmp_path):
    w = _sidebar(tmp_path)
    _shoot_a_strip(w)
    _select(w, tmp_path, 2)
    w.set_scanning(True)

    w._on_rescan()

    w.controller.start_capture.assert_not_called()


def test_rescan_takes_a_frame_by_its_file_from_the_film_strip_menu(tmp_path):
    w = _sidebar(tmp_path)
    _shoot_a_strip(w)

    w._on_rescan_path(str(tmp_path / "PoolDayROll2" / "PoolDayROll2_Frame003_G.raf"))
    assert (_request(w).frame_number, _request(w).wind_to) == (3, 3)

    w.controller.start_capture.reset_mock()
    w._on_rescan_path(str(tmp_path / "PoolDayROll2" / "Other_Frame003_R.raf"))
    w.controller.start_capture.assert_not_called()


def test_a_rescan_does_not_move_the_last_shot_frame_back(tmp_path):
    w = _sidebar(tmp_path)
    folder = str(tmp_path / "PoolDayROll2")
    w._last_shot[folder] = 9

    w._on_finished([f"{folder}/PoolDayROll2_Frame002_R.raf"])

    assert w._last_shot[folder] == 9


def test_the_strips_of_a_roll_are_kept_for_the_next_session(tmp_path):
    repo = FakeRepo()
    w = _sidebar(tmp_path)
    w.controller.session.repo = repo
    _shoot_a_strip(w, 3)
    w._on_transport("eject")
    w._on_transport("insert")
    w._on_dock_event("frame_shot", {"frame": 4, "index": 2})

    saved = repo.data["scan_strips"][str(tmp_path / "PoolDayROll2")]
    assert saved["strip"] == 2 and saved["slots"]["4"] == [2, 2]

    w._strips = None  # a new session reads the log back
    log = w._strip_log()
    assert (log.strip, log.where(2), log.where(4)) == (2, (1, 2), (2, 2))


def test_only_the_last_few_rolls_keep_their_strips(tmp_path):
    repo = FakeRepo()
    w = _sidebar(tmp_path)
    w.controller.session.repo = repo
    for roll in range(15):
        w.output.roll_edit.setText(f"Roll {roll}")
        w._on_dock_event("insert", {"st": "INSERT"})
        w._on_dock_event("frame_shot", {"frame": 1, "index": 1})

    assert list(repo.data["scan_strips"]) == [str(tmp_path / f"Roll {roll}") for roll in range(3, 15)]


def test_a_frame_has_a_place_only_on_a_strip_that_the_panel_saw_go_in(tmp_path):
    w = _sidebar(tmp_path)
    w._on_dock_event("frame_shot", {"frame": 1, "index": 1})  # a strip that was in the gate when NegPy started
    assert w._strip_log().where(1) is None

    w._on_dock_event("insert", {"st": "INSERT"})
    w._on_dock_event("frame_shot", {"frame": 2, "index": 1})
    assert w._strip_log().where(2) == (1, 1)

    w._on_dock_event("state_lost", {"reason": "Dock restarted"})  # the Dock's count is gone with its link
    w._on_dock_event("frame_shot", {"frame": 3, "index": 1})
    assert w._strip_log().where(3) is None and w._strip_log().where(2) == (1, 1)

    w._on_dock_event("roll_end", {"frames": "2"})
    w._on_dock_event("frame_shot", {"frame": 4, "index": 3})
    assert w._strip_log().where(4) is None


def test_the_rescan_button_waits_for_a_dock_and_a_frame_of_the_roll_but_not_for_film(tmp_path):
    w = _sidebar(tmp_path)
    w._set_rgb_mode(False)
    w._camera_verified = True
    _select(w, tmp_path, 2)
    w._apply_gating()
    assert w.rescan_btn.isHidden() and w.controller.session.state.capture_target is None

    _connected_dock(w, "035")
    w._dock_state = {"busy": "0", "film": "0"}  # the strip is out
    w._apply_gating()
    assert not w.rescan_btn.isHidden() and w.rescan_btn.isEnabled()
    assert not w.scan_btn.isEnabled()  # Scan waits for film; Rescan asks for it
    assert w.controller.session.state.capture_target == (str(tmp_path / "PoolDayROll2"), "PoolDayROll2")

    _select(w, tmp_path, 2, roll="Other")
    w._apply_gating()
    assert not w.rescan_btn.isEnabled()


# ----- the Film Strip -----


@pytest.fixture
def browser(qapp, tmp_path):
    repo = MagicMock(spec=StorageRepository)
    repo.get_global_setting.return_value = None
    repo.load_file_settings.return_value = None
    repo.load_file_settings_by_path.return_value = None
    repo.load_file_settings_many.return_value = {}
    repo.get_max_history_index.return_value = 0
    session = DesktopSessionManager(repo)
    folder = tmp_path / "PoolDayROll2"
    session.state.uploaded_files = [
        {"name": "PoolDayROll2_Frame001_R.raf", "path": str(folder / "PoolDayROll2_Frame001_R.raf"), "hash": "h1"},
        {"name": "Other_Frame001_R.raf", "path": str(folder / "Other_Frame001_R.raf"), "hash": "h2"},
        {"name": "PoolDayROll2_Frame002_R_merged.tif", "path": str(folder / "PoolDayROll2_Frame002_R_merged.tif"), "hash": "h3"},
    ]
    session.asset_model.refresh()
    controller = MagicMock()
    controller.session = session
    controller.thumbnail_refresh_running = False
    return FileBrowser(controller), session, folder


def _labels(menu):
    return [a.text() for a in menu.actions() if not a.isSeparator()]


def test_the_film_strip_offers_rescan_for_a_camera_frame_of_the_roll_being_scanned(browser):
    view, session, folder = browser
    session.state.capture_target = (str(folder), "PoolDayROll2")
    session.state.selected_indices = [0]
    session.state.selected_file_idx = 0

    menu = view.build_frame_menu()

    assert "Rescan" in _labels(menu)
    next(a for a in menu.actions() if a.text() == "Rescan").trigger()
    view.controller.request_rescan.assert_called_once_with(str(folder / "PoolDayROll2_Frame001_R.raf"))


@pytest.mark.parametrize("selected", [1, 2])
def test_the_film_strip_offers_no_rescan_for_another_roll_or_a_kept_tiff(browser, selected):
    view, session, folder = browser
    session.state.capture_target = (str(folder), "PoolDayROll2")
    session.state.selected_indices = [selected]
    session.state.selected_file_idx = selected

    assert "Rescan" not in _labels(view.build_frame_menu())


def test_the_film_strip_offers_no_rescan_without_a_dock(browser):
    view, session, folder = browser
    session.state.selected_indices = [0]
    session.state.selected_file_idx = 0

    assert session.state.capture_target is None
    assert "Rescan" not in _labels(view.build_frame_menu())


def test_the_controller_passes_the_film_strips_rescan_on_to_the_scan_panel():
    controller = MagicMock()

    AppController.request_rescan(controller, "/scans/Pool/Pool_Frame004_R.raf")

    controller.capture_rescan_requested.emit.assert_called_once_with("/scans/Pool/Pool_Frame004_R.raf")


# ----- the frame's edit -----


def _edited() -> WorkspaceConfig:
    config = WorkspaceConfig()
    return replace(
        config,
        exposure=replace(config.exposure, density=1.3, wb_cyan=0.04),
        geometry=replace(
            config.geometry,
            crop_rect=(0.1, 0.1, 0.9, 0.9),
            crop_from_auto=True,
            crop_uncertain=True,
            crop_detect_key="key",
            crop_source_frame=3,
        ),
        metadata=replace(config.metadata, capture_roll="Pool", capture_frame=4, capture_clipped="RB"),
    )


def test_the_files_of_a_rescanned_frame_keep_its_edit_and_lose_the_flags_that_the_old_files_gave_it(tmp_path):
    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    session = DesktopSessionManager(repo)
    path = str(tmp_path / "Pool_Frame004_R.raf")
    repo.save_file_settings("old", _edited(), file_path=path)
    repo.save_sharpness("old", 0.1, 1)
    repo.set_soft(["old"], ["old"])
    new = {"name": "Pool_Frame004_R.raf", "path": path, "hash": "new"}
    pending = _PendingCaptureImport(capture_roll="Pool", capture_frame=4, retaken=True)

    promote_sidecars(repo, [new])  # the new files have a new hash: the edit moves to it by their path
    config = _with_capture_import(session.config_for_asset(new), pending)

    assert (config.exposure.density, config.exposure.wb_cyan) == (1.3, 0.04)
    assert config.metadata.capture_clipped == ""
    g = config.geometry
    assert (g.crop_rect, g.crop_from_auto, g.crop_uncertain, g.crop_source_frame) == (None, True, False, None)  # armed to be found again
    assert repo.load_file_settings("old") is None
    assert repo.soft_hashes(["new"]) == set()  # the new files are measured on their own


def test_a_clipping_found_on_the_new_files_is_kept(tmp_path):
    pending = _PendingCaptureImport(capture_roll="Pool", capture_frame=4, retaken=True, clipped="G")

    assert _with_capture_import(_edited(), pending).metadata.capture_clipped == "G"


def test_a_crop_drawn_by_hand_stays_with_the_frame_that_is_rescanned():
    config = _edited()
    config = replace(config, geometry=replace(config.geometry, crop_from_auto=False, crop_uncertain=False))

    kept = _with_capture_import(config, _PendingCaptureImport(retaken=True))

    assert kept.geometry.crop_rect == (0.1, 0.1, 0.9, 0.9) and not kept.geometry.crop_from_auto


def test_a_first_shot_leaves_the_edit_as_it_was():
    kept = _with_capture_import(_edited(), _PendingCaptureImport(capture_roll="Pool", capture_frame=4))

    assert kept.metadata.capture_clipped == "RB"
    assert kept.geometry.crop_rect == (0.1, 0.1, 0.9, 0.9) and kept.geometry.crop_uncertain


def _finished(monkeypatch, **req):
    from types import MethodType, SimpleNamespace

    from negpy.desktop import controller as module
    from negpy.desktop.session import AppState

    scheduled = []
    monkeypatch.setattr(module, "QTimer", SimpleNamespace(singleShot=lambda ms, fn: scheduled.append(fn)))
    fields = {"white_mode": False, "rgb_mode": True, "white_process_mode": "auto", "roll_name": "Pool", "frame_number": 4, **req}
    c = MagicMock()
    c.state = AppState()
    c._pending_capture_imports = {}
    c._engine_imports = {}
    c._follow_capture_selection = True
    c._last_capture_req = SimpleNamespace(**fields)
    c._discover_scanned = MethodType(AppController._discover_scanned, c)
    c._save_rgb_scan_mode = MethodType(AppController._save_rgb_scan_mode, c)
    AppController._on_capture_finished(c, ["/p/Pool_Frame004_R.raf", "/p/Pool_Frame004_G.raf", "/p/Pool_Frame004_B.raf"])
    return c, scheduled


def test_a_frame_shot_again_is_imported_as_one_and_its_crop_is_not_armed_blind(monkeypatch):
    c, scheduled = _finished(monkeypatch, is_retake=True)

    pending = next(iter(c._pending_capture_imports.values()))
    assert pending.retaken and (pending.capture_roll, pending.capture_frame) == ("Pool", 4)
    assert scheduled == []  # Auto Crop re-arms with the import, and only a crop that it found


def test_a_new_frame_is_not_a_retaken_one_and_its_crop_is_armed(monkeypatch):
    c, scheduled = _finished(monkeypatch)

    assert not next(iter(c._pending_capture_imports.values())).retaken
    assert scheduled == [c.apply_auto_crop]
