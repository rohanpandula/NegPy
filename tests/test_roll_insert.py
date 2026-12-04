"""Insert starts a new roll when the last one ended or its strip was ejected: the name, the folder and the frame count."""

import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtWidgets import QApplication

from conftest import FakeRepo
from negpy.desktop.controller import AppController
from negpy.desktop.view.sidebar.scan_output import ScanOutputPanel
from negpy.desktop.view.sidebar.scanlight import ScanlightSidebar
from negpy.infrastructure.capture.lento_transport import DockEvent, LentoDock, insert_pressed
from negpy.infrastructure.capture.settings import KeepMode
from negpy.services.assets import rolls
from negpy.services.assets.rolls import following_roll_name

if not QApplication.instance():
    _app = QApplication(sys.argv)


@pytest.mark.parametrize(
    ("name", "following"),
    [
        ("PoolDayROll2", "PoolDayROll3"),
        ("Roll 7", "Roll 8"),
        ("Roll001", "Roll002"),
        ("Roll099", "Roll100"),
        ("Roll9", "Roll10"),
        ("portra400_1", "portra400_2"),
        ("12", "13"),
        ("Summer", "Summer 2"),
        ("Pool Day", "Pool Day 2"),
        ("  Roll 7 ", "Roll 8"),
    ],
)
def test_the_next_roll_steps_a_trailing_number_and_adds_2_to_any_other_name(name, following):
    assert following_roll_name(name, lambda _: False) == following


def test_the_next_roll_skips_names_that_are_taken():
    assert following_roll_name("Roll001", {"Roll002", "Roll003"}.__contains__) == "Roll004"
    assert following_roll_name("Summer", {"Summer 2"}.__contains__) == "Summer 3"


def _panel(folder, roll="PoolDayROll2", folder_is_roll=False):
    panel = ScanOutputPanel(FakeRepo())
    panel.folder_edit.setText(str(folder))
    panel.folder_roll_btn.setChecked(folder_is_roll)
    panel.roll_edit.setText(roll)
    return panel


def test_a_new_roll_takes_the_next_name_for_a_subfolder_and_skips_one_that_exists(tmp_path):
    (tmp_path / "PoolDayROll3").mkdir()
    panel = _panel(tmp_path)

    assert panel.start_new_roll() == "PoolDayROll4"

    assert panel.roll_edit.text() == "PoolDayROll4"
    assert panel.target_folder() == os.path.join(str(tmp_path), "PoolDayROll4")
    assert not os.path.exists(panel.target_folder())  # the first frame makes it


def test_a_new_roll_beside_the_output_folder_when_the_output_folder_is_the_roll(tmp_path):
    (tmp_path / "Roll 7").mkdir()
    panel = _panel(tmp_path / "Roll 7", folder_is_roll=True)

    assert panel.start_new_roll() == "Roll 8"

    assert panel.folder() == str(tmp_path / "Roll 8")
    assert panel.target_folder() == str(tmp_path / "Roll 8")
    assert panel.roll_name() == "Roll 8"
    assert (tmp_path / "Roll 8").is_dir()  # the output folder has to exist before a scan


def test_a_new_roll_saves_the_output_it_moved_to(tmp_path):
    repo = FakeRepo()
    panel = ScanOutputPanel(repo)
    panel.folder_edit.setText(str(tmp_path))
    panel.folder_roll_btn.setChecked(False)
    panel.roll_edit.setText("Roll 7")

    panel.start_new_roll()

    assert repo.data["scan_output_settings"]["roll_name"] == "Roll 8"


@pytest.mark.parametrize("roll", ["../out", "a/b"])
def test_an_unsafe_roll_name_starts_no_roll(tmp_path, roll):
    panel = _panel(tmp_path, roll=roll)

    assert panel.start_new_roll() is None
    assert panel.roll_edit.text() == roll


def test_a_relative_output_folder_makes_no_folder_for_the_next_roll(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    panel = _panel("Roll 7", folder_is_roll=True)

    assert panel.start_new_roll() is None
    assert not (tmp_path / "Roll 8").exists()


def _sidebar(tmp_path, roll="PoolDayROll2", shot=3):
    controller = MagicMock()
    controller.session.repo.get_global_setting.return_value = {}
    w = ScanlightSidebar(controller)
    w._exposure_chosen = True  # these tests are not about metering
    w.output.folder_edit.setText(str(tmp_path))
    w.output.folder_roll_btn.setChecked(False)
    w.output.roll_edit.setText(roll)
    folder = tmp_path / roll
    folder.mkdir()
    for frame in range(1, shot + 1):
        (folder / f"{roll}_Frame{frame:03d}_R.raf").write_bytes(b"x")
    return w


def _frame_number(w):
    w.controller.start_capture.reset_mock()
    w._start_capture(retake=False)
    return w.controller.start_capture.call_args[0][0]


def test_insert_after_a_roll_end_starts_the_next_roll_from_frame_1_in_its_own_folder(tmp_path):
    w = _sidebar(tmp_path)
    w._on_dock_event("roll_end", {"frames": "3"})

    w._on_transport("insert")
    w._on_transport_done("insert")

    assert w.output.roll_edit.text() == "PoolDayROll3"
    assert w.status_strip.message() == "Roll PoolDayROll3 started."
    request = _frame_number(w)
    assert (request.roll_name, request.frame_number) == ("PoolDayROll3", 1)
    assert request.output_folder == str(tmp_path / "PoolDayROll3")
    w.controller.carry_roll_gear.assert_called_once_with(str(tmp_path / "PoolDayROll2"), str(tmp_path / "PoolDayROll3"))
    w.controller.capture_transport.assert_called_once_with("insert", w._settings.port)


def test_insert_after_an_eject_starts_the_next_roll(tmp_path):
    w = _sidebar(tmp_path)
    w._on_transport("eject")
    w._on_transport_done("eject")

    w._on_transport("insert")

    assert w.output.roll_edit.text() == "PoolDayROll3"


def test_a_plain_insert_to_reload_a_strip_mid_roll_keeps_the_roll(tmp_path):
    w = _sidebar(tmp_path)

    w._on_transport("insert")
    w._on_transport_done("insert")

    assert w.output.roll_edit.text() == "PoolDayROll2"
    assert _frame_number(w).frame_number == 4
    w.controller.carry_roll_gear.assert_not_called()


def test_one_roll_end_starts_one_roll(tmp_path):
    w = _sidebar(tmp_path)
    w._on_dock_event("roll_end", {})

    w._on_transport("insert")
    w._on_transport("insert")

    assert w.output.roll_edit.text() == "PoolDayROll3"


def test_a_roll_with_no_frame_has_not_ended(tmp_path):
    w = _sidebar(tmp_path, shot=0)
    w._on_dock_event("roll_end", {})

    w._on_transport("insert")

    assert w.output.roll_edit.text() == "PoolDayROll2"


def test_a_frame_shot_since_the_app_started_ends_a_roll_whose_files_are_gone(tmp_path):
    w = _sidebar(tmp_path, shot=0)
    w._last_shot[str(tmp_path / "PoolDayROll2")] = 12  # Keep: JPEG only trashes the RAW files it counts by
    w._on_dock_event("roll_end", {})

    w._on_transport("insert")

    assert w.output.roll_edit.text() == "PoolDayROll3"


def test_the_docks_own_insert_button_starts_the_next_roll_too(tmp_path):
    w = _sidebar(tmp_path)
    w._on_dock_event("roll_end", {})

    w._on_dock_event("insert", {"st": "INSERT"})

    assert w.output.roll_edit.text() == "PoolDayROll3"
    assert w.status_strip.message() == "Roll PoolDayROll3 started."
    w.controller.capture_transport.assert_not_called()  # the Dock moves the film itself


def test_the_docks_own_insert_button_mid_roll_keeps_the_roll(tmp_path):
    w = _sidebar(tmp_path)

    w._on_dock_event("insert", {"st": "INSERT"})

    assert w.output.roll_edit.text() == "PoolDayROll2"


@pytest.mark.parametrize("keep", [KeepMode.RAW, KeepMode.TIFF, KeepMode.TIFF_JPEG, KeepMode.JPEG])
def test_keep_and_size_carry_over_to_the_new_roll(tmp_path, keep):
    w = _sidebar(tmp_path)
    w._set_keep(keep, 25)
    w.controller.set_keep.reset_mock()
    w._on_dock_event("roll_end", {})

    w._on_transport("insert")

    assert (w._settings.keep, w._settings.size_mp) == (keep, 25)
    assert (w.keep_combo.currentData(), w.size_combo.currentData()) == (keep.value, 25)
    w.controller.set_keep.assert_not_called()  # nothing resets what the controller keeps


def test_the_jpeg_only_warning_shows_again_when_a_new_roll_starts(tmp_path):
    w = _sidebar(tmp_path)
    w._set_keep(KeepMode.JPEG, 0)
    w.keep_hint.hide()
    w._on_dock_event("roll_end", {})

    w._on_transport("insert")

    assert not w.keep_hint.isHidden()
    assert w.keep_hint.property("hint") == "warning"
    assert "JPEG only" in w.keep_hint.text()


def _controller_with_rolls():
    repo = FakeRepo()
    return SimpleNamespace(session=SimpleNamespace(repo=repo), _carried_gear={}), repo


def test_the_new_roll_takes_the_gear_of_the_roll_before_it_when_its_first_frame_lands(tmp_path):
    controller, repo = _controller_with_rolls()
    old, new = str(tmp_path / "PoolDayROll2"), str(tmp_path / "PoolDayROll3")
    old_roll = rolls.recognize_folder(repo, old)
    rolls.set_roll_defaults(repo, old_roll, camera_id="nikon-f6", film_stock_id="kodak-pro-image-100", process_mode="C41")

    AppController.carry_roll_gear(controller, old, new)
    new_roll = rolls.recognize_folder(repo, new)
    AppController._seed_roll_gear(controller, new_roll, new)

    assert rolls.roll_defaults(repo, new_roll) == {"camera_id": "nikon-f6", "film_stock_id": "kodak-pro-image-100"}
    assert controller._carried_gear == {}


def test_a_roll_that_already_has_its_own_gear_keeps_it(tmp_path):
    controller, repo = _controller_with_rolls()
    old, new = str(tmp_path / "Roll 1"), str(tmp_path / "Roll 2")
    rolls.set_roll_defaults(repo, rolls.recognize_folder(repo, old), film_stock_id="kodak-gold-200")
    new_roll = rolls.recognize_folder(repo, new)
    rolls.set_roll_defaults(repo, new_roll, film_stock_id="ilford-hp5")

    AppController.carry_roll_gear(controller, old, new)
    AppController._seed_roll_gear(controller, new_roll, new)

    assert rolls.roll_defaults(repo, new_roll) == {"film_stock_id": "ilford-hp5"}


def test_a_roll_before_with_no_gear_carries_nothing(tmp_path):
    controller, repo = _controller_with_rolls()
    old, new = str(tmp_path / "Roll 1"), str(tmp_path / "Roll 2")
    rolls.recognize_folder(repo, old)

    AppController.carry_roll_gear(controller, old, new)

    assert controller._carried_gear == {}


def _state_line(dock, line):
    dock._initialized = True
    dock._dispatch(line)


@pytest.mark.parametrize(
    ("previous", "state", "pressed"),
    [
        ({"st": "IDLE"}, {"st": "INSERT"}, True),
        ({"st": "SEEK"}, {"st": "INSERTING"}, True),
        ({}, {"st": "INSERT"}, True),
        ({"st": "INSERT"}, {"st": "INSERT"}, False),
        ({"st": "INSERT"}, {"st": "SEEK"}, False),
        ({"st": "IDLE"}, {"st": "SEEK"}, False),
        ({"state": "IDLE"}, {"state": "INSERT"}, True),
        ({"st": "IDLE"}, {}, False),
    ],
)
def test_the_docks_own_insert_is_a_move_into_an_insert_state(previous, state, pressed):
    assert insert_pressed(previous, state) is pressed


class _Serial:
    def __init__(self):
        self.writes = []

    def write(self, data):
        self.writes.append(data.decode().strip())
        return len(data)

    def readline(self):
        return b""

    def reset_input_buffer(self):
        pass


def _dock(monkeypatch):
    from negpy.infrastructure.capture import lento_transport as lento_dock

    class _NoThread:
        def __init__(self, target=None, name=None, daemon=None):
            pass

        def start(self):
            pass

        def join(self, timeout=None):
            pass

    monkeypatch.setattr(lento_dock.threading, "Thread", _NoThread)
    monkeypatch.setattr(lento_dock.time, "sleep", lambda _s: None)
    serial = _Serial()
    original = serial.write

    def write(data):
        text = data.decode().strip()
        serial.pending = {"VER": "VER fw=1.0.224 model=35", "PING": "STATE link=1 st=IDLE busy=0"}.get(text.split()[0], "OK")
        return original(data)

    serial.write = write
    serial.pending = "BOOT"
    serial.readline = lambda: (serial.pending + "\r\n").encode() if serial.pending else b""
    return LentoDock(serial_obj=serial)


def test_a_state_that_moves_into_insert_reaches_the_event_callback(monkeypatch):
    dock = _dock(monkeypatch)
    seen = []
    dock.set_event_callback(seen.append)

    _state_line(dock, "STATE link=1 st=IDLE busy=0")
    _state_line(dock, "STATE link=1 st=INSERT busy=1")
    _state_line(dock, "STATE link=1 st=INSERT busy=1")

    assert [(e.kind, e.fields.get("st")) for e in seen if e.kind != "state_change"] == [("insert", "INSERT")]
    assert isinstance(seen[0], DockEvent)


def test_the_drivers_own_insert_is_not_a_button_press(monkeypatch):
    dock = _dock(monkeypatch)
    seen = []
    dock.set_event_callback(seen.append)
    _state_line(dock, "STATE link=1 st=IDLE busy=0")

    def own_insert(command, timeout=10.0):
        _state_line(dock, "STATE link=1 st=INSERT busy=1")

    dock._motion = own_insert
    dock.insert()

    assert [e for e in seen if e.kind != "state_change"] == []  # the engine's state_change events ride along
    _state_line(dock, "STATE link=1 st=IDLE busy=0")
    _state_line(dock, "STATE link=1 st=INSERT busy=1")
    assert [e.kind for e in seen if e.kind != "state_change"] == ["insert"]


def _worker_on_a_strip(monkeypatch, frames=4):
    from tests.test_capture_worker import _FilmDock, _rig, _roll

    light = _FilmDock(spacing=37.5)
    worker = _rig(monkeypatch, light)
    light.insert()
    _roll(worker, frames, expected_frames=0)
    assert worker._strip_frames == frames and len(worker._spacing.samples) == frames - 1
    return worker, light


@pytest.mark.parametrize("verb", ["insert", "eject"])
def test_a_strip_that_goes_in_or_out_starts_the_strip_count_and_the_spacing_over(qapp, monkeypatch, verb):
    worker, _light = _worker_on_a_strip(monkeypatch)

    worker.transport(verb, "")

    assert worker._strip_frames == 0
    assert worker._spacing.samples == ()


def test_the_docks_own_insert_button_starts_the_strip_count_and_the_spacing_over_too(qapp, monkeypatch):
    worker, _light = _worker_on_a_strip(monkeypatch)
    heard = []
    worker.dock_event.connect(lambda kind, fields: heard.append(kind))

    worker._on_dock_event(DockEvent("insert", "STATE st=INSERT", {"st": "INSERT"}))

    assert worker._strip_frames == 0
    assert worker._spacing.samples == ()
    assert heard == ["insert"]  # the scan panel hears it too
