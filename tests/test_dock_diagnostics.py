"""Dock diagnostics dialog: fake controller signals, no hardware and no network."""

from types import SimpleNamespace

import pytest
from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import QMessageBox, QWidget

from negpy.desktop.view.dock_diagnostics import DockDiagnosticsDialog, _uptime


class FakeController(QObject):
    dock_admin_requested = pyqtSignal(str, object)
    dock_admin_result = pyqtSignal(str, object)

    def __init__(self):
        super().__init__()
        self.requests: list[tuple[str, object]] = []
        self.dock_admin_requested.connect(lambda action, payload: self.requests.append((action, payload)))
        self.session = SimpleNamespace(repo=None)


class NoSignalsController:
    """A controller from before dock admin existed."""


@pytest.fixture
def controller(qapp):
    return FakeController()


@pytest.fixture
def dialog(qapp, controller):
    dlg = DockDiagnosticsDialog(controller)
    yield dlg
    dlg.close()
    dlg.deleteLater()
    qapp.processEvents()


def test_uptime_accepts_float_seconds():
    assert _uptime(17.0) == "17 s"
    assert _uptime("3600") == "1 h 0 min"


def test_stats_result_updates_readout(dialog, controller):
    controller.dock_admin_result.emit(
        "stats",
        {
            "link": "up",
            "fw": "1.2.3",
            "model": "Lento",
            "uptime": "3661",
            "seq": "42",
            "drops": "1",
            "busy": "yes",
            "temp": "31.5",
            "calibration": "ok",
            "winfill": "900",
        },
    )

    assert dialog.stat_labels["fw"].text() == "1.2.3"
    assert dialog.stat_labels["uptime"].text() == "1 h 1 min"
    assert dialog.stat_labels["busy"].text() == "Busy"
    assert dialog.stat_labels["temp"].text() == "31.5 \u00b0C"
    assert dialog.stat_labels["calibration"].text() == "ok"
    assert dialog.capacity_label.text() == "900 mm"


def test_stats_requests_only_while_visible(dialog, controller, qapp):
    assert dialog._refresh_timer.isActive() is False

    dialog.show()
    qapp.processEvents()
    assert dialog._refresh_timer.isActive()
    assert dialog._refresh_timer.interval() == 2000
    assert controller.requests == [("stats", {})]

    controller.requests.clear()
    dialog._refresh_stats()
    assert controller.requests == [("stats", {})]

    dialog.hide()
    assert dialog._refresh_timer.isActive() is False
    controller.requests.clear()
    dialog._refresh_stats()
    assert controller.requests == []


def test_speed_sliders_apply(dialog, controller):
    dialog.jog_speed.setValue(120)
    dialog.move_speed.setValue(600)
    dialog.eject_speed.setValue(900)

    dialog.speeds_apply_btn.click()

    assert controller.requests == [("speeds", {"jog": 120, "move": 600, "eject": 900})]


def test_idle_apply_carries_color_and_off(dialog, controller):
    dialog.sleep_spin.setValue(75)
    dialog.idle_off.setChecked(True)

    dialog.idle_apply_btn.click()

    assert controller.requests == [("idle", {"seconds": 75, "off": True, "rgb": None})]


def test_idle_result_updates_controls(dialog, controller):
    controller.dock_admin_result.emit("idle", {"seconds": 45, "off": False, "rgb": [10, 20, 30]})

    assert dialog.sleep_spin.value() == 45
    assert dialog.idle_off.isChecked() is False
    assert dialog._idle_rgb == (10, 20, 30)


def test_pitch_apply(dialog, controller):
    dialog.pitch_enabled.setChecked(True)
    dialog.pitch_slider.setValue(80)

    dialog.pitch_apply_btn.click()

    assert controller.requests == [("pitch", {"on": True, "pitch_mm": 80.0})]
    assert dialog.pitch_slider.isEnabled()


def test_plan_warns_and_emits(dialog, controller):
    controller.dock_admin_result.emit("stats", {"link": "up", "winfill": "300"})
    dialog.plan_frames.setValue(10)
    dialog.plan_pitch.spin.setValue(60)
    dialog._update_plan_warning()

    assert "600 mm" in dialog.plan_warning.text()
    assert "300 mm" in dialog.plan_warning.text()

    dialog.plan_apply_btn.click()
    assert controller.requests == [("plan", {"frames": 10, "pitch_mm": 60.0, "direction": 1})]

    dialog.plan_back_btn.click()
    assert controller.requests[-1] == ("plan", {"frames": 10, "pitch_mm": 60.0, "direction": -1})


def test_firmware_check_and_update(dialog, controller, monkeypatch):
    dialog.fw_check_btn.click()
    assert controller.requests[-1] == ("fw_check", {})
    assert dialog.fw_progress.isVisible() is False

    controller.dock_admin_result.emit(
        "fw_status",
        {"current": "1.0.0", "latest": "1.1.0", "notes": "Fixes jams", "state": "idle"},
    )
    assert dialog.current_fw_label.text() == "1.0.0"
    assert dialog.latest_fw_label.text() == "1.1.0"
    assert dialog.fw_notes.text() == "Fixes jams"
    assert dialog.fw_update_btn.isEnabled()

    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.Yes)
    dialog.fw_update_btn.click()
    assert controller.requests[-1] == ("fw_start", {"version": "1.1.0"})

    controller.dock_admin_result.emit("fw_status", {"state": "updating", "progress": 0.4})
    assert dialog.fw_progress.value() == 40
    assert dialog.fw_update_btn.isEnabled() is False


def test_stats_refresh_keeps_latest_firmware_disabled(dialog, controller):
    controller.dock_admin_result.emit("fw_status", {"current": "2.0", "latest": "2.0", "state": "idle"})
    assert dialog.fw_update_btn.isEnabled() is False

    controller.dock_admin_result.emit("stats", {"link": "up"})

    assert dialog.fw_update_btn.isEnabled() is False


def test_update_cancelled_does_not_emit(dialog, controller, monkeypatch):
    controller.dock_admin_result.emit("fw_status", {"current": "1.0", "latest": "2.0", "state": "idle"})
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.No)

    dialog.fw_update_btn.click()

    assert ("fw_start", {"version": "2.0"}) not in controller.requests


def test_error_disables_actions_and_shows_message(dialog, controller, qapp):
    dialog.show()
    qapp.processEvents()
    controller.dock_admin_result.emit("error", {"action": "stats", "error": "No dock"})

    assert dialog.error_label.text() == "No dock"
    assert dialog.error_label.isVisible()
    assert dialog.speeds_apply_btn.isEnabled() is False
    assert dialog.fw_check_btn.isEnabled() is False
    assert dialog.plan_apply_btn.isEnabled() is False

    controller.dock_admin_result.emit("stats", {"link": "up", "model": "Lento"})
    assert dialog.speeds_apply_btn.isEnabled() is True


def test_missing_hardware_disables_actions_and_request_is_safe(qapp):
    dlg = DockDiagnosticsDialog(NoSignalsController())
    try:
        assert dlg.speeds_apply_btn.isEnabled() is False
        assert dlg.fw_check_btn.isEnabled() is False
        dlg.show()
        qapp.processEvents()
        dlg.speeds_apply_btn.click()
        assert dlg.jog_speed.isEnabled() is False
    finally:
        dlg.close()


def test_missing_worker_link_hint_disables_actions(qapp, controller):
    controller.capture_worker = SimpleNamespace(_light=None, _light_port=None)

    dlg = DockDiagnosticsDialog(controller)
    try:
        assert dlg.speeds_apply_btn.isEnabled() is False
        dlg.show()
        qapp.processEvents()
        assert controller.requests == [("stats", {})]
    finally:
        dlg.close()


def test_controller_without_signals_does_not_crash(qapp):
    dlg = DockDiagnosticsDialog(NoSignalsController())
    try:
        dlg.show()
        qapp.processEvents()
        dlg.close()
    finally:
        dlg.deleteLater()


def test_tooltips_are_short(dialog):
    for widget in dialog.findChildren(QWidget):
        tip = widget.toolTip()
        if tip:
            assert len(tip.split()) < 20, (widget, tip)


def test_close_disconnects_result_signal(dialog, controller):
    connection_count = controller.receivers(controller.dock_admin_result)
    assert connection_count == 1

    dialog.close()

    assert controller.receivers(controller.dock_admin_result) == 0


def test_constructor_accepts_parent(qapp, controller):
    parent = QWidget()
    dlg = DockDiagnosticsDialog(controller, parent)
    try:
        assert dlg.parent() is parent
    finally:
        dlg.close()
        parent.close()
