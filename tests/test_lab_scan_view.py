from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtWidgets import QApplication, QMainWindow, QStackedWidget, QVBoxLayout, QWidget, QLineEdit

from negpy.desktop.view.lab_scan_view import LabScanView, FIELDS
from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG
from test_scanlight_sidebar import _sidebar


@pytest.fixture
def lab(qapp):
    window = QMainWindow()
    camera = _sidebar()
    controller = camera.controller
    state = SimpleNamespace(config=DEFAULT_WORKSPACE_CONFIG, current_file_hash="a", selected_file_idx=0, selected_indices=[0])
    controller.state = state
    controller.session.asset_model.visible_actual_indices_ordered.return_value = [0, 1, 2]
    controller.session.carried_corrections_kept.side_effect = nullcontext
    controller.apply_config.side_effect = lambda config, **kwargs: setattr(state, "config", config)
    window.controller = controller
    central = QWidget()
    window.setCentralWidget(central)
    window.central_layout = QVBoxLayout(central)
    window.central_stack = QStackedWidget()
    window.canvas = QWidget()
    window.central_stack.addWidget(window.canvas)
    window.central_layout.addWidget(window.central_stack)
    window.drawer = QWidget(window)
    window.right_panel = SimpleNamespace(scanlight_sidebar=camera, _active_group=2, _switch_group=MagicMock(), scan_source_btn=MagicMock())
    window._show_scan_tab = MagicMock()
    view = LabScanView(window)
    view.enter()
    yield view
    view.leave()
    window.close()
    window.deleteLater()
    qapp.processEvents()


def test_stages_reuse_live_view_and_canvas_and_restore_parent(lab):
    assert lab.window.central_stack.currentWidget() is lab.scan_page
    assert lab.live.parentWidget() is lab.scan_page
    lab.camera.lv_btn.blockSignals(True)
    lab.camera.lv_btn.setChecked(True)
    lab.camera._scanning = True
    lab.set_stage(1)
    assert lab.stage == 1
    assert lab.camera._scanning
    assert lab.camera.lv_btn.isChecked()
    assert lab.controller._follow_capture_selection is False
    assert lab.window.central_stack.currentWidget() is lab.window.canvas
    lab.adjust("wb_cyan", 1)
    assert lab.controller.state.config.exposure.wb_cyan == 0.01
    lab.sync()
    assert not lab.stop_scan.isHidden()
    lab.set_stage(0)
    assert lab.controller._follow_capture_selection is True
    lab.camera._scanning = False
    parent = lab._live_parent
    lab.leave()
    assert lab.live.parentWidget() is parent
    assert lab.window.central_stack.currentWidget() is lab.window.canvas


def test_corrections_touch_only_active_frame_and_copy_only_four_fields(lab):
    lab.set_stage(1)
    before = lab.controller.state.config
    lab.adjust("wb_cyan", 1)
    assert lab.controller.state.config.exposure.wb_cyan == 0.01
    assert lab.controller.state.config.geometry == before.geometry
    lab.session.sync_selected_settings.assert_not_called()
    lab.copy_corrections(False)
    rows = lab.session.sync_selected_settings.call_args.args[0]
    assert {field for row in rows for field in row.fields} == set(FIELDS)
    assert lab.controller.state.selected_indices == [0]
    lab.session.select_file.assert_called_once_with(1)
    lab.copy_corrections(True)
    assert lab.session.sync_selected_settings.call_args.kwargs["scope"] == "roll"


def test_keys_are_stage_scoped_and_do_not_capture_typing(lab, monkeypatch):
    monkeypatch.setattr(QApplication, "focusWidget", lambda: lab.window.canvas)
    monkeypatch.setattr(QApplication, "activeModalWidget", lambda: None)
    lab.camera.nudge_buttons[2].setEnabled(True)
    hits = []
    lab.camera.nudge_buttons[2].clicked.connect(lambda: hits.append("nudge"))
    event = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier)
    assert lab.eventFilter(lab.window.canvas, event)
    assert hits == ["nudge"]
    lab.camera._dock_busy = False
    lab.set_stage(1)
    lab.eventFilter(lab.window.canvas, event)
    assert hits == ["nudge"]
    lab.session.next_file.assert_called_once()
    text = QLineEdit(lab.window)
    monkeypatch.setattr(QApplication, "focusWidget", lambda: text)
    assert not lab.eventFilter(text, event)


def test_scan_disables_hidden_grading_shortcuts_and_correct_restores_them(lab):
    from PyQt6.QtGui import QShortcut, QKeySequence

    shortcut = QShortcut(QKeySequence("F8"), lab.window)
    lab.window.shortcut_manager = SimpleNamespace(_shortcuts=[shortcut])
    lab.sync()
    assert not shortcut.isEnabled()
    lab.set_stage(1)
    assert shortcut.isEnabled()


def test_rebound_lab_key_replaces_the_default(lab, monkeypatch):
    from negpy.desktop.view.shortcut_registry import set_current_bindings

    monkeypatch.setattr(QApplication, "focusWidget", lambda: lab.window.canvas)
    monkeypatch.setattr(QApplication, "activeModalWidget", lambda: None)
    lab.camera.nudge_buttons[2].setEnabled(True)
    hits = []
    lab.camera.nudge_buttons[2].clicked.connect(lambda: hits.append(True))
    try:
        set_current_bindings({"lab_nudge_right": "J"})
        old = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier)
        new = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_J, Qt.KeyboardModifier.NoModifier)
        assert not lab.eventFilter(lab.window.canvas, old)
        assert lab.eventFilter(lab.window.canvas, new)
        assert hits == [True]
    finally:
        set_current_bindings({})


def test_correct_exports_reuse_existing_workflows(lab):
    panel = lab.window.right_panel
    panel.show_tab_by_key = MagicMock()
    panel.export_sidebar = MagicMock()
    lab.set_stage(1)
    lab.contact_sheet.click()
    lab.controller.request_contact_sheet.assert_called_once()
    lab.show_export(intent=1)
    panel.show_tab_by_key.assert_called_once_with("export")
    panel.export_sidebar.tabs.show_tab.assert_called_once_with("file")
    panel.export_sidebar.intent_btn.setCurrentIndex.assert_called_once_with(1)
    panel.export_sidebar.intent_btn.setCurrentIndex.reset_mock()
    lab.show_export(tab="proof")
    panel.export_sidebar.tabs.show_tab.assert_called_with("proof")
    panel.export_sidebar.intent_btn.setCurrentIndex.assert_not_called()
    assert lab.stage == 1
