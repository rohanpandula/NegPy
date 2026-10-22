"""Two-stage lab workspace, reusing the live camera, canvas and filmstrip."""

from dataclasses import replace
from functools import partial

from PyQt6.QtCore import QEvent, QObject, Qt, QTimer
from PyQt6.QtGui import QKeySequence
from PyQt6.QtWidgets import (
    QApplication,
    QAbstractSpinBox,
    QComboBox,
    QHBoxLayout,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from negpy.desktop.settings_catalog import rows_for_fields
from negpy.desktop.view.shortcut_registry import key_for
from negpy.desktop.view.styles.templates import hint_label, labeled_action
from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG
from negpy.kernel.system.i18n import tr

FIELDS = ("density", "wb_cyan", "wb_magenta", "wb_yellow")


class LabScanView(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.controller = window.controller
        self.session = self.controller.session
        self.camera = window.right_panel.scanlight_sidebar
        self.live = self.camera.lv_window
        self.active = False
        self.stage = 0
        self._main_shortcuts = {}
        self.header = QWidget()
        row = QHBoxLayout(self.header)
        row.addWidget(hint_label(tr("Lab Scan View")))
        self.scan_stage = labeled_action("fa5s.camera", tr("1 · Scan"), tr("Frame and capture the roll"))
        self.correct_stage = labeled_action("fa5s.sliders-h", tr("2 · Correct"), tr("Correct the captured frames in this roll or session"))
        for index, button in enumerate((self.scan_stage, self.correct_stage)):
            button.setCheckable(True)
            button.clicked.connect(lambda _checked=False, index=index: self.set_stage(index))
            row.addWidget(button)
        self.scope_label = hint_label("")
        row.addWidget(self.scope_label, 1)
        self.stop_scan = labeled_action("fa5s.stop", tr("Stop"), tr("Stop film movement and cancel queued scans"))
        self.stop_scan.clicked.connect(self.camera.stop_btn.click)
        row.addWidget(self.stop_scan)
        self.contact_sheet = labeled_action(
            "fa5s.th",
            tr("Contact sheet…"),
            tr("Preview and export this roll with simulated film edges based on its film-stock metadata"),
        )
        self.contact_sheet.clicked.connect(self.controller.request_contact_sheet)
        row.addWidget(self.contact_sheet)
        self.export_button = labeled_action("fa5s.file-export", tr("Export…"), tr("Choose the purpose of the exported files"))
        export_menu = QMenu(self.export_button)
        for label, intent in ((tr("Finished photos…"), 0), (tr("Flat masters for grading…"), 1), (tr("Linear scan data…"), 2)):
            export_menu.addAction(label).triggered.connect(lambda _checked=False, intent=intent: self.show_export(intent=intent))
        export_menu.addSeparator()
        export_menu.addAction(tr("Export presets…")).triggered.connect(lambda: self.show_export(intent=0, tab="presets"))
        export_menu.addAction(tr("Soft proof…")).triggered.connect(lambda: self.show_export(tab="proof"))
        export_menu.addAction(tr("Film stock for contact sheet…")).triggered.connect(self.show_film_stock)
        self.export_button.setMenu(export_menu)
        row.addWidget(self.export_button)
        back = labeled_action("fa5s.arrow-left", tr("Back to NegPy"), tr("Leave Lab Scan View"))
        back.clicked.connect(self.leave)
        row.addWidget(back)
        window.central_layout.insertWidget(0, self.header)
        self.header.hide()

        self.scan_page = QWidget()
        self.scan_layout = QVBoxLayout(self.scan_page)
        self.transport = QWidget()
        controls = QHBoxLayout(self.transport)
        self.transport_buttons = []
        for label, original in (
            (tr("Previous frame"), self.camera.prev_btn),
            ("−1 mm", self.camera.nudge_buttons[0]),
            ("−0.1 mm", self.camera.nudge_buttons[1]),
            ("+0.1 mm", self.camera.nudge_buttons[2]),
            ("+1 mm", self.camera.nudge_buttons[3]),
            (tr("Next frame"), self.camera.next_btn),
            (tr("Align"), self.camera.align_btn),
            (tr("Stop"), self.camera.stop_btn),
        ):
            button = labeled_action("", label, original.toolTip())
            button.clicked.connect(original.click)
            controls.addWidget(button)
            self.transport_buttons.append((button, original))
        self.scan_layout.addWidget(self.transport)
        self.scan_hint = hint_label("")
        self.scan_layout.addWidget(self.scan_hint)
        self.scan_actions = {
            "lab_nudge_left": self.camera.nudge_buttons[1].click,
            "lab_nudge_right": self.camera.nudge_buttons[2].click,
            "lab_nudge_left_coarse": self.camera.nudge_buttons[0].click,
            "lab_nudge_right_coarse": self.camera.nudge_buttons[3].click,
            "lab_previous_film": self.camera.prev_btn.click,
            "lab_next_film": self.camera.next_btn.click,
            "lab_capture": self.live.scan_btn.click,
            "lab_stop": self.camera.stop_btn.click,
        }
        self.correct_actions = {"lab_previous_scan": self.session.prev_file, "lab_next_scan": self.session.next_file}
        for field, name in zip(FIELDS, ("density", "cyan", "magenta", "yellow")):
            self.correct_actions[f"lab_{name}_up"] = partial(self.adjust, field, 1)
            self.correct_actions[f"lab_{name}_down"] = partial(self.adjust, field, -1)
        window.central_stack.addWidget(self.scan_page)

        self.corrections = QWidget()
        correction_row = QHBoxLayout(self.corrections)
        self.values = {}
        self.key_labels = {}
        for field, name, keys in zip(
            FIELDS, (tr("Density"), tr("Cyan"), tr("Magenta"), tr("Yellow")), ("Q / A", "W / S", "E / D", "R / F")
        ):
            column = QVBoxLayout()
            label = hint_label(f"{name}  ·  {keys}")
            self.key_labels[field] = (label, name)
            column.addWidget(label)
            steps = QHBoxLayout()
            minus = labeled_action("", "−", tr("Decrease by one step"))
            plus = labeled_action("", "+", tr("Increase by one step"))
            value = hint_label("")
            value.setAlignment(Qt.AlignmentFlag.AlignCenter)
            minus.clicked.connect(lambda _checked=False, field=field: self.adjust(field, -1))
            plus.clicked.connect(lambda _checked=False, field=field: self.adjust(field, 1))
            steps.addWidget(minus)
            steps.addWidget(value, 1)
            steps.addWidget(plus)
            column.addLayout(steps)
            correction_row.addLayout(column, 1)
            self.values[field] = value
        actions = QVBoxLayout()
        self.copy_next = labeled_action("", tr("Copy to next"), tr("Copy only CMY and density to the next frame"))
        self.apply_roll = labeled_action(
            "", tr("Apply to roll / session"), tr("Copy only CMY and density to every visible frame in this roll or session")
        )
        self.reset = labeled_action("", tr("Reset corrections"), tr("Reset only this frame's CMY and density"))
        self.copy_next.clicked.connect(lambda: self.copy_corrections(False))
        self.apply_roll.clicked.connect(lambda: self.copy_corrections(True))
        self.reset.clicked.connect(self.reset_corrections)
        for button in (self.copy_next, self.apply_roll, self.reset):
            actions.addWidget(button)
        correction_row.addLayout(actions)
        window.central_layout.addWidget(self.corrections)
        self.corrections.hide()
        self.timer = QTimer(self)
        self.timer.setInterval(150)
        self.timer.timeout.connect(self.sync)

    def enter(self):
        if self.active:
            return
        self.active = True
        QApplication.instance().installEventFilter(self)
        self._correction_context = self.session.carried_corrections_kept()
        self._correction_context.__enter__()
        self._previous_group = self.window.right_panel._active_group
        self._previous_follow_capture = self.controller._follow_capture_selection
        self._drawer_visible = self.window.drawer.isVisible()
        self._previous_page = self.window.central_stack.currentWidget()
        self._live_parent, self._live_flags = self.live.parentWidget(), self.live.windowFlags()
        self._live_geometry = self.live.saveGeometry()
        self._live_was_on = self.camera.lv_btn.isChecked()
        self.live.setParent(self.scan_page, Qt.WindowType.Widget)
        self.scan_layout.insertWidget(0, self.live, 1)
        self.header.show()
        self.timer.start()
        self.set_stage(0)

    def set_stage(self, stage):
        if not self.active:
            return
        self.stage = stage
        self.controller._follow_capture_selection = stage == 0
        if stage == 1:
            self.controller._pending_scanned_file = None
        self.scan_stage.setChecked(stage == 0)
        self.correct_stage.setChecked(stage == 1)
        self.corrections.setVisible(stage == 1)
        self.contact_sheet.setVisible(stage == 1)
        self.export_button.setVisible(stage == 1)
        if stage == 0:
            self.window.central_stack.setCurrentWidget(self.scan_page)
            self.window._show_scan_tab()
            self.window.right_panel.scan_source_btn.setCurrentIndex(1)
            if self.camera.lv_btn.isEnabled():
                self.camera.lv_btn.setChecked(True)
            self.live.show()
        else:
            self.window.central_stack.setCurrentWidget(self.window.canvas)
            self.window.drawer.hide()
        self.sync()

    def show_export(self, *, intent=None, tab="file"):
        panel = self.window.right_panel
        panel.show_tab_by_key("export")
        panel.export_sidebar.tabs.show_tab(tab)
        if intent is not None:
            panel.export_sidebar.intent_btn.setCurrentIndex(intent)
        self.window.drawer.show()

    def show_film_stock(self):
        self.window.right_panel.show_gear_section_by_key("items")
        self.window.drawer.show()

    def leave(self):
        if not self.active:
            return
        if self.camera._scanning or self.camera._dock_busy:
            self.camera._on_transport("stop")
        self.active = False
        self.controller._follow_capture_selection = self._previous_follow_capture
        QApplication.instance().removeEventFilter(self)
        self._gate_main_shortcuts()
        self._correction_context.__exit__(None, None, None)
        self.timer.stop()
        self.header.hide()
        self.corrections.hide()
        self.scan_layout.removeWidget(self.live)
        self.live.setParent(self._live_parent, self._live_flags)
        self.live.restoreGeometry(self._live_geometry)
        self.window.central_stack.setCurrentWidget(self._previous_page)
        self.window.right_panel._switch_group(self._previous_group)
        self.window.drawer.setVisible(self._drawer_visible)
        self.camera.lv_btn.setChecked(self._live_was_on)
        self.live.setVisible(self._live_was_on)

    def sync(self):
        self._gate_main_shortcuts()
        state = self.controller.state
        indices = self.session.asset_model.visible_actual_indices_ordered()
        self.contact_sheet.setEnabled(bool(indices))
        self.export_button.setEnabled(bool(indices))
        self.scope_label.setText(tr("Current roll / session · {count} frames", count=len(indices)))
        self.stop_scan.setVisible(self.camera._scanning or self.camera._dock_busy)
        for button, original in self.transport_buttons:
            button.setEnabled(original.isEnabled())
        self.transport.setVisible(bool(self.camera._dock_model))
        editable = bool(state.current_file_hash) and state.selected_file_idx in indices
        self.corrections.setEnabled(editable)
        self.copy_next.setEnabled(editable and indices.index(state.selected_file_idx) < len(indices) - 1)
        self.apply_roll.setText(tr("Apply to {count} frames", count=len(indices)))
        for field, name in zip(FIELDS, ("density", "cyan", "magenta", "yellow")):
            label, caption = self.key_labels[field]
            label.setText(f"{caption}  ·  {key_for(f'lab_{name}_up')} / {key_for(f'lab_{name}_down')}")
        self.scan_hint.setText(
            tr(
                "Nudge {fine} · 1 mm {coarse} · Scan {scan} · Stop {stop}",
                fine=f"{key_for('lab_nudge_left')} / {key_for('lab_nudge_right')}",
                coarse=f"{key_for('lab_nudge_left_coarse')} / {key_for('lab_nudge_right_coarse')}",
                scan=key_for("lab_capture"),
                stop=key_for("lab_stop"),
            )
        )
        for field, label in self.values.items():
            offset = getattr(state.config.exposure, field) - getattr(DEFAULT_WORKSPACE_CONFIG.exposure, field)
            label.setText(f"{offset * 100:+.0f}")

    def _gate_main_shortcuts(self):
        # An embedded live view shares the main window; grading keys must not edit a hidden scan.
        if self.active and self.stage == 0:
            manager = getattr(self.window, "shortcut_manager", None)
            for shortcut in manager._shortcuts if manager is not None else ():
                self._main_shortcuts.setdefault(shortcut, shortcut.isEnabled())
                shortcut.setEnabled(False)
        else:
            for shortcut, enabled in self._main_shortcuts.items():
                shortcut.setEnabled(enabled)
            self._main_shortcuts.clear()

    def _apply(self, changes):
        if not self.active or self.stage != 1 or not self.controller.state.current_file_hash:
            return
        config = self.controller.state.config
        with self.session.carried_corrections_kept():
            self.controller.apply_config(replace(config, exposure=replace(config.exposure, **changes)), persist=True)
        self.sync()

    def adjust(self, field, direction):
        value = getattr(self.controller.state.config.exposure, field)
        low, high = (0.0, 2.0) if field == "density" else (-1.0, 1.0)
        self._apply({field: max(low, min(high, round(value + direction * 0.01, 4)))})

    def reset_corrections(self):
        self._apply({field: getattr(DEFAULT_WORKSPACE_CONFIG.exposure, field) for field in FIELDS})

    def copy_corrections(self, whole_roll):
        state = self.controller.state
        indices = self.session.asset_model.visible_actual_indices_ordered()
        if state.selected_file_idx not in indices:
            return
        next_index = indices.index(state.selected_file_idx) + 1
        if not whole_roll and next_index >= len(indices):
            return
        selected = state.selected_indices
        try:
            if not whole_roll:
                state.selected_indices = [indices[next_index]]
            self.session.sync_selected_settings(rows_for_fields(FIELDS), scope="roll" if whole_roll else "selection")
        finally:
            state.selected_indices = selected
        if not whole_roll:
            self.session.select_file(indices[next_index])
        self.sync()

    def eventFilter(self, obj, event):
        if not getattr(self, "active", False) or event.type() not in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress):
            return False
        focus = QApplication.focusWidget()
        if QApplication.activeModalWidget() or not isinstance(focus, QWidget) or focus.window() is not self.window:
            return False
        pressed = QKeySequence(event.keyCombination())
        stop = self.stage == 0 and pressed == QKeySequence(key_for("lab_stop"))
        if isinstance(focus, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox, QComboBox)) and not stop:
            return False
        actions = self.scan_actions if self.stage == 0 else self.correct_actions
        action = next((run for name, run in actions.items() if key_for(name) and QKeySequence(key_for(name)) == pressed), None)
        if action is None:
            return False
        event.accept()
        if event.type() == QEvent.Type.KeyPress and (self.stage == 1 or not event.isAutoRepeat()):
            action()
        return True
