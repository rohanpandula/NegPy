"""Lento Dock service desk: live stats, motion setup, firmware and window planning."""

from __future__ import annotations

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QCloseEvent, QHideEvent, QShowEvent
from PyQt6.QtWidgets import (
    QColorDialog,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from negpy.desktop.view.styles import templates
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.dialog_geometry import remember_dialog_geometry
from negpy.desktop.view.widgets.sliders import CompactSlider
from negpy.kernel.system.i18n import tr

_STATS_FIELDS = (
    ("link", "Link"),
    ("fw", "Firmware"),
    ("model", "Model"),
    ("uptime", "Uptime"),
    ("seq", "Sequence"),
    ("drops", "Drops"),
    ("busy", "Busy"),
    ("temp", "Temperature"),
    ("calibration", "Calibration"),
)

_MISSING = "\u2014"


def _text(value: object) -> str:
    if value is None or value == "":
        return _MISSING
    return str(value)


def _uptime(value: object) -> str:
    try:
        seconds = int(float(str(value)))
    except (TypeError, ValueError):
        return _text(value)
    hours, rest = divmod(max(seconds, 0), 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return tr("{h} h {m} min", h=hours, m=minutes)
    if minutes:
        return tr("{m} min {s} s", m=minutes, s=secs)
    return tr("{s} s", s=secs)


def _busy(value: object) -> str:
    return tr("Busy") if str(value).strip().lower() in {"1", "yes", "true", "on"} else tr("Idle")


def _temperature(value: object) -> str:
    if value is None or value == "":
        return _MISSING
    text = str(value)
    return text if "\u00b0" in text else tr("{t} \u00b0C", t=text)


class DockDiagnosticsDialog(QDialog):
    """Everything an operator needs to diagnose or tune one dock, without blocking the UI."""

    REFRESH_MS = 2000

    def __init__(self, controller, parent=None) -> None:
        super().__init__(parent)
        self.controller = controller
        self._latest_fw = ""
        self._current_fw = ""
        self._fw_state = "idle"
        self._capacity_mm: float | None = None
        self._idle_rgb = (255, 176, 96)
        self._available = self._hardware_hint()

        self.setWindowTitle(tr("Dock diagnostics"))
        self.setMinimumWidth(560)
        self.resize(620, 560)

        root = QVBoxLayout(self)
        root.setSpacing(THEME.space_md)
        root.setContentsMargins(THEME.space_lg, THEME.space_lg, THEME.space_lg, THEME.space_lg)

        heading = QLabel(tr("Lento Dock service desk"))
        heading.setObjectName("section_title")
        root.addWidget(heading)
        self.connection_label = templates.hint_label(tr("Checking the dock connection\u2026"))
        root.addWidget(self.connection_label)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_stats_tab(), tr("Stats"))
        self.tabs.addTab(self._build_controls_tab(), tr("Controls"))
        self.tabs.addTab(self._build_firmware_tab(), tr("Firmware"))
        self.tabs.addTab(self._build_planner_tab(), tr("Window planner"))
        root.addWidget(self.tabs, 1)

        self.error_label = templates.hint_label("", kind="error")
        self.error_label.setWordWrap(True)
        self.error_label.setVisible(False)
        root.addWidget(self.error_label)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close_btn = buttons.button(QDialogButtonBox.StandardButton.Close)
        close_btn.setText(tr("Close"))
        close_btn.clicked.connect(self.reject)
        templates.pin_dialog_default(close_btn, scope=self)
        root.addWidget(buttons)

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(self.REFRESH_MS)
        self._refresh_timer.timeout.connect(self._refresh_stats)

        self._wire_controller()
        self._set_actions_enabled(self._available)

        repo = getattr(getattr(controller, "session", None), "repo", None)
        remember_dialog_geometry(self, repo, "dock_diagnostics")

    # -- tabs -----------------------------------------------------------------

    def _build_stats_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(THEME.space_sm)
        layout.addWidget(templates.section_subheader(tr("Live readout")))

        form = QFormLayout()
        form.setHorizontalSpacing(THEME.space_lg)
        form.setVerticalSpacing(THEME.space_xs)
        self.stat_labels: dict[str, QLabel] = {}
        for key, label in _STATS_FIELDS:
            value = QLabel(_MISSING)
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.stat_labels[key] = value
            form.addRow(tr(label), value)
        layout.addLayout(form)

        footer = QHBoxLayout()
        footer.addWidget(templates.hint_label(tr("Updates every 2 s while this window is open.")))
        footer.addStretch(1)
        self.stats_refresh_btn = QPushButton(tr("Refresh now"))
        self.stats_refresh_btn.clicked.connect(self._refresh_stats)
        footer.addWidget(self.stats_refresh_btn)
        layout.addLayout(footer)
        layout.addStretch(1)
        return page

    def _build_controls_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(THEME.space_sm)

        layout.addWidget(templates.section_subheader(tr("Motion")))
        self.jog_speed = self._speed_slider(tr("Jog speed"), tr("Stepper jog speed."), 60, 250, 120)
        self.move_speed = self._speed_slider(tr("Move speed"), tr("Travel speed between frames."), 300, 2000, 600)
        self.eject_speed = self._speed_slider(tr("Eject speed"), tr("Film eject speed."), 300, 2000, 900)
        layout.addWidget(self.jog_speed)
        layout.addWidget(self.move_speed)
        layout.addWidget(self.eject_speed)
        self.speeds_apply_btn = QPushButton(tr("Apply speeds"))
        self.speeds_apply_btn.setToolTip(tr("Send the three motion speeds to the dock."))
        self.speeds_apply_btn.clicked.connect(self._apply_speeds)
        layout.addWidget(self.speeds_apply_btn)

        layout.addWidget(templates.section_subheader(tr("Idle")))
        sleep_row = QHBoxLayout()
        sleep_row.addWidget(templates.field_label(tr("Sleep after")))
        self.sleep_spin = QSpinBox()
        self.sleep_spin.setRange(0, 3600)
        self.sleep_spin.setSuffix(tr(" s"))
        self.sleep_spin.setValue(120)
        self.sleep_spin.setToolTip(tr("Idle seconds before the dock sleeps."))
        sleep_row.addWidget(self.sleep_spin)
        sleep_row.addStretch(1)
        layout.addLayout(sleep_row)

        light_row = QHBoxLayout()
        light_row.addWidget(templates.field_label(tr("Idle work light")))
        self.idle_color_btn = QPushButton()
        self.idle_color_btn.setToolTip(tr("Pick the idle work-light color."))
        self.idle_color_btn.clicked.connect(self._pick_idle_color)
        light_row.addWidget(self.idle_color_btn)
        self.idle_off = templates.tool_toggle("", tr("Off while idle"), tr("Keep the panel dark between jobs."))
        light_row.addWidget(self.idle_off)
        light_row.addStretch(1)
        layout.addLayout(light_row)
        self._paint_idle_color()

        self.idle_apply_btn = QPushButton(tr("Apply idle"))
        self.idle_apply_btn.setToolTip(tr("Send sleep time and idle light."))
        self.idle_apply_btn.clicked.connect(self._apply_idle)
        layout.addWidget(self.idle_apply_btn)

        layout.addWidget(templates.section_subheader(tr("Fixed pitch")))
        self.pitch_enabled = templates.tool_toggle("", tr("Hold a fixed frame pitch"), tr("Use one spacing for every frame."))
        layout.addWidget(self.pitch_enabled)
        self.pitch_slider = CompactSlider(tr("Pitch"), 4.0, 120.0, 1.0, unit=" mm", precision=1)
        self.pitch_slider.setValue(65.0)
        self.pitch_slider.setToolTip(tr("Frame spacing in millimetres."))
        layout.addWidget(self.pitch_slider)
        self._toggle_pitch()
        self.pitch_enabled.toggled.connect(self._toggle_pitch)
        self.pitch_apply_btn = QPushButton(tr("Apply pitch"))
        self.pitch_apply_btn.setToolTip(tr("Send fixed-pitch mode and spacing."))
        self.pitch_apply_btn.clicked.connect(self._apply_pitch)
        layout.addWidget(self.pitch_apply_btn)
        layout.addStretch(1)
        return page

    def _build_firmware_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(THEME.space_sm)
        layout.addWidget(templates.section_subheader(tr("Firmware")))

        form = QFormLayout()
        form.setHorizontalSpacing(THEME.space_lg)
        form.setVerticalSpacing(THEME.space_xs)
        self.current_fw_label = QLabel(_MISSING)
        self.latest_fw_label = QLabel(_MISSING)
        form.addRow(tr("Current version"), self.current_fw_label)
        form.addRow(tr("Latest version"), self.latest_fw_label)
        layout.addLayout(form)

        self.fw_notes = QLabel(_MISSING)
        self.fw_notes.setWordWrap(True)
        self.fw_notes.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(templates.hint_label(tr("Release notes")))
        layout.addWidget(self.fw_notes)

        row = QHBoxLayout()
        self.fw_check_btn = QPushButton(tr("Check for updates"))
        self.fw_check_btn.setToolTip(tr("Ask the service host for the latest release."))
        self.fw_check_btn.clicked.connect(self._check_firmware)
        row.addWidget(self.fw_check_btn)
        self.fw_update_btn = QPushButton(tr("Update firmware"))
        self.fw_update_btn.setToolTip(tr("Flash the latest version onto the dock."))
        self.fw_update_btn.clicked.connect(self._update_firmware)
        self.fw_update_btn.setEnabled(False)
        row.addWidget(self.fw_update_btn)
        row.addStretch(1)
        layout.addLayout(row)

        self.fw_progress = QProgressBar()
        self.fw_progress.setRange(0, 100)
        self.fw_progress.setValue(0)
        self.fw_progress.setTextVisible(True)
        self.fw_progress.setVisible(False)
        layout.addWidget(self.fw_progress)
        layout.addStretch(1)
        return page

    def _build_planner_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(THEME.space_sm)
        layout.addWidget(templates.section_subheader(tr("Window planner")))

        self.capacity_label = QLabel(_MISSING)
        self.capacity_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(templates.field_label(tr("Remaining capacity")))
        layout.addWidget(self.capacity_label)

        form = QFormLayout()
        form.setHorizontalSpacing(THEME.space_lg)
        form.setVerticalSpacing(THEME.space_xs)
        self.plan_frames = QSpinBox()
        self.plan_frames.setRange(1, 99)
        self.plan_frames.setValue(6)
        self.plan_frames.setToolTip(tr("Frames to include in this window."))
        form.addRow(tr("Requested frames"), self.plan_frames)
        self.plan_pitch = CompactSlider(tr("Pitch"), 4.0, 120.0, 1.0, unit=" mm", precision=1)
        self.plan_pitch.setValue(65.0)
        self.plan_pitch.setToolTip(tr("Frame spacing in millimetres."))
        form.addRow(self.plan_pitch)
        layout.addLayout(form)
        self.plan_frames.valueChanged.connect(self._update_plan_warning)
        self.plan_pitch.valueChanged.connect(self._update_plan_warning)

        self.plan_warning = templates.hint_label("")
        self.plan_warning.setWordWrap(True)
        layout.addWidget(self.plan_warning)

        self.plan_apply_btn = QPushButton(tr("Send plan"))
        self.plan_apply_btn.setToolTip(tr("Ask the dock to move by this window."))
        self.plan_apply_btn.clicked.connect(self._apply_plan)
        self.plan_back_btn = QPushButton(tr("Rewind"))
        self.plan_back_btn.setToolTip(tr("Move back by the same distance."))
        self.plan_back_btn.clicked.connect(self._rewind_plan)
        buttons = QHBoxLayout()
        buttons.addWidget(self.plan_apply_btn)
        buttons.addWidget(self.plan_back_btn)
        layout.addLayout(buttons)
        layout.addStretch(1)
        self._update_plan_warning()
        return page

    # -- construction helpers -------------------------------------------------

    def _speed_slider(self, label: str, tooltip: str, low: float, high: float, value: float) -> CompactSlider:
        slider = CompactSlider(label, low, high, 10.0, unit="", precision=0)
        slider.setValue(value)
        slider.setToolTip(tooltip)
        return slider

    def _wire_controller(self) -> None:
        result = getattr(self.controller, "dock_admin_result", None)
        if result is not None:
            result.connect(self._on_result)
        self.finished.connect(self._stop_timer)
        self.finished.connect(self._unwire_controller)

    def _unwire_controller(self) -> None:
        result = getattr(self.controller, "dock_admin_result", None)
        if result is not None:
            try:
                result.disconnect(self._on_result)
            except TypeError:
                pass

    def _hardware_hint(self) -> bool:
        if getattr(self.controller, "dock_admin_requested", None) is None:
            return False
        worker = getattr(self.controller, "capture_worker", None)
        if worker is None:
            return True
        return getattr(worker, "_light", None) is not None or getattr(worker, "_light_port", None) is not None

    # -- lifecycle ------------------------------------------------------------

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._refresh_timer.start()
        self._refresh_stats()

    def hideEvent(self, event: QHideEvent) -> None:
        self._refresh_timer.stop()
        super().hideEvent(event)

    def _stop_timer(self, _result: int) -> None:
        self._refresh_timer.stop()

    def closeEvent(self, event: QCloseEvent) -> None:
        self._stop_timer(0)
        self._unwire_controller()
        super().closeEvent(event)

    # -- requests -------------------------------------------------------------

    def _request(self, kind: str, payload: object | None = None, force: bool = False) -> None:
        signal = getattr(self.controller, "dock_admin_requested", None)
        if signal is None or (not self._available and not force):
            return
        self.error_label.setVisible(False)
        signal.emit(kind, {} if payload is None else payload)

    def _refresh_stats(self) -> None:
        if self.isVisible():
            self._request("stats", force=True)

    def _apply_speeds(self) -> None:
        self._request(
            "speeds",
            {
                "jog": round(self.jog_speed.value()),
                "move": round(self.move_speed.value()),
                "eject": round(self.eject_speed.value()),
            },
        )

    def _apply_idle(self) -> None:
        off = self.idle_off.isChecked()
        self._request(
            "idle",
            {"seconds": self.sleep_spin.value(), "off": off, "rgb": None if off else list(self._idle_rgb)},
        )

    def _apply_pitch(self) -> None:
        self._request("pitch", {"on": self.pitch_enabled.isChecked(), "pitch_mm": self.pitch_slider.value()})

    def _check_firmware(self) -> None:
        self.fw_check_btn.setEnabled(False)
        self.fw_progress.setVisible(True)
        self.fw_progress.setRange(0, 0)
        self._request("fw_check")

    def _update_firmware(self) -> None:
        if not self._latest_fw:
            return
        if (
            QMessageBox.question(
                self,
                tr("Update firmware"),
                tr("Flash firmware {version}? Keep the dock powered.", version=self._latest_fw),
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        self.fw_progress.setVisible(True)
        self.fw_progress.setRange(0, 100)
        self.fw_progress.setValue(0)
        self.fw_update_btn.setEnabled(False)
        self._request("fw_start", {"version": self._latest_fw})

    def _apply_plan(self) -> None:
        self._request(
            "plan",
            {"frames": self.plan_frames.value(), "pitch_mm": self.plan_pitch.value(), "direction": 1},
        )

    def _rewind_plan(self) -> None:
        self._request(
            "plan",
            {"frames": self.plan_frames.value(), "pitch_mm": self.plan_pitch.value(), "direction": -1},
        )

    # -- results --------------------------------------------------------------

    def _on_result(self, action: str, payload: object) -> None:
        if action == "error":
            self._on_error(payload)
            return
        self._set_actions_enabled(True)
        data = payload if isinstance(payload, dict) else {}
        if action == "stats":
            self._apply_stats(data)
        elif action == "speeds":
            self._apply_speeds_result(data)
        elif action == "idle":
            self._apply_idle_result(data)
        elif action == "pitch":
            self._apply_pitch_result(data)
        elif action in {"fw_check", "fw_start", "fw_status"}:
            self._apply_fw_status(data)
        elif action == "plan":
            self._apply_plan_result(data)

    def _apply_stats(self, data: dict) -> None:
        self.connection_label.setText(
            tr("Connected to {model}.", model=_text(data.get("model"))) if data.get("link") else tr("Dock link ready.")
        )
        for key, _label in _STATS_FIELDS:
            value = data.get(key)
            if key == "uptime":
                text = _uptime(value)
            elif key == "busy":
                text = _busy(value)
            elif key == "temp":
                text = _temperature(value)
            else:
                text = _text(value)
            self.stat_labels[key].setText(text)
        capacity = data.get("winfill", data.get("winfill_mm"))
        if capacity is not None:
            try:
                self._capacity_mm = float(capacity)
            except (TypeError, ValueError):
                self._capacity_mm = None
            self.capacity_label.setText(_MISSING if self._capacity_mm is None else tr("{mm:.0f} mm", mm=self._capacity_mm))
            self._update_plan_warning()

    def _apply_speeds_result(self, data: dict) -> None:
        for key, slider in (("jog", self.jog_speed), ("move", self.move_speed), ("eject", self.eject_speed)):
            if isinstance(data.get(key), (int, float)):
                slider.setValue(float(data[key]))

    def _apply_idle_result(self, data: dict) -> None:
        if isinstance(data.get("seconds"), (int, float)):
            self.sleep_spin.setValue(round(float(data["seconds"])))
        if "off" in data:
            self.idle_off.setChecked(bool(data["off"]))
        rgb = data.get("rgb")
        if isinstance(rgb, (list, tuple)) and len(rgb) == 3:
            self._idle_rgb = tuple(max(0, min(255, round(float(v)))) for v in rgb)
            self._paint_idle_color()

    def _apply_pitch_result(self, data: dict) -> None:
        if "on" in data:
            self.pitch_enabled.setChecked(bool(data["on"]))
        if isinstance(data.get("pitch_mm"), (int, float)):
            self.pitch_slider.setValue(float(data["pitch_mm"]))

    def _apply_fw_status(self, data: dict) -> None:
        state = str(data.get("state", ""))
        current = _text(data.get("current"))
        latest = _text(data.get("latest"))
        self.current_fw_label.setText(current)
        self.latest_fw_label.setText(latest)
        if data.get("notes"):
            self.fw_notes.setText(str(data["notes"]))
        self._latest_fw = "" if latest == _MISSING else latest
        self._current_fw = "" if current == _MISSING else current
        self._fw_state = state
        self.fw_check_btn.setEnabled(True)
        self._sync_fw_buttons()
        if "progress" in data:
            self.fw_progress.setVisible(True)
            self.fw_progress.setRange(0, 100)
            try:
                self.fw_progress.setValue(round(float(data["progress"]) * 100))
            except (TypeError, ValueError):
                self.fw_progress.setValue(0)
        if state == "updating":
            self.fw_progress.setVisible(True)
            self.fw_progress.setRange(0, 100)
            self._sync_fw_buttons()
        if state in {"idle", "done"} and "progress" not in data:
            self.fw_progress.setVisible(False)
        if state == "done":
            self.fw_progress.setVisible(True)
            self.fw_progress.setValue(100)
        if data.get("error"):
            self._show_error(str(data["error"]))

    def _apply_plan_result(self, data: dict) -> None:
        frames = data.get("frames", data.get("capacity_frames"))
        if isinstance(frames, (int, float)):
            self.plan_frames.setValue(max(1, min(99, round(float(frames)))))
        capacity = data.get("capacity_mm", data.get("winfill"))
        if isinstance(capacity, (int, float)):
            self._capacity_mm = float(capacity)
            self.capacity_label.setText(tr("{mm:.0f} mm", mm=self._capacity_mm))
        moved = data.get("moved_mm")
        if isinstance(moved, (int, float)) and moved:
            self.plan_warning.setText(tr("Moved {mm:.0f} mm.", mm=abs(float(moved))))
            return
        need = data.get("need_mm")
        if isinstance(need, (int, float)):
            self.plan_warning.setText(tr("This plan needs {mm:.0f} mm of travel.", mm=float(need)))
        elif data.get("warning"):
            self.plan_warning.setText(str(data["warning"]))
        self._update_plan_warning()

    def _on_error(self, payload: object) -> None:
        data = payload if isinstance(payload, dict) else {}
        message = str(data.get("error") or data.get("message") or tr("The dock did not answer."))
        self._show_error(message)
        self.connection_label.setText(tr("Dock unavailable."))
        self._set_actions_enabled(False)
        self.fw_progress.setVisible(False)

    def _show_error(self, message: str) -> None:
        self.error_label.setText(message)
        self.error_label.setVisible(True)

    # -- widget state ---------------------------------------------------------

    def _paint_idle_color(self) -> None:
        color = QColor(*self._idle_rgb)
        border = THEME.border_color
        self.idle_color_btn.setStyleSheet(
            f"background: {color.name()}; border: 1px solid {border}; border-radius: 4px; min-width: 72px; min-height: 20px;"
        )

    def _pick_idle_color(self) -> None:
        color = QColorDialog.getColor(QColor(*self._idle_rgb), self, tr("Idle work-light color"))
        if color.isValid():
            self._idle_rgb = (color.red(), color.green(), color.blue())
            self._paint_idle_color()

    def _toggle_pitch(self) -> None:
        self.pitch_slider.setEnabled(self.pitch_enabled.isChecked())

    def _sync_fw_buttons(self) -> None:
        has_update = bool(self._latest_fw) and self._latest_fw != self._current_fw
        self.fw_update_btn.setEnabled(self._available and has_update and self._fw_state != "updating")

    def _update_plan_warning(self) -> None:
        if self._capacity_mm is None:
            self.plan_warning.setText(tr("Capacity is unknown until the dock reports it."))
            return
        needed = self.plan_frames.value() * self.plan_pitch.value()
        if needed > self._capacity_mm:
            self.plan_warning.setText(
                tr("Plan needs {need:.0f} mm but only {capacity:.0f} mm remains.", need=needed, capacity=self._capacity_mm)
            )
        else:
            self.plan_warning.setText(tr("Plan fits with {mm:.0f} mm to spare.", mm=self._capacity_mm - needed))

    def _set_actions_enabled(self, enabled: bool) -> None:
        self._available = enabled
        for widget in (
            self.jog_speed,
            self.move_speed,
            self.eject_speed,
            self.speeds_apply_btn,
            self.sleep_spin,
            self.idle_color_btn,
            self.idle_off,
            self.idle_apply_btn,
            self.pitch_enabled,
            self.pitch_slider,
            self.pitch_apply_btn,
            self.fw_check_btn,
            self.fw_update_btn,
            self.plan_frames,
            self.plan_pitch,
            self.plan_apply_btn,
        ):
            widget.setEnabled(enabled)
        if enabled:
            self._toggle_pitch()
        self._sync_fw_buttons()
        label = tr("Dock ready.") if enabled else tr("Dock unavailable. Actions are disabled.")
        self.connection_label.setText(label)
