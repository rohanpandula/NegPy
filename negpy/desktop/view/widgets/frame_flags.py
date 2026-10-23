"""A note over the Frame tabs when the open frame carries a flag its thumbnail also shows, with the actions that clear it."""

from PyQt6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from negpy.desktop.controller import AppController
from negpy.desktop.view.styles.templates import hint_label, labeled_action
from negpy.desktop.view.styles.theme import THEME
from negpy.kernel.system.i18n import mark, tr

# The exposure colours as the scan panel names them, by the letter a frame's edit records them with.
_COLORS = {"R": mark("red"), "G": mark("green"), "B": mark("blue")}


def clipped_note(letters: str) -> str:
    """The colours that clipped at capture, in red, green, blue order: "Clipped: red." or "Clipped: red, blue."."""
    return tr("Clipped: {colors}.", colors=", ".join(tr(_COLORS[letter]) for letter in "RGB" if letter in letters))


def _row(hint: QLabel, *actions: QPushButton) -> QWidget:
    """A flag's line over its actions, side by side."""
    row = QWidget()
    column = QVBoxLayout(row)
    column.setContentsMargins(0, 0, 0, 0)
    column.setSpacing(THEME.space_sm)
    column.addWidget(hint)
    buttons = QHBoxLayout()
    buttons.setSpacing(THEME.space_sm)
    for action in actions:
        buttons.addWidget(action, stretch=1)
    column.addLayout(buttons)
    return row


class FrameFlagNote(QWidget):
    """One plain line and its actions for each flag the open frame carries, hidden while it carries none. A weak crop keeps
    its own hint in the Crop card, beside the crop. Another flag is one more row here and one more entry in
    widgets.marks.FRAME_BADGES, which the strip reads the same flags from."""

    def __init__(self, controller: AppController) -> None:
        super().__init__()
        self.controller = controller
        layout = QVBoxLayout(self)
        layout.setContentsMargins(THEME.space_lg, THEME.space_sm, THEME.space_lg, THEME.space_sm)
        layout.setSpacing(THEME.space_sm)

        self.soft_hint = hint_label(tr("Softer than the rest of the roll. Check focus."), "warning")
        self.focus_is_fine_btn = labeled_action(
            "fa5s.check", tr("Focus Is Fine"), tr("Keep this frame as it is and remove the amber mark from its thumbnail.")
        )
        self.soft_row = _row(self.soft_hint, self.focus_is_fine_btn)

        self.clipped_hint = hint_label("", "warning")
        self.looks_right_btn = labeled_action(
            "fa5s.check", tr("Looks Right"), tr("Keep this frame as it is and remove the amber mark from its thumbnail.")
        )
        self.clipped_row = _row(self.clipped_hint, self.looks_right_btn)

        self.failed_hint = hint_label("", "warning")
        self.try_again_btn = labeled_action("fa5s.redo", tr("Try Again"), tr("Convert this frame again."))
        self.dismiss_btn = labeled_action(
            "fa5s.times", tr("Dismiss"), tr("Leave this frame as RAW files and remove the amber mark from its thumbnail.")
        )
        self.failed_row = _row(self.failed_hint, self.try_again_btn, self.dismiss_btn)

        for row in (self.soft_row, self.clipped_row, self.failed_row):
            layout.addWidget(row)

        self.focus_is_fine_btn.clicked.connect(self.controller.focus_is_fine)
        self.looks_right_btn.clicked.connect(self.controller.clipping_looks_right)
        self.try_again_btn.clicked.connect(self.controller.retry_conversion)
        self.dismiss_btn.clicked.connect(self.controller.dismiss_conversion)
        self.controller.config_updated.connect(self.sync)
        # A flag can move with no edit: a clip result, or a conversion that ends while the frame is open.
        self.controller.session.frame_flags_changed.connect(self.sync)
        self.hide()  # until the panel has it in a layout: showing a widget with no parent opens it as a window

    def sync(self) -> None:
        """Show a row for each flag the open frame carries. The flags, and the colours or reason a note names, live on the
        strip's assets (sync_frame_flags)."""
        state = self.controller.state
        files, index = state.uploaded_files, state.selected_file_idx
        asset = files[index] if 0 <= index < len(files) else {}
        letters, reason = asset.get("clipped"), asset.get("convert_failed")
        if letters:
            self.clipped_hint.setText(clipped_note(letters))
        if reason:
            self.failed_hint.setText(tr("Conversion failed: {reason}. The RAW files stay.", reason=reason))
        rows = ((self.soft_row, asset.get("soft")), (self.clipped_row, letters), (self.failed_row, reason))
        for row, flagged in rows:
            row.setVisible(bool(flagged))
        self.setVisible(any(flagged for _, flagged in rows))
