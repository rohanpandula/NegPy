"""A note over the Frame tabs when the open frame carries a flag its thumbnail also shows, with the action that clears it."""

from PyQt6.QtWidgets import QVBoxLayout, QWidget

from negpy.desktop.controller import AppController
from negpy.desktop.view.styles.templates import hint_label, labeled_action
from negpy.desktop.view.styles.theme import THEME
from negpy.kernel.system.i18n import tr


class FrameFlagNote(QWidget):
    """One plain line and one action for each flag the open frame carries, hidden while it carries none. A weak crop keeps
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
        layout.addWidget(self.soft_hint)
        layout.addWidget(self.focus_is_fine_btn)

        self.focus_is_fine_btn.clicked.connect(self.controller.focus_is_fine)
        self.controller.config_updated.connect(self.sync)
        self.hide()  # until the panel has it in a layout: showing a widget with no parent opens it as a window

    def sync(self) -> None:
        """Show the note while the open frame is flagged. The flags live on the strip's assets (sync_frame_flags)."""
        state = self.controller.state
        files, index = state.uploaded_files, state.selected_file_idx
        self.setVisible(0 <= index < len(files) and bool(files[index].get("soft")))
