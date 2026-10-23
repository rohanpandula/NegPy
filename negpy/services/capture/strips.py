"""Where each frame of a capture roll sits on its strip, so that Rescan can find a frame again."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Optional

from negpy.services.export.templating import parse_capture_stem

# A TIFF or a JPEG is a frame that Keep made: its camera files are gone, and with them the shot to repeat.
_KEPT_AS = (".tif", ".tiff", ".jpg", ".jpeg")


def capture_frame(path: str, folder: str, roll: str) -> Optional[int]:
    """The frame number of the camera file at *path* when it belongs to *roll* in *folder*, else None."""
    stem, extension = os.path.splitext(os.path.basename(path))
    if extension.lower() in _KEPT_AS or not _same(os.path.dirname(path), folder):
        return None
    name, number = parse_capture_stem(stem)
    return number if name.casefold() == roll.casefold() else None


def _same(a: str, b: str) -> bool:
    return os.path.normcase(os.path.normpath(a)) == os.path.normcase(os.path.normpath(b))


@dataclass
class StripLog:
    """The strips of one roll. `strip` is the one in the gate, or the next to come. `slots` gives each frame shot the strip it
    was on and its place there, counted as the Dock counts: 1 for the first frame after Insert."""

    strip: int = 1
    slots: dict[int, tuple[int, int]] = field(default_factory=dict)

    def shot(self, frame: int, index: int) -> None:
        self.slots[frame] = (self.strip, index)

    def inserted(self, frame: Optional[int] = None) -> None:
        """A strip went into the gate: the one that *frame* was shot on, else a new one when this one already holds a frame."""
        if frame in self.slots:
            self.strip = self.slots[frame][0]
        elif any(strip == self.strip for strip, _ in self.slots.values()):
            self.strip = max(strip for strip, _ in self.slots.values()) + 1

    def where(self, frame: int) -> Optional[tuple[int, int]]:
        return self.slots.get(frame)

    def to_json(self) -> dict[str, Any]:
        return {"strip": self.strip, "slots": {str(frame): list(slot) for frame, slot in self.slots.items()}}

    @classmethod
    def from_json(cls, data: Any) -> "StripLog":
        """The log read back. Anything that is not a log reads as an empty one."""
        try:
            return cls(int(data["strip"]), {int(frame): (int(strip), int(index)) for frame, (strip, index) in data["slots"].items()})
        except (KeyError, TypeError, ValueError, AttributeError):
            return cls()
