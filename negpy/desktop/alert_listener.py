"""Walk-away alerts on the desktop. The listener watches the controller's capture signals and posts one alert when Auto Roll ends a
roll or stops and needs the owner. A Stop that the owner pressed posts nothing."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Callable, Optional

from negpy.desktop.session import flagged_count
from negpy.kernel.system.i18n import tr
from negpy.kernel.system.logging import get_logger
from negpy.services import alerts

logger = get_logger("desktop.alert_listener")


def _quiet(slot):
    """A slot that never raises: an unhandled slot error opens an error dialog, and an alert opens none."""

    @functools.wraps(slot)
    def guarded(self, *args):
        try:
            slot(self, *args)
        except Exception:
            logger.warning("alert listener failed", exc_info=True)

    return guarded


@dataclass
class _Run:
    """One Auto Roll, from its first frame to the alert that ends it."""

    frame: int = 0  # the frame the latest request shoots
    done: int = 0  # the highest frame of this run that landed
    working: bool = False  # a capture of this run is in flight
    ending: bool = False  # the Dock reported the roll end while that capture ran


class AlertListener:
    """Posts "Roll done" when the roll ends and "Stopped" when a fault stops Auto Roll, once each per run. The owner's Stop, a Stop at the
    Dock and turning Auto Roll off end the run with no alert. Alerts and the Phone push address are read when an alert fires."""

    def __init__(self, session, post: Optional[Callable[[str, str], object]] = None) -> None:
        self._session = session
        self._post = post
        self._run: Optional[_Run] = None

    @_quiet
    def started(self, req) -> None:
        """A capture was queued. Only an Auto Roll frame belongs to a run: a frame the owner shoots by hand ends it."""
        if not req.autoroll or req.is_retake:
            self._run = None
            return
        run = self._run or _Run()
        run.frame, run.working = req.frame_number, True
        self._run = run

    @_quiet
    def finished(self, paths: list) -> None:
        run = self._run
        if run is None:
            return
        run.working = False
        if paths:
            run.done = run.frame
        if run.ending:
            self._roll_done()

    @_quiet
    def failed(self, message: str) -> None:
        """A capture raised. The worker reports a Stop as cancelled and never as an error."""
        if self._run is not None and self._run.working:
            self._stopped(message)

    @_quiet
    def dock_event(self, kind: str, fields: dict) -> None:
        run = self._run
        if run is None:
            return
        if kind == "roll_end":
            # The worker reports the roll end before the capture that ends it finishes.
            run.ending = True
            if not run.working:
                self._roll_done()
        elif kind == "advance_failed":
            if not fields.get("stopped"):
                self._stopped(tr("Film advance failed: {error}", error=fields.get("error", "")))
        elif kind in ("state_lost", "reader_stalled"):
            self._stopped(fields.get("reason", ""))
        elif kind == "scan_stop":
            self._run = None

    @_quiet
    def stopped_by_owner(self) -> None:
        """The owner pressed Stop or turned Auto Roll off. A fault that follows is not news to them."""
        self._run = None

    def _roll_done(self) -> None:
        run, self._run = self._run, None
        if run is not None and run.done and self._on():
            self._send(alerts.roll_done(run.done, flagged_count(self._session.state.uploaded_files)))

    def _stopped(self, reason: str) -> None:
        run, self._run = self._run, None
        if run is not None and self._on():
            self._send(alerts.stopped(run.frame, reason))

    def _on(self) -> bool:
        return self._session.repo.get_global_setting(alerts.SETTING_ALERTS, False) is True

    def _send(self, text: str) -> None:
        address = self._session.repo.get_global_setting(alerts.SETTING_PUSH, "")
        (self._post or alerts.post)(text, address if isinstance(address, str) else "")
