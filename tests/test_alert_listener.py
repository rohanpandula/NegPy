"""Walk-away alerts on the desktop: Auto Roll posts one alert when the roll ends or a fault stops it, and a Stop the owner
pressed posts nothing. The worker, the controller and the listener run as the app joins them; no sender touches the OS or the
network."""

import gc
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from conftest import FakeRepo

from negpy.desktop.alert_listener import AlertListener
from negpy.desktop.controller import AppController
from negpy.desktop.session import AppState, DesktopSessionManager, flagged_count, needs_a_look
from negpy.desktop.view.widgets import marks
from negpy.desktop.workers import capture_worker
from negpy.desktop.workers.capture_worker import CaptureRequest, CaptureWorker
from negpy.services import alerts
from negpy.services.capture.service import CaptureError
from negpy.services.rendering.preview_manager import PreviewManager

PUSH = "https://ntfy.sh/my-topic"
OK = SimpleNamespace(paths=["r", "g", "b"])


def not_centered(frame: int) -> str:
    return f"Frame {frame} could not be centered. Check the framing, then start Scan to resume."


def shot(frame: int, **fields) -> CaptureRequest:
    fields.setdefault("autoroll", True)
    return CaptureRequest("Roll", frame, "", (116, 205, 70), **fields)


class Rig:
    """A listener over a session whose settings and Film Strip the test chooses, and the alerts it posted."""

    def __init__(self, *, on=True, push=PUSH, files=()):
        settings = {}
        if on is not None:
            settings[alerts.SETTING_ALERTS] = on
        if push is not None:
            settings[alerts.SETTING_PUSH] = push
        self.session = SimpleNamespace(repo=FakeRepo(**settings), state=SimpleNamespace(uploaded_files=list(files)))
        self.posts: list[tuple[str, str]] = []
        self.listener = AlertListener(self.session, post=lambda text, address: self.posts.append((text, address)))

    def frame(self, number: int) -> None:
        """Auto Roll shoots one frame."""
        self.listener.started(shot(number))
        self.listener.finished([f"Roll_Frame{number:03d}_{c}.ARW" for c in "RGB"])

    def frames(self, last: int) -> None:
        for number in range(1, last + 1):
            self.frame(number)

    @property
    def texts(self) -> list[str]:
        return [text for text, _ in self.posts]


# --- the roll ends --------------------------------------------------------------------------------------------


def test_a_roll_that_ends_posts_once_with_its_frames_and_the_frames_that_need_a_look():
    rig = Rig(files=[{"soft": True}, {}, {"crop_uncertain": True}, {}, {"soft": True, "crop_uncertain": True}])
    rig.frames(12)

    rig.listener.dock_event("roll_end", {})
    rig.listener.dock_event("roll_end", {"frames": "12"})  # the Dock says it again
    rig.listener.finished([])

    assert rig.posts == [("Roll done: 12 frames, 3 to check.", PUSH)]


def test_a_roll_of_one_frame_reads_one_frame():
    rig = Rig()
    rig.frame(1)

    rig.listener.dock_event("roll_end", {})

    assert rig.texts == ["Roll done: 1 frame, 0 to check."]


def test_the_roll_end_that_comes_before_the_last_frame_finishes_waits_for_that_frame():
    rig = Rig()
    rig.frames(11)
    rig.listener.started(shot(12))

    rig.listener.dock_event("roll_end", {})  # the worker announces it from inside the last frame
    assert rig.posts == []
    rig.listener.finished(["r", "g", "b"])
    rig.listener.dock_event("roll_end", {"frames": "12"})

    assert rig.texts == ["Roll done: 12 frames, 0 to check."]


def test_an_empty_gate_ends_the_roll_at_the_frames_that_landed():
    rig = Rig()
    rig.frames(11)
    rig.listener.started(shot(12))

    rig.listener.dock_event("roll_end", {})  # no film for frame 12
    rig.listener.finished([])

    assert rig.texts == ["Roll done: 11 frames, 0 to check."]


def test_a_run_that_shot_nothing_has_no_roll_to_report():
    rig = Rig()
    rig.listener.started(shot(1))

    rig.listener.dock_event("roll_end", {})
    rig.listener.finished([])

    assert rig.posts == []


def test_the_next_roll_posts_again():
    rig = Rig()
    for _ in range(2):
        rig.frames(2)
        rig.listener.dock_event("roll_end", {})

    assert rig.texts == ["Roll done: 2 frames, 0 to check."] * 2


def test_the_count_is_the_one_the_roll_row_shows_and_follows_a_flag_registered_later(monkeypatch):
    files = [{"soft": True}, {"later_flag": True}, {}]
    assert flagged_count(files) == sum(needs_a_look(f) for f in files) == 1
    monkeypatch.setattr(marks, "FRAME_BADGES", (*marks.FRAME_BADGES, ("later_flag", marks.draw_soft_badge)))
    rig = Rig(files=files)
    rig.frame(1)

    rig.listener.dock_event("roll_end", {})

    assert rig.texts == ["Roll done: 1 frame, 2 to check."]


# --- a fault stops Auto Roll ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        (not_centered(5), "Frame 5 could not be centered"),
        (
            "No picture found after eight clear-film advances; check the film and exposure.",
            "No picture found after eight clear-film advances; check the film and exposure",
        ),
        ("Could not claim the USB device. Is another program using the camera?", "Could not claim the USB device"),
    ],
)
def test_a_capture_that_fails_stops_the_roll_and_posts_once(message, reason):
    rig = Rig()
    rig.frames(4)
    rig.listener.started(shot(5))

    rig.listener.failed(message)
    rig.listener.failed(message)  # a second failure of the same stop
    rig.listener.dock_event("state_lost", {"reason": "Dock restarted"})

    assert rig.posts == [(f"Stopped at frame 5: {reason}.", PUSH)]


def test_a_film_advance_that_fails_stops_the_roll_at_the_frame_it_followed():
    rig = Rig()
    rig.frames(4)
    rig.listener.started(shot(5))

    rig.listener.dock_event("advance_failed", {"error": "Dock state changed. Check the film.", "stopped": False})
    rig.listener.dock_event("transport_idle", {})
    rig.listener.finished(["r", "g", "b"])

    assert rig.texts == ["Stopped at frame 5: Film advance failed: Dock state changed."]


@pytest.mark.parametrize("kind", ["state_lost", "reader_stalled"])
def test_a_dock_that_goes_quiet_stops_the_roll_even_between_two_frames(kind):
    rig = Rig()
    rig.frames(4)

    rig.listener.dock_event(kind, {"reason": "Dock stopped responding. Check the USB connection."})

    assert rig.texts == ["Stopped at frame 4: Dock stopped responding."]


def test_an_error_between_two_frames_is_no_stop_of_the_roll():
    rig = Rig()
    rig.frames(4)

    rig.listener.failed("Could not clear the film tail: LIMIT")

    assert rig.posts == []


def test_a_fault_that_follows_the_roll_end_is_not_a_second_alert():
    rig = Rig()
    rig.frames(3)
    rig.listener.dock_event("roll_end", {})

    rig.listener.failed("Could not clear the film tail: LIMIT")
    rig.listener.dock_event("state_lost", {"reason": "Dock restarted"})

    assert rig.texts == ["Roll done: 3 frames, 0 to check."]


# --- a Stop the owner pressed ---------------------------------------------------------------------------------


def test_a_stop_the_owner_pressed_posts_nothing_whatever_follows():
    rig = Rig()
    rig.frames(4)
    rig.listener.started(shot(5))

    rig.listener.stopped_by_owner()
    rig.listener.dock_event("advance_failed", {"error": "Dock movement stopped", "stopped": True})
    rig.listener.finished(["r", "g", "b"])
    rig.listener.failed("Dock capture stopped")
    rig.listener.dock_event("state_lost", {"reason": "Dock restarted"})
    rig.listener.dock_event("roll_end", {})

    assert rig.posts == []


def test_a_stop_pressed_between_two_frames_leaves_no_run_to_report_a_stray_roll_end():
    rig = Rig()
    rig.frames(4)

    rig.listener.stopped_by_owner()
    rig.listener.dock_event("roll_end", {})  # the owner then runs the film out by hand

    assert rig.posts == []


def test_a_stop_at_the_dock_posts_nothing():
    rig = Rig()
    rig.frames(4)
    rig.listener.started(shot(5))

    rig.listener.dock_event("scan_stop", {})
    rig.listener.failed("Dock capture stopped")
    rig.listener.dock_event("roll_end", {})

    assert rig.posts == []


def test_an_advance_that_a_stop_broke_posts_nothing_even_before_the_stop_arrives():
    rig = Rig()
    rig.frames(4)
    rig.listener.started(shot(5))

    rig.listener.dock_event("advance_failed", {"error": "Dock movement stopped", "stopped": True})

    assert rig.posts == []


def test_a_frame_shot_by_hand_ends_the_run():
    rig = Rig()
    rig.frames(4)

    rig.listener.started(shot(5, autoroll=False))
    rig.listener.failed(not_centered(5))
    rig.listener.dock_event("roll_end", {})

    assert rig.posts == []


def test_a_retake_is_no_part_of_a_run():
    rig = Rig()
    rig.listener.started(shot(4, is_retake=True))

    rig.listener.failed(not_centered(4))

    assert rig.posts == []


def test_the_next_scan_after_a_stop_starts_a_new_run():
    rig = Rig()
    rig.frames(4)
    rig.listener.stopped_by_owner()

    rig.frames(2)
    rig.listener.dock_event("roll_end", {})

    assert rig.texts == ["Roll done: 2 frames, 0 to check."]


# --- Alerts off, and the address ------------------------------------------------------------------------------


def every_alert(rig: Rig) -> None:
    """A roll that ends, then three runs that a fault stops."""
    rig.frames(3)
    rig.listener.dock_event("roll_end", {})
    rig.frames(2)
    rig.listener.started(shot(3))
    rig.listener.failed(not_centered(3))
    rig.frames(2)
    rig.listener.dock_event("state_lost", {"reason": "Dock restarted"})
    rig.frames(2)
    rig.listener.started(shot(3))
    rig.listener.dock_event("advance_failed", {"error": "Dock state changed", "stopped": False})


def test_every_alert_posts_with_alerts_on():
    rig = Rig()

    every_alert(rig)

    assert rig.texts == [
        "Roll done: 3 frames, 0 to check.",
        "Stopped at frame 3: Frame 3 could not be centered.",
        "Stopped at frame 2: Dock restarted.",
        "Stopped at frame 3: Film advance failed: Dock state changed.",
    ]


@pytest.mark.parametrize("on", [False, None, 1, "yes", MagicMock()])
def test_with_alerts_off_nothing_posts(on):
    rig = Rig(on=on)

    every_alert(rig)

    assert rig.posts == []


def test_alerts_turned_on_during_the_roll_apply_at_the_end():
    rig = Rig(on=False)
    rig.frames(3)

    rig.session.repo.save_global_setting(alerts.SETTING_ALERTS, True)
    rig.listener.dock_event("roll_end", {})

    assert rig.texts == ["Roll done: 3 frames, 0 to check."]


@pytest.mark.parametrize(("push", "sent_to"), [(PUSH, [PUSH]), ("http://ntfy.sh/my-topic", []), ("", []), (None, []), (7, [])])
def test_the_push_address_is_used_only_when_it_is_https(push, sent_to):
    pushed, banners = [], []

    def post(text, address):
        for thread in alerts.post(text, address, mac=banners.append, push=lambda a, t: pushed.append(a)):
            thread.join(5)

    rig = Rig(push=push)
    rig.listener = AlertListener(rig.session, post=post)
    rig.frames(2)

    rig.listener.dock_event("roll_end", {})

    assert pushed == sent_to
    assert banners == ["Roll done: 2 frames, 0 to check."]


def test_a_listener_that_breaks_never_raises_into_the_app(caplog):
    rig = Rig()
    rig.frames(2)
    rig.session.repo = MagicMock(get_global_setting=MagicMock(side_effect=OSError("database is locked")))

    with caplog.at_level(logging.WARNING, logger="negpy.desktop.alert_listener"):
        rig.listener.dock_event("roll_end", {})
        assert "alert listener failed" in caplog.text
        caplog.clear()
        rig.frames(2)
        rig.listener.dock_event("advance_failed", None)  # not a payload the worker sends
        assert "alert listener failed" in caplog.text

    assert rig.posts == []


# --- the worker, joined to the listener as the controller joins them ------------------------------------------


class Film:
    """A Dock that moves one pitch a frame, runs out of film after `frames` frames, or fails its advance. `presence` scripts what
    its film sensor reads on each look: a frame looks at the start, before its shot and after its advance."""

    pitch_mm = 38.0

    def __init__(self, worker, *, frames=99, fail="", stop=False, presence=None):
        self.worker, self.left, self.fail, self.stop, self.position = worker, frames, fail, stop, 0.0
        self.presence = iter(presence) if presence is not None else None

    def position_mm(self):
        return self.position

    def film_present(self):
        return next(self.presence) if self.presence is not None else self.left > 0

    def advance(self):
        if self.fail:
            if self.stop:
                self.worker.cancel()
            raise RuntimeError(self.fail)
        self.left -= 1
        self.position += self.pitch_mm


@pytest.fixture
def line(qapp, monkeypatch, tmp_path):
    """Auto Roll on a real CaptureWorker with a fake Dock and camera, its signals joined to a listener."""

    def no_hardware(*_args, **_kwargs):
        raise AssertionError("a test must not open the Dock")

    worker = CaptureWorker()
    rig = Rig(files=[{"soft": True}, {}, {}])
    service = SimpleNamespace(capture_triplet=MagicMock(return_value=OK))
    heard = SimpleNamespace(events=[], errors=[], cancelled=[])
    monkeypatch.setattr(worker, "_acquire_camera", lambda: object())
    monkeypatch.setattr(worker, "_ensure_light", lambda _port: worker._light)
    monkeypatch.setattr(capture_worker, "open_light", no_hardware, raising=False)
    monkeypatch.setattr(capture_worker, "CaptureService", lambda *_: service)
    worker.finished.connect(rig.listener.finished)
    worker.error.connect(rig.listener.failed)
    worker.dock_event.connect(rig.listener.dock_event)
    worker.dock_event.connect(lambda kind, fields: heard.events.append((kind, fields)))
    worker.error.connect(heard.errors.append)
    worker.cancelled.connect(lambda: heard.cancelled.append(True))

    def run(film, frames, expected=0):
        worker._light, worker._light_port = film, ""
        for number in range(1, frames + 1):
            request = CaptureRequest(
                "Roll", number, str(tmp_path), (116, 205, 70), autoroll=True, clear_on_roll_end=False, expected_frames=expected
            )
            rig.listener.started(request)  # the controller does this as it queues the request
            worker.arm()
            worker.run_capture(request)

    return SimpleNamespace(rig=rig, worker=worker, service=service, heard=heard, run=run)


def test_the_film_running_out_ends_the_roll_with_one_alert_after_the_last_frame(line):
    line.run(Film(line.worker, frames=3), 3)

    assert line.rig.texts == ["Roll done: 3 frames, 1 to check."]
    assert [kind for kind, _ in line.heard.events].count("roll_end") == 1


def test_reaching_the_expected_frames_ends_the_roll_with_one_alert_after_the_last_frame(line):
    line.run(Film(line.worker), 3, expected=3)

    assert line.rig.texts == ["Roll done: 3 frames, 1 to check."]
    assert [kind for kind, _ in line.heard.events].count("roll_end") == 1


def test_a_gate_that_is_empty_when_the_next_frame_starts_ends_the_roll_at_the_frames_that_landed(line):
    line.run(Film(line.worker, presence=[True] * 9 + [False]), 4)

    assert line.rig.texts == ["Roll done: 3 frames, 1 to check."]
    assert line.service.capture_triplet.call_count == 3


def test_a_capture_that_raises_stops_the_roll_with_its_first_sentence(line):
    line.service.capture_triplet.side_effect = [OK, OK, OK, OK, CaptureError(not_centered(5))]

    line.run(Film(line.worker), 5)

    assert line.heard.errors == [not_centered(5)]
    assert line.rig.texts == ["Stopped at frame 5: Frame 5 could not be centered."]


def test_a_film_advance_that_fails_stops_the_roll(line):
    line.run(Film(line.worker, fail="Dock state changed. Check the film."), 1)

    assert line.rig.texts == ["Stopped at frame 1: Film advance failed: Dock state changed."]


def test_a_stop_during_the_film_advance_posts_nothing(line):
    line.run(Film(line.worker, fail="Dock movement stopped", stop=True), 1)

    assert ("advance_failed", {"error": "Dock movement stopped", "stopped": True}) in line.heard.events
    assert line.rig.posts == []


def test_a_stop_during_the_capture_is_a_cancel_and_posts_nothing(line):
    def stopped_mid_shot(*_args, **_kwargs):
        line.worker.cancel()
        raise CaptureError("Dock capture stopped")

    line.service.capture_triplet.side_effect = stopped_mid_shot

    line.run(Film(line.worker), 1)

    assert line.heard.cancelled == [True] and line.heard.errors == []
    assert line.rig.posts == []


# --- the controller joins the signals -------------------------------------------------------------------------


@pytest.fixture
def app(qapp, monkeypatch):
    """A real controller over a mocked session, and the alerts that its listener posted."""
    session = MagicMock(spec=DesktopSessionManager)
    session.state = AppState()
    session.state.uploaded_files = [{"crop_uncertain": True}, {}]
    session.repo = FakeRepo(**{alerts.SETTING_ALERTS: True, alerts.SETTING_PUSH: PUSH})
    session.asset_model = MagicMock()
    session.config_for_asset.return_value = session.state.config
    with (
        patch("negpy.desktop.controller.RenderWorker") as render_worker,
        patch("negpy.desktop.controller.PreviewManager") as preview_manager,
    ):
        render_worker.return_value = MagicMock()
        preview_manager.side_effect = lambda: MagicMock(spec=PreviewManager)
        controller = AppController(session)
    controller.capture_requested.disconnect(controller.capture_worker.run_capture)  # no worker thread runs a capture
    controller.capture_transport_requested.disconnect(controller.capture_worker.transport)
    controller._ensure_capture_thread = MagicMock()
    posts = []
    monkeypatch.setattr(alerts, "post", lambda text, address: posts.append((text, address)))
    yield SimpleNamespace(controller=controller, posts=posts)
    for thread in (
        controller.render_thread,
        controller.export_thread,
        controller.thumb_thread,
        controller.norm_thread,
        controller.discovery_thread,
        controller.preview_load_thread,
        controller.prefetch_load_thread,
        controller.scan_thread,
    ):
        if thread is not None and thread.isRunning():
            thread.quit()
            thread.wait()
    del controller
    gc.collect()


def test_the_controllers_capture_signals_reach_the_listener(app):
    c = app.controller
    c.capture_requested.emit(shot(1))
    c.capture_finished.emit(["r", "g", "b"])
    c.capture_requested.emit(shot(2))
    c.capture_dock_event.emit("roll_end", {})
    c.capture_finished.emit(["r", "g", "b"])
    c.capture_dock_event.emit("roll_end", {"frames": "2"})

    assert app.posts == [("Roll done: 2 frames, 1 to check.", PUSH)]


def test_a_failed_capture_reaches_the_listener_as_an_error(app):
    c = app.controller
    c.capture_requested.emit(shot(3))

    c.capture_error.emit(not_centered(3))

    assert app.posts == [("Stopped at frame 3: Frame 3 could not be centered.", PUSH)]


def test_a_dock_that_goes_quiet_still_posts_when_the_cancel_it_caused_arrives_first(app):
    c = app.controller
    c.capture_requested.emit(shot(3))

    c.capture_cancelled.emit()  # the worker cancels the capture on state_lost; which signal arrives first is a race
    c.capture_dock_event.emit("state_lost", {"reason": "Dock telemetry was interrupted"})

    assert app.posts == [("Stopped at frame 3: Dock telemetry was interrupted.", PUSH)]


@pytest.mark.parametrize("press", ["cancel", "stop", "auto roll off"])
def test_the_owners_stop_and_auto_roll_turned_off_end_the_run(app, press):
    c = app.controller
    c.capture_requested.emit(shot(3))

    if press == "cancel":
        c.cancel_capture()
    else:
        c.capture_transport("stop" if press == "stop" else "rollarm off")
    c.capture_error.emit(not_centered(3))
    c.capture_dock_event.emit("roll_end", {})

    assert app.posts == []


def test_a_transport_that_is_not_a_stop_leaves_the_run_alone():
    listener = MagicMock()
    c = MagicMock(_alert_listener=listener)

    AppController.capture_transport(c, "insert", "/dev/fake")
    AppController.capture_transport(c, "rollarm on", "/dev/fake")

    listener.stopped_by_owner.assert_not_called()


def test_every_press_of_stop_tells_the_listener_before_it_cancels():
    listener, order = MagicMock(), []
    listener.stopped_by_owner.side_effect = lambda: order.append("listener")
    c = MagicMock(_alert_listener=listener)
    c.capture_worker.cancel.side_effect = lambda: order.append("cancel")

    AppController.cancel_capture(c)
    AppController.capture_transport(c, "stop", "/dev/fake")
    AppController.capture_transport(c, "rollarm off", "/dev/fake")

    assert order == ["listener", "cancel", "listener", "cancel", "listener"]
