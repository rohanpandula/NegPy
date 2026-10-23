"""Walk-away alerts: the words, the Mac notification and the phone push. No Qt, no network and no operating system call."""

import contextlib
import logging
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from ast_imports import imports

from negpy.services import alerts

ROOT = Path(__file__).resolve().parents[1]
LOGGER = "negpy.services.alerts"


@pytest.mark.parametrize(
    ("frames", "to_check", "expected"),
    [
        (12, 3, "Roll done: 12 frames, 3 to check."),
        (36, 0, "Roll done: 36 frames, 0 to check."),
        (1, 1, "Roll done: 1 frame, 1 to check."),
    ],
)
def test_a_finished_roll_reads_in_the_words_of_the_spec(frames, to_check, expected):
    assert alerts.roll_done(frames, to_check) == expected


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (
            "Frame 12 could not be centered. Check the framing, then start Scan to resume.",
            "Stopped at frame 12: Frame 12 could not be centered.",
        ),
        (
            "No picture found after eight clear-film advances; check the film and exposure.",
            "Stopped at frame 12: No picture found after eight clear-film advances; check the film and exposure.",
        ),
        (
            "Film advance failed: Dock state changed. Check the film and reconnect the Dock.",
            "Stopped at frame 12: Film advance failed: Dock state changed.",
        ),
        ("Camera not found\nTraceback follows", "Stopped at frame 12: Camera not found."),
        ("", "Stopped at frame 12: unknown error."),
        (" \n ", "Stopped at frame 12: unknown error."),
    ],
)
def test_a_stop_gives_the_first_sentence_of_the_error_as_its_reason(message, expected):
    assert alerts.stopped(12, message) == expected


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("One. Two.", "One"),
        ("No period", "No period"),
        ("Ends at the line.\nSecond line.", "Ends at the line"),
        ("It is 0.5 mm off. Try again.", "It is 0.5 mm off"),
        ("Is it plugged in? Check the cable.", "Is it plugged in?"),
        ("Wait...", "Wait.."),
    ],
)
def test_the_first_sentence_loses_only_its_final_period(message, expected):
    assert alerts.first_sentence(message) == expected


@pytest.mark.parametrize(
    ("address", "ok"),
    [
        ("https://ntfy.sh/my-topic", True),
        ("  https://ntfy.sh/my-topic\n", True),
        ("HTTPS://NTFY.SH/Topic", True),
        ("https://ntfy.example.org:8443/alerts", True),
        ("http://ntfy.sh/my-topic", False),
        ("ntfy.sh/my-topic", False),
        ("", False),
        ("   ", False),
        ("https://", False),
        ("https:///topic", False),
        ("https://ntfy.sh/my topic", False),
        ("https://[::1", False),
        ("ftp://ntfy.sh/topic", False),
        ("file:///etc/hosts", False),
        ("javascript:alert(1)", False),
    ],
)
def test_the_phone_push_takes_an_https_address_and_nothing_else(address, ok):
    assert alerts.is_https(address) is ok


# --- the senders ----------------------------------------------------------------------------------------------


def _mac_run(returncode=0, stderr=""):
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=returncode, stderr=stderr)

    return run, calls


def test_the_mac_notification_carries_its_text_as_an_argument_and_never_inside_the_script():
    run, calls = _mac_run()
    text = 'Stopped at frame 4: it said "stop" and \'quit\' \\ `date` $(id) \\" ; end tell\nsecond line'

    alerts.mac_notify(text, run=run)

    ((command, kwargs),) = calls
    script = [command[i + 1] for i, part in enumerate(command) if part == "-e"]
    assert command[0] == "osascript"
    assert command[-3:] == ["--", text, "NegPy"]  # the text, as it is, then the title
    assert script == ["on run argv", "display notification (item 1 of argv) with title (item 2 of argv)", "end run"]
    assert kwargs["timeout"] == alerts.TIMEOUT_S


def test_a_mac_notification_that_osascript_refuses_raises_what_it_said():
    run, _ = _mac_run(returncode=1, stderr="execution error: not allowed\n")

    with pytest.raises(RuntimeError, match="execution error: not allowed"):
        alerts.mac_notify("Roll done: 1 frame, 0 to check.", run=run)


def test_the_phone_push_is_one_post_with_the_text_as_its_body_and_a_short_timeout():
    seen = []

    def urlopen(request, timeout):
        seen.append((request, timeout))
        return contextlib.nullcontext()

    alerts.phone_push("https://ntfy.sh/my-topic", "Stopped at frame 4: ピント.", urlopen=urlopen)

    ((request, timeout),) = seen
    assert request.get_method() == "POST"
    assert request.full_url == "https://ntfy.sh/my-topic"
    assert request.data == "Stopped at frame 4: ピント.".encode("utf-8")
    assert request.get_header("Title") == "NegPy" and request.get_header("User-agent") == "NegPy"
    assert timeout == alerts.TIMEOUT_S <= 10


def _post(text="Roll done: 12 frames, 3 to check.", address="https://ntfy.sh/my-topic", **senders):
    """Post with fake senders, wait for their threads and say what each was given."""
    sent = []
    senders.setdefault("mac", lambda t: sent.append(("mac", t)))
    senders.setdefault("push", lambda a, t: sent.append(("push", a, t)))
    for thread in alerts.post(text, address, **senders):
        thread.join(5)
    return sent


def test_an_https_address_gets_the_same_words_as_the_mac_notification():
    sent = _post(address="  https://ntfy.sh/my-topic ")

    assert sorted(sent) == [
        ("mac", "Roll done: 12 frames, 3 to check."),
        ("push", "https://ntfy.sh/my-topic", "Roll done: 12 frames, 3 to check."),
    ]


@pytest.mark.parametrize("address", ["", "http://ntfy.sh/my-topic", "ntfy.sh/my-topic", "https://ntfy.sh/my topic"])
def test_any_other_address_gets_nothing_and_the_mac_notification_still_posts(address):
    assert _post(address=address) == [("mac", "Roll done: 12 frames, 3 to check.")]


def test_both_sends_leave_the_calling_thread():
    threads = []
    _post(mac=lambda t: threads.append(threading.current_thread()), push=lambda a, t: threads.append(threading.current_thread()))

    assert len(threads) == 2
    assert all(thread is not threading.main_thread() and thread.daemon for thread in threads)


def test_a_push_that_fails_is_logged_and_the_mac_notification_posts_anyway(caplog):
    def push(address, text):
        raise OSError("timed out")

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        sent = _post(push=push)

    assert sent == [("mac", "Roll done: 12 frames, 3 to check.")]
    assert "Phone push failed: timed out" in caplog.text


def test_a_mac_notification_that_fails_is_logged_and_the_push_posts_anyway(caplog):
    def mac(text):
        raise RuntimeError("not allowed")

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        sent = _post(mac=mac)

    assert sent == [("push", "https://ntfy.sh/my-topic", "Roll done: 12 frames, 3 to check.")]
    assert "Mac notification failed: not allowed" in caplog.text


# --- the service stays Qt-free --------------------------------------------------------------------------------


def test_the_module_imports_no_qt_or_desktop_code():
    names = imports(ROOT / "negpy" / "services" / "alerts.py", inside_functions=True)

    assert not [n for n in names if n.startswith(("PyQt6", "negpy.desktop"))]


def test_importing_it_loads_no_qt_or_desktop_module():
    code = (
        "import sys, negpy.services.alerts; print(sorted(m for m in sys.modules if m.startswith('PyQt6') or m.startswith('negpy.desktop')))"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)

    assert result.stdout.strip() == "[]", "the headless engine can call it without Qt"


def test_the_files_that_use_it_import_it_inside_their_functions():
    for path in ("desktop/controller.py", "desktop/session.py", "desktop/view/widgets/preferences_dialog.py"):
        loads = imports(ROOT / "negpy" / path, inside_functions=False)
        assert not [n for n in loads if n.startswith(("negpy.services.alerts", "negpy.desktop.alert_listener"))], path
