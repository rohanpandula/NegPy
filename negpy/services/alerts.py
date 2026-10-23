"""Walk-away alerts: the two messages, the Mac notification and the phone push. No Qt here, so the desktop client and a
headless engine post the same words the same way."""

from __future__ import annotations

import re
import subprocess
import threading
import urllib.request
from collections.abc import Callable
from functools import partial
from urllib.parse import urlsplit

from negpy.kernel.system.i18n import tr
from negpy.kernel.system.logging import get_logger
from negpy.kernel.system.text import count_of

logger = get_logger("services.alerts")

# The global settings: Alerts on or off, and the phone push address.
SETTING_ALERTS = "lab_alerts"
SETTING_PUSH = "lab_alert_push"

TITLE = "NegPy"
# A hung server or a stuck osascript must not hold its thread for long.
TIMEOUT_S = 5.0

# The script reads the text and the title from its arguments, so neither is ever part of the script.
_OSASCRIPT = ("on run argv", "display notification (item 1 of argv) with title (item 2 of argv)", "end run")


def roll_done(frames: int, to_check: int) -> str:
    """Roll done: 12 frames, 3 to check. One frame reads "1 frame"."""
    return tr("Roll done: {value}, {k} to check.", value=count_of(frames, "frame"), k=to_check)


def stopped(frame: int, reason: str) -> str:
    """Stopped at frame 12: Frame 12 could not be centered. The reason is the first sentence of an error message."""
    return tr("Stopped at frame {n}: {reason}.", n=frame, reason=first_sentence(reason) or tr("unknown error"))


def first_sentence(message: str) -> str:
    """The first sentence of *message* without its final period. An error message may run to several lines."""
    lines = message.strip().splitlines()
    return re.split(r"(?<=[.!?])\s", lines[0], maxsplit=1)[0].removesuffix(".") if lines else ""


def is_https(address: str) -> bool:
    """True for an address the phone push may use: https, a host and no space."""
    text = address.strip()
    try:
        parts = urlsplit(text)
    except ValueError:
        return False
    return parts.scheme == "https" and bool(parts.hostname) and not re.search(r"\s", text)


def mac_notify(text: str, *, run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> None:
    """A Notification Center banner through osascript, which needs no signed app bundle and no Qt."""
    command = ["osascript", *(part for line in _OSASCRIPT for part in ("-e", line)), "--", text, TITLE]
    done = run(command, capture_output=True, text=True, timeout=TIMEOUT_S)
    if done.returncode:
        raise RuntimeError(done.stderr.strip() or f"osascript exited with {done.returncode}")


def phone_push(address: str, text: str, *, timeout: float = TIMEOUT_S, urlopen: Callable = urllib.request.urlopen) -> None:
    """One POST with *text* as its body, the way ntfy takes a message."""
    headers = {"Title": TITLE, "User-Agent": TITLE, "Content-Type": "text/plain; charset=utf-8"}
    request = urllib.request.Request(address, data=text.encode("utf-8"), method="POST", headers=headers)
    with urlopen(request, timeout=timeout):
        pass


def post(text: str, push_address: str = "", *, mac: Callable = mac_notify, push: Callable = phone_push) -> list[threading.Thread]:
    """Send *text* as a Mac notification and, for an https *push_address*, as a phone push. Each send has its own thread, so a slow
    one delays no other. A failure is logged and goes no further, because an alert must never reach the scan."""
    sends = [("Mac notification", partial(mac, text))]
    if is_https(push_address):
        sends.append(("Phone push", partial(push, push_address.strip(), text)))
    threads = [threading.Thread(target=_send, args=send, name=f"alert-{i}", daemon=True) for i, send in enumerate(sends)]
    for thread in threads:
        thread.start()
    return threads


def _send(name: str, send: Callable[[], object]) -> None:
    try:
        send()
    except Exception as exc:
        logger.warning("%s failed: %s", name, exc)
