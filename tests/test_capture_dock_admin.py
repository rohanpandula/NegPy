"""Dock admin helpers: parsers, planning, waits, and exact wire commands."""

from __future__ import annotations

from threading import Lock

import pytest

from negpy.services.capture import dock_admin
from negpy.services.capture.dock_admin import (
    FramePlan,
    fixed_feed,
    frames_available,
    parse_stats,
    parse_winfill,
    planned_frames,
    safe_eject,
    set_idle_light,
    set_sleep,
    set_speeds,
    stop_motion,
    wait_idle,
)


class FakeLight:
    """Records writes and serves query replies in order."""

    def __init__(self, replies: list[str | None] | None = None) -> None:
        self.commands: list[str] = []
        self.replies = list(replies or [])
        self.state: dict[str, str] = {}
        self.fail_on: set[str] = set()

    def command(self, command: str) -> str:
        self.commands.append(command)
        if command in self.fail_on:
            raise RuntimeError(f"boom: {command}")
        if command == "PING" and self.replies:
            reply = self.replies.pop(0)
            return reply or ""
        return ""


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("WINFILL need=42", 42),
        ("WINFILL need=0", 0),
        ("winfill need=17", 17),
        ("WINFILL need=?", None),
        ("WINFILL need=", None),
        ("WINFILL need=abc", None),
        ("WINFILL", None),
        ("ERR unknown", None),
        ("", None),
        (None, None),
        (42, None),
    ],
)
def test_parse_winfill(reply, expected):
    assert parse_winfill(reply) is expected


def test_parse_winfill_prefers_need_token_and_truncates():
    assert parse_winfill("OK WINFILL need=12.9 extra=3") == 12


def test_parse_winfill_does_not_match_suffix_key():
    assert parse_winfill("WINFILL unneed=55") is None


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("STATS drops=3 seq=12 uptime=8.5 temp=23", {"drops": 3, "seq": 12, "uptime": 8.5, "temp": 23.0}),
        ("STATS link=1 state=idle", {"link": "1", "state": "idle"}),
        ("ERR drops=x temp=?", {"drops": "x", "temp": "?"}),
        ("STATS", {}),
        ("junk", {}),
        ("", {}),
        (None, {}),
        ({"drops": 3}, {}),
    ],
)
def test_parse_stats(reply, expected):
    assert parse_stats(reply) == expected


def test_parse_stats_aliases_firmware_counters():
    assert parse_stats("STATS uptime_s=12 frames=3 temp_c=31.5 cal=1") == {
        "uptime": 12.0,
        "seq": 3,
        "temp": 31.5,
        "calibration": "1",
    }


def test_parse_stats_is_loose_case_insensitive_and_never_raises():
    reply = 'STATS DROPS=4 bad seq=09 note="hello" =orphan key= trailing='
    assert parse_stats(reply) == {"drops": 4, "seq": 9, "note": "hello", "key": "", "trailing": ""}


@pytest.mark.parametrize(
    "need, pitch, expected",
    [
        (100, 10, 10),
        (119, 10, 11),
        (9.9, 10, 0),
        (10, 10.0, 1),
        (1000, 10, 99),
        (100, 0, 0),
        (0, 10, 0),
        (-5, 10, 0),
        (10, -1, 0),
        (float("nan"), 10, 0),
        (float("inf"), 10, 0),
        ("120", "10", 12),
        (None, 10, 0),
        (True, 10, 0),
        ("x", 10, 0),
    ],
)
def test_frames_available(need, pitch, expected):
    assert frames_available(need, pitch) == expected


def test_planned_frames_reports_shortfall_and_warning():
    plan = planned_frames(10, 8, 45)
    assert plan == FramePlan(requested=8, capacity=4, will_scan=4, short_by=4)
    assert plan.is_short
    assert plan.warning == "Only 4 of 8 frames fit; 4 short."


@pytest.mark.parametrize(
    "pitch, count, need, expected",
    [
        (10, 3, 100, FramePlan(3, 10, 3, 0)),
        (10, 0, 100, FramePlan(0, 10, 0, 0)),
        (10, 200, 1000, FramePlan(200, 99, 99, 101)),
        (10, -2, 100, FramePlan(0, 10, 0, 0)),
        (0, 5, 100, FramePlan(5, 0, 0, 5)),
        ("bad", 5, 100, FramePlan(5, 0, 0, 5)),
    ],
)
def test_planned_frames_edges(pitch, count, need, expected):
    plan = planned_frames(pitch, count, need)
    assert plan == expected
    assert plan.warning == ("" if expected.short_by == 0 else plan.warning)
    assert (plan.short_by > 0) is plan.is_short


def test_wait_idle_true_on_busy_false():
    light = FakeLight(["STATE busy=1", "STATE busy=1 stopped=0", "STATE busy=0"])
    clock = FakeClock()
    assert wait_idle(light, 5, 0.5, clock.clock, clock.sleep) is True
    assert light.commands == ["PING", "PING", "PING"]
    assert clock.now == 101.0


def test_wait_idle_true_when_stopped():
    light = FakeLight(["STATE busy=1 stopped=1"])
    clock = FakeClock()
    assert wait_idle(light, 5, 0.5, clock.clock, clock.sleep) is True
    assert light.commands == ["PING"]


def test_wait_idle_accepts_reply_with_prefix_and_false_spellings():
    light = FakeLight(["STATE link=1 busy=false"])
    clock = FakeClock()
    assert wait_idle(light, 0, 0.1, clock.clock, clock.sleep) is True


def test_wait_idle_falls_back_to_light_state():
    light = FakeLight(["not a state"])
    light.state = {"busy": "0"}
    clock = FakeClock()
    assert wait_idle(light, 0, 0.1, clock.clock, clock.sleep) is True


def test_wait_idle_reads_state_when_transport_cannot_query():
    class StateOnly:
        state = {"busy": "0"}

    clock = FakeClock()
    assert wait_idle(StateOnly(), 0, 0.1, clock.clock, clock.sleep) is True


def test_wait_idle_uses_driver_style_ping_under_lock():
    class Serial:
        def __init__(self):
            self.writes = []

        def write(self, data):
            self.writes.append(data)

    class Driver:
        def __init__(self):
            self._lock = Lock()
            self._serial = Serial()

        def _drain_input(self):
            pass

        def _wait_for(self, prefixes, timeout):
            assert prefixes == ("STATE",)
            assert timeout > 0
            return "STATE busy=0"

    driver = Driver()
    clock = FakeClock()
    assert wait_idle(driver, 0, 0.1, clock.clock, clock.sleep) is True
    assert driver._serial.writes == [b"PING\r\n"]


def test_wait_idle_times_out_without_raising():
    light = FakeLight(["STATE busy=1"] * 10)
    clock = FakeClock()
    assert wait_idle(light, 1.25, 0.5, clock.clock, clock.sleep) is False
    assert clock.now == pytest.approx(101.25)
    assert light.commands == ["PING", "PING", "PING", "PING"]


def test_wait_idle_timeout_zero_still_polls_once():
    light = FakeLight(["STATE busy=1"])
    clock = FakeClock()
    assert wait_idle(light, 0, 1, clock.clock, clock.sleep) is False
    assert light.commands == ["PING"]


def test_wait_idle_swallows_transport_and_sleep_errors():
    light = FakeLight()
    light.fail_on = {"PING"}
    clock = FakeClock()

    def broken_sleep(seconds):
        clock.now += seconds
        raise OSError("sleep failed")

    assert wait_idle(light, 0.5, 0.25, clock.clock, broken_sleep) is False


def test_wait_idle_swallows_clock_errors():
    class BrokenClock(FakeClock):
        def clock(self):
            raise RuntimeError("clock")

    assert wait_idle(FakeLight(), 1, 1, BrokenClock().clock, lambda _s: None) is False


def test_stop_motion_writes_exactly_motorstop():
    light = FakeLight()
    assert stop_motion(light) is True
    assert light.commands == ["MOTORSTOP"]


def test_stop_motion_is_best_effort():
    light = FakeLight()
    light.fail_on = {"MOTORSTOP"}
    assert stop_motion(light) is False


def test_stop_motion_on_bare_object_does_not_raise():
    assert stop_motion(object()) is False


def test_safe_eject_waits_then_ejects():
    light = FakeLight()
    calls: list[object] = []

    def wait(obj):
        calls.append(obj)
        return True

    assert safe_eject(light, wait) is True
    assert calls == [light]
    assert light.commands == ["EJECT"]


def test_safe_eject_accepts_zero_argument_wait():
    light = FakeLight()
    assert safe_eject(light, lambda: True) is True
    assert light.commands == ["EJECT"]


def test_safe_eject_does_not_eject_while_busy():
    light = FakeLight()
    assert safe_eject(light, lambda _light: False) is False
    assert light.commands == []


def test_safe_eject_survives_wait_and_write_errors():
    light = FakeLight()

    def broken_wait(_light):
        raise RuntimeError("no reply")

    assert safe_eject(light, broken_wait) is False
    assert light.commands == []

    light.fail_on = {"EJECT"}
    assert safe_eject(light, lambda _light: True) is False


def test_fixed_feed_off_and_on_are_exact():
    light = FakeLight()
    assert fixed_feed(light, False) == ("FIXFEED OFF",)
    assert fixed_feed(light, True) == ("FIXFEED ON",)
    assert light.commands == ["FIXFEED OFF", "FIXFEED ON"]


@pytest.mark.parametrize("pitch, wire", [(4, "4"), (19.5, "19.5"), (120, "120")])
def test_fixed_feed_pitch_is_validated_and_formatted(pitch, wire):
    light = FakeLight()
    assert fixed_feed(light, True, pitch) == ("FIXFEED ON", f"FIXFEED PITCH {wire}")
    assert light.commands == ["FIXFEED ON", f"FIXFEED PITCH {wire}"]


@pytest.mark.parametrize("pitch", [3.9, 0, -1, 120.1, "x", float("nan")])
def test_fixed_feed_rejects_bad_pitch(pitch):
    light = FakeLight()
    with pytest.raises(ValueError):
        fixed_feed(light, True, pitch)
    assert light.commands == []


def test_set_speeds_without_eject():
    light = FakeLight()
    assert set_speeds(light, 120, 600) == ("JOGSPD 120", "MOVESPD 600")
    assert light.commands == ["JOGSPD 120", "MOVESPD 600"]


def test_set_speeds_with_eject():
    light = FakeLight()
    assert set_speeds(light, 60, 300, 900) == ("JOGSPD 60", "MOVESPD 300 900")
    assert light.commands == ["JOGSPD 60", "MOVESPD 300 900"]


@pytest.mark.parametrize(
    "jog, move, eject",
    [(0, 600, None), (251, 600, None), (120, 0, None), (120, 2001, None), (120, 600, 0), (120, 600, 2001), (True, 600, None)],
)
def test_set_speeds_rejects_bad_values_before_writing(jog, move, eject):
    light = FakeLight()
    with pytest.raises(ValueError):
        set_speeds(light, jog, move, eject)
    assert light.commands == []


@pytest.mark.parametrize("seconds, wire", [(0, "SLEEP 0"), (60, "SLEEP 60"), (3600, "SLEEP 3600")])
def test_set_sleep(seconds, wire):
    light = FakeLight()
    assert set_sleep(light, seconds) == wire
    assert light.commands == [wire]


@pytest.mark.parametrize("seconds", [-1, 3601, "x", None, True])
def test_set_sleep_rejects_bad_values(seconds):
    light = FakeLight()
    with pytest.raises(ValueError):
        set_sleep(light, seconds)
    assert light.commands == []


@pytest.mark.parametrize(
    "rgb, wire",
    [
        ((100, 0, 0), "IDLERGB 100 0 0"),
        ("off", "IDLE OFF"),
        ("AUTO", "IDLE AUTO"),
        (None, "IDLE OFF"),
        (100, "IDLE 100"),
        (12.5, "IDLE 12.5"),
    ],
)
def test_set_idle_light_modes(rgb, wire):
    light = FakeLight()
    assert set_idle_light(light, rgb) == wire
    assert light.commands == [wire]


def test_set_idle_light_formats_floats():
    light = FakeLight()
    assert set_idle_light(light, [12.5, 0, 100.0]) == "IDLERGB 12.5 0 100"
    assert light.commands == ["IDLERGB 12.5 0 100"]


@pytest.mark.parametrize("rgb", [(1, 2), (1, 2, 3, 4), (101, 0, 0), (-1, 0, 0), ("dim",), (1, 2, "x"), 101, -1])
def test_set_idle_light_rejects_bad_values(rgb):
    light = FakeLight()
    with pytest.raises(ValueError):
        set_idle_light(light, rgb)
    assert light.commands == []


def test_public_constants_are_sane():
    assert dock_admin.MIN_PITCH_MM == 4
    assert dock_admin.MAX_PITCH_MM == 120
    assert dock_admin.MAX_FRAMES == 99
