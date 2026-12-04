"""The Dock row tells a strip resting in the slot apart from a loaded one."""

from negpy.infrastructure.capture.lento_transport import film_waiting_at_entrance


def test_a_strip_pushed_in_before_insert_reads_as_waiting() -> None:
    # The Dock's STATE with a strip resting on the entrance sensor before Insert (2026-10-22).
    assert film_waiting_at_entrance({"st": "SEEK", "film": "1", "entrance": "1", "frame": "-1/0", "busy": "0"})


def test_a_loaded_or_empty_dock_does_not() -> None:
    assert not film_waiting_at_entrance({"st": "SEEK", "film": "1", "frame": "3/0"})
    assert not film_waiting_at_entrance({"st": "SEEK", "film": "0", "frame": "-1/0"})
    assert not film_waiting_at_entrance({"st": "IDLE", "film": "1", "frame": "-1/0"})
    assert not film_waiting_at_entrance({})
