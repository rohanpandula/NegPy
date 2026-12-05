from negpy.infrastructure.capture import factory, lento_dock


def test_upstream_dock_driver_is_selected_by_environment(monkeypatch):
    monkeypatch.setenv("NEGPY_SIMULATE_HARDWARE", "1")
    monkeypatch.setenv("NEGPY_SIMULATE_LIGHT", "lento")
    monkeypatch.setenv("NEGPY_DOCK_DRIVER", "upstream")
    light = factory.open_light()
    try:
        assert isinstance(light, lento_dock.LentoDock)
        assert hasattr(light, "advance_frame")
    finally:
        light.close()
