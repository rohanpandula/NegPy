import numpy as np

from negpy.features.finish.models import FinishConfig
from negpy.features.finish.trichroma import apply_trichroma


def test_neutral_ramp_stays_neutral_and_monotonic():
    ramp = np.repeat(np.linspace(0, 1, 64, dtype=np.float32)[:, None, None], 3, axis=2)
    ramp = np.repeat(ramp, 4, axis=1)
    out = apply_trichroma(ramp)
    spread = np.abs(out - out.mean(axis=2, keepdims=True)).max()
    assert spread < 0.25
    tone = out[:, 0].mean(axis=1)
    assert np.all(np.diff(tone) > -0.08)
    assert tone[-1] - tone[0] > 0.85


def test_saturated_colour_moves_away_from_neutral():
    image = np.zeros((3, 3, 3), np.float32)
    image[1, 1] = (0.8, 0.2, 0.15)
    out = apply_trichroma(image)
    assert np.abs(out[1, 1] - image[1, 1]).max() > 0.05


def test_alpha_is_preserved():
    image = np.ones((2, 2, 4), np.float32)
    image[..., 3] = 0.25
    out = apply_trichroma(image)
    assert out.shape == image.shape
    assert np.allclose(out[..., 3], 0.25)


def test_a_pre_look_session_loads_as_trichroma():
    assert FinishConfig(look=None).look == "trichroma"
